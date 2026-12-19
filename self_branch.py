"""Bounded self-comparisons for the manual v5 night trainer. No expert labels."""
import csv
import random
import time

import numpy as np
import torch
import balatro_env as be
import packed
import policy as po
import evalkit
from branch_budget import SearchBudget

PUBLIC = ("obs_f", "obs_i", "mask_b", "mask_i")
ACORN = be.blind_keys().index("bl_final_acorn") + 1


def paired_delta(q):
    """Signed estimate for the already sampled action, never an action index."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (2, 4) or not np.isfinite(q).all():
        raise ValueError("need two complete, paired sets of value estimates")
    return float((q[0] - q[1]).mean())


def tensors(arrays, rows, device):
    # Integer-array indexing already makes a private copy.
    return packed.unpack({k: torch.as_tensor(arrays[k][rows], device=device) for k in PUBLIC})


def distinct_rows(arrays, live):
    """Only reuse V for identical packed observations AND legal masks in this call."""
    indices, first, inverse = {}, [], []
    for lane in live:
        key = tuple(arrays[k][lane].tobytes() for k in PUBLIC)
        if key not in indices:
            indices[key] = len(first)
            first.append(lane)
        inverse.append(indices[key])
    return np.asarray(first, dtype=np.intp), np.asarray(inverse, dtype=np.intp)


def compact_values(arrays, live, model, device):
    # Never merge rewards, termination flags, or simulation states. No recurrent
    # memory is used by the night policy. Each world keeps its own weight.
    unique, inverse = distinct_rows(arrays, live)
    host = packed.obs_dict(arrays["obs_f"][unique], arrays["obs_i"][unique])
    count = int(po.token_counts_np(host).max())
    k = po.pick_k(count, getattr(model, "k_buckets", (93,)))
    if k < count:
        raise ValueError("branch token count exceeds policy capacity")
    o, m = tensors(arrays, unique, device)
    values = model.value_only(o, m, k_tokens=k).float().cpu().numpy()
    return values[inverse], len(unique)


def equivalent(a, b):
    if a[po.IP_TYPE] != b[po.IP_TYPE]:
        return False
    def slots(row):
        return tuple(sorted(row[po.IP_TGT:po.IP_TGT+2]))
    if a[po.IP_TYPE] == po.A_REARRANGE:
        return slots(a) == slots(b)
    if a[po.IP_TYPE] == po.A_MOVE_J:
        i,j = a[po.IP_PTR],a[po.IP_TGT]
        if abs(i-j) == 1 and (j,i) == (b[po.IP_PTR],b[po.IP_TGT]):
            return True
    return np.array_equal(a[:po.IP_NTOK], b[:po.IP_NTOK])


class BranchFeedback:
    """A second independent sample from the same policy on random rollout rows.

    Two actions x four worlds x one step. In observe-only mode weight is zero.
    A one-step bootstrap can be biased, so this is opt-in and logged separately.
    """
    def __init__(self, root, seed, weight):
        if not 0 <= weight <= 1:
            raise ValueError("invalid comparison weight")
        self.path = root / "branch_feedback.csv"
        self.seed, self.weight = seed, weight
        self.base_s = 0.  # no work until a complete unbranched update is timed
        self.estimate = .025
        self.budget = SearchBudget()

    def begin(self, steps, lanes, global_step):
        self.budget.begin_update(self.base_s)
        self.rng = random.Random(f"branch/{self.seed}/{global_step}")
        self.plan = {t:self.rng.randrange(lanes) for t in self.rng.sample(range(steps), min(16,steps))}
        self.samples = []
        self.rejected = self.duplicates = self.world_steps = 0
        self.value_rows = self.unique_value_rows = 0

    def ended(self, done):
        for lane in np.flatnonzero(done):
            self.budget.end_episode(int(lane))

    @torch.no_grad()
    def observe(self, t, vec, arrays, ip, model, device, amp, gamma, zero_time, resample=None):
        lane = self.plan.get(t)
        if lane is None or not self.budget.reserve(lane, 2, self.estimate):
            return
        start = time.perf_counter()
        delta = None
        try:
            devices = [device] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), torch.autocast(
                    device.type, dtype=amp, enabled=amp is not None):
                # Do not touch the actor's RNG, including other GPUs.
                torch.random.default_generator.manual_seed(self.rng.getrandbits(63))
                if devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(self.rng.getrandbits(63))
                delta = self._compare(lane, vec, arrays, ip[lane], model, device, gamma, zero_time, resample)
        finally:
            elapsed = time.perf_counter() - start
            ok = self.budget.finish(elapsed)
            self.estimate = max(elapsed, .8*self.estimate)
        if ok and delta is not None:
            self.samples.append((t,lane,delta))
        elif delta is None:
            self.rejected += 1

    def _compare(self, lane, vec, arrays, anchor, model, device, gamma, zero_time, resample=None):
        host = packed.obs_dict(arrays["obs_f"], arrays["obs_i"])
        if host["global_ids"][lane,1] == ACORN:
            return None
        if resample is None:
            obs, mask = tensors(arrays, [lane], device)
            other = model.act(obs,mask,greedy=False)["ipack"][0].cpu().numpy()
        else:
            other = resample(lane)
        if not anchor[po.IP_VALID] or not other[po.IP_VALID]:
            return None
        if equivalent(anchor, other):
            self.duplicates += 1
            return None
        worlds = self.rng.sample(range(1 << 60), 4)
        scratch = vec.fork_worlds(lane, worlds*2)
        b = scratch.buffers()
        if any(not np.all(b[k] == arrays[k][lane]) for k in PUBLIC):
            return None
        a = np.repeat(np.stack((anchor,other)), 4, axis=0)
        types, sub, ptr, tgt, ntgt = po.unpack_ipack_np(a)
        evalkit.require_policy_actions(types, packed.unpack(b)[1]["action_type_mask"])
        scratch.step_arrays(*(np.ascontiguousarray(x) for x in (types,sub,ptr,tgt,ntgt)))
        self.world_steps += 8
        if b["fallback"].any() or b["truncated"].any():
            return None
        q = b["reward"].astype(np.float64)
        live = np.flatnonzero(~b["terminated"].astype(bool))
        if len(live):
            host = packed.obs_dict(b["obs_f"], b["obs_i"])
            if (host["global_ids"][live,1] == ACORN).any():
                return None
            discounts = np.full(len(live), gamma, dtype=np.float64)
            if zero_time:
                discounts[np.isin(types[live], [po.A_MOVE_J, po.A_REARRANGE, po.A_REACH])] = 1.
            values, count = compact_values(b, live, model, device)
            self.value_rows += len(live)
            self.unique_value_rows += count
            q[live] += discounts * values
        return paired_delta(q.reshape(2,4)) if np.isfinite(q).all() else None

    def adjust(self, adv):
        """Add weight * paired Q difference to the sampled row after PPO normalization."""
        if not self.samples or not self.weight:
            return adv
        out = adv.clone()
        t, lane, diff = zip(*self.samples)
        out[list(t),list(lane)] += self.weight * adv.new_tensor(diff)
        return out

    def finish(self, global_step, active_s):
        b = self.budget
        row = dict(global_step=global_step, weight=self.weight, attempted=b.triggers,
                   world_steps=self.world_steps, usable=len(self.samples), duplicate=self.duplicates,
                   rejected=self.rejected, skipped_budget=b.skips, overruns=b.overruns,
                   limit_s=b.limit, branch_s=b.seconds, value_rows=self.value_rows,
                   unique_value_rows=self.unique_value_rows,
                   mean_abs_delta=sum(abs(x[2]) for x in self.samples)/max(len(self.samples),1))
        with self.path.open("a", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        # Don't let one cold call disable all future comparisons. Only lower
        # the forecast after a whole skipped update. The time cap still applies.
        if b.limit and not b.triggers and b.skips:
            self.estimate = max(.005, .8*self.estimate)
        self.base_s = max(0., active_s-b.seconds)
