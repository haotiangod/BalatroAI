"""Check a matched pilot and measure unmodified greedy play on fresh openings."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from compare_training import paired_delta, throughput
from evaluate_pair import ENGINE, evalkit, lower_priority, packed
from probe_skip import PLAY, SKIP, TAGS

ARMS = {"blind": (0.1, 0., 1.), "position": (0., 0.1, 1.), "explore": (0., 0.1, 4.)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(parent, folders):
    if folders.keys() != ARMS.keys():
        raise ValueError("Expected all three pilot arms")
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    state = torch.load(parent, map_location="cpu", weights_only=False)
    start, cursor = state["global_step"], state["env_seed_index"]
    del state
    reference = None
    result = {}
    for arm, path in folders.items():
        if (path / "parent.sha256").read_text(encoding="utf-8-sig").strip().lower() != digest:
            raise ValueError("Parent differs")
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8-sig"))
        env = json.loads(cfg.pop("env_json"))
        modes = (env.pop("reward_blind_base"), env.pop("reward_position_clear"), cfg.pop("blind_temperature"))
        if (modes != ARMS[arm] or env["reward_ante_clear"] != 0 or env["reward_win_bonus"] != 1
                or env["reward_loss_fixed"] != -1 or env["reward_boss_extra"] != 0
                or env["reward_blind_scale_with_ante"]):
            raise ValueError(f"Incorrect reward or temperature for {arm}")
        if (cfg["stake"], cfg["deck"], cfg["obs_version"], cfg["unlock_mode"], env["preview"],
                env["auto_order"], cfg["amp"]) != (8, "blue", 5, "full", True, True, "fp16"):
            raise ValueError(f"Unexpected pilot settings for {arm}")
        cfg.pop("run_dir")
        steps = read_csv(path / "progress.csv")
        choices = read_csv(path / "blind_choices.csv")
        resources = read_csv(path / "resources.csv")
        schedule = [(r["global_step"], r["next_seed"]) for r in resources]
        stride = cfg["n_envs"] * cfg["rollout_len"]
        expected = [(str(start+i*stride), str(cursor+cfg["n_envs"]+i*stride))
                    for i in range(1, len(steps)+1)]
        if schedule != expected:
            raise ValueError("Unexpected step or seed cursor")
        if any([r["global_step"] for r in table] != [s for s, _ in schedule]
               for table in (steps, choices)):
            raise ValueError("Step log mismatch")
        if not steps or int(steps[-1]["global_step"]) != cfg["total_steps"] or any(int(r["fallback"]) for r in steps):
            raise ValueError("Incomplete training or action fallback")
        if any(not 0 <= int(r["skips"]) <= int(r["binary_choices"]) <= stride for r in choices):
            raise ValueError("Invalid decision counts")
        if not all(math.isfinite(float(r[k])) for r in steps
                   for k in ("loss_pi", "loss_v", "entropy", "approx_kl", "lr")):
            raise ValueError("Non-finite training statistics")
        current = (cfg, env, schedule, [r["lr"] for r in steps])
        if reference is not None and current != reference:
            raise ValueError("Schedule or other settings differ")
        reference = current
        speed = throughput(path, warmup=2) if len(steps) > 2 else {}
        result[arm] = dict(train_choices=sum(int(r["binary_choices"]) for r in choices),
                           train_skips=sum(int(r["skips"]) for r in choices),
                           speed=speed)
    return result


@torch.inference_mode()
def opening_probabilities(policy, device, seeds, chunk=128):
    """Score the legal SKIP action without stepping or changing the greedy policy."""
    if policy.blind_temperature != 1:
        raise ValueError("Natural probabilities require temperature 1")
    tags, probs = [], []
    for start in range(0, len(seeds), chunk):
        batch = seeds[start:start + chunk]
        vec = evalkit.be.BalatroVecEnv(len(batch), dict(
            stake=8, deck="blue", unlock_mode="full", obs_version=5,
            preview=True, auto_order=True), threads=2)
        host, arrays = packed.alloc_buffers(len(batch), pin_memory=False)
        vec.bind_buffers(arrays)
        vec.reset_arrays(batch)
        obs, masks = packed.unpack({k: host[k].to(device) for k in ("obs_f", "obs_i", "mask_b", "mask_i")})
        legal = masks["action_type_mask"]
        tag = obs["global"][:, 185:209]
        if not (legal[:, [PLAY, SKIP]].all() and (legal.sum(1) == 2).all() and (tag.sum(1) == 1).all()):
            raise ValueError("Ambiguous opening")
        k = evalkit.pick_k(int(evalkit.token_counts_np(packed.unpack(arrays)[0]).max()))
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            actions = policy.act(obs, masks, greedy=True, k_tokens=k)
            actions["a_type"] = torch.full_like(actions["a_type"], SKIP)
            logp = policy.evaluate(obs, masks, actions, k_tokens=k)["logp"]
        tags.extend(tag.argmax(1).cpu().tolist())
        probs.extend(logp.double().exp().cpu().tolist())
    if not probs or not all(0 <= p <= 1 for p in probs):
        raise ValueError("Invalid skip probability")
    return dict(n=len(probs), average=mean(probs), maximum=max(probs),
                by_tag={TAGS[t]: mean(p for p, a in zip(probs, tags) if a == t) for t in sorted(set(tags))})


class Trace:
    """Count only active decisions and actual boss clears, even with ante-reducing vouchers."""

    def __init__(self):
        self.records = {}

    def pre(self, vec, arrays, a_type, ip, active, seeds, steps):
        g = packed.obs_dict(arrays["obs_f"], arrays["obs_i"])["global"]
        legal = packed.mask_dict(arrays["mask_b"], arrays["mask_i"])["action_type_mask"]
        binary = legal[:, PLAY] & legal[:, SKIP] & (legal.sum(1) == 2)
        self.seeds = seeds
        self.boss = np.where(g[:, 12] > .5, np.rint(8 * g[:, 17]), 0).astype(int)
        for i in np.flatnonzero(active & (steps == 1)):
            if not binary[i] or g[i, 185:209].sum() != 1:
                raise ValueError("Unexpected opening")
            self.records[seeds[i]] = dict(tag=TAGS[g[i, 185:209].argmax()], highest_boss=0,
                                          choices=0, skips=0, all_skips=0)
        for i in np.flatnonzero(active & (binary | (a_type == SKIP))):
            record = self.records[seeds[i]]
            record["choices"] += int(binary[i])
            record["skips"] += int(binary[i] and a_type[i] == SKIP)
            record["all_skips"] += int(a_type[i] == SKIP)

    def post(self, arrays, active):
        for i in np.flatnonzero(active & (self.boss > 0) & (arrays["blind_cleared"] > 0)):
            r = self.records[self.seeds[i]]
            r["highest_boss"] = max(int(self.boss[i]), r["highest_boss"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prefix", type=Path, help="path prefix before -blind/-position/-explore")
    ap.add_argument("--first", type=int, default=2000)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--openings-only", action="store_true",
                    help="Report native skip probabilities on DEV05000-DEV07047 without running games")
    args = ap.parse_args()
    if args.first < 0 or args.n < 1 or args.first + args.n > 100000:
        ap.error("Invalid TST range")
    lower_priority()
    torch.set_num_threads(2)
    parent = ENGINE / "runs/bg-pair-5m-blind/checkpoints/final.pt"
    folders = {key: Path(f"{args.prefix}-{key}") for key in ARMS}
    training = validate(parent, folders)
    out = Path(f"{args.prefix}-tst-{args.first}-{args.n}")
    if not args.openings_only:
        out.mkdir(exist_ok=False)
    device = torch.device("cuda")
    seeds = evalkit.panel_seeds("TST", args.n, args.first)
    models = {"parent": parent, **{k: p / "checkpoints/final_model.pt" for k, p in folders.items()}}
    games = {}
    for key, model in models.items():
        pol = evalkit.load_policy(model, device, obs_version=5).eval()
        if pol.blind_temperature != 1:
            raise ValueError("Unexpected exploration during evaluation")
        if args.openings_only:
            info = opening_probabilities(pol, device, evalkit.panel_seeds("DEV", 2048, 5000))
            print(key, json.dumps(info, allow_nan=False), flush=True)
            del pol
            continue
        trace = Trace()
        rows, stats = evalkit.run_panel(
            pol, seeds, device=device, stake=8, unlock="full", deck="blue", greedy=True,
            guard_moves=2, amp_dtype=torch.float16, threads=8, chunk=256, step_cap=512,
            env_extra=dict(obs_version=5, auto_order=True, preview=True), trace=trace)
        if stats.get("guard_fallbacks") or stats.get("env_fallbacks"):
            raise ValueError("Fallback during evaluation")
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise ValueError("Seed mismatch")
        for r in rows:
            r.update(trace.records[r["seed"]])
        games[key] = {r["seed"]: r for r in rows}
        evalkit.write_rows(rows, out / f"{key}.csv")
        print(key, "completed", len(rows), "games", flush=True)
        del pol
    if args.openings_only:
        return
    valid = [s for s in seeds if not any(g[s]["truncated"] for g in games.values())]
    if not valid or any(len({g[s]["tag"] for g in games.values()}) != 1 for s in seeds):
        raise ValueError("No complete games or inconsistent openings")
    results = {}
    for key, indexed in games.items():
        rows = [indexed[s] for s in valid]
        diffs = [indexed[s]["highest_boss"] - games["blind"][s]["highest_boss"] for s in valid]
        delta, half = paired_delta(diffs)
        results[key] = dict(n=len(rows), truncated=sum(r["truncated"] for r in indexed.values()),
                            choices=sum(r["choices"] for r in rows), skips=sum(r["skips"] for r in rows),
                            all_skips=sum(r["all_skips"] for r in rows), wins=sum(r["won"] for r in rows),
                            boss3=sum(r["highest_boss"] >= 3 for r in rows),
                            mean_boss=mean(r["highest_boss"] for r in rows),
                            change_vs_blind=delta, half95=half if len(rows) > 1 else None)
        print(key, results[key], flush=True)
    data = dict(first=args.first, n=args.n, training=training, evaluation=results)
    (out / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
