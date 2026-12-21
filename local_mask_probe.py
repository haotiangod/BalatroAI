"""Small CPU-only regression panel for the completed bg-local-1220-quiet run."""
import os
import sys
import time
import json
from collections import Counter

from voucher_train import ENGINE, sha

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["RAYON_NUM_THREADS"] = "1"
sys.path.insert(0, str(ENGINE / "python"))
import numpy as np
import torch
import balatro_env as be
import evalkit
import packed
import policy as po
from train_v3 import MoveStats

WEIGHT = ENGINE / "runs/bg-local-1220-quiet/checkpoints/latest.pt"
DIGEST = "0863e0db2abd56b9dcec426830a12c03b73a7e5b0e35cdfda41d6d9c698a7a56"
N, CAP = 8, 128
MOVES = (po.A_MOVE_J, po.A_REARRANGE, po.A_REACH)


def check_time(end):
    if time.monotonic() >= end:
        raise TimeoutError("CPU diagnostic budget exhausted; discard partial panel")


class Trace:
    """One batch, with held terminal rows excluded from all counts."""
    def __init__(self, end):
        self.end = end
        self.stats = MoveStats(N)
        self.count = self.unchanged = self.joker_available = 0

    def pre(self, vec, arrays, types, ip, active, seeds, steps):
        check_time(self.end)
        obs, mask = packed.unpack(arrays)
        self.joker_available += int((active & mask["action_type_mask"][:, po.A_MOVE_J].astype(bool)).sum())
        self.count += int(active.sum())
        self.stats.step(np.where(active, types, -1), ~active, ip[:, po.IP_PTR],
                        ip[:, po.IP_TGT], ip[:, po.IP_TGT + 1])
        self.swaps = active & (types == po.A_REARRANGE)
        self.before = obs["hand"][self.swaps].copy()

    def post(self, arrays, active):
        after = packed.unpack(arrays)[0]["hand"][self.swaps]
        self.unchanged += int((after == self.before).all(axis=(1, 2)).sum())


def copy_case(model, cfg, pair, end):
    """Same synthetic opener. Stop before executing the first non-move."""
    vec = be.BalatroVecEnv(1, dict(cfg, deck="blue", stake=8, unlock_mode="full",
                                  start_kit={"jokers": pair}), threads=1)
    host, arrays = packed.alloc_buffers(1, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([880])
    z = np.zeros(1, np.int64)
    # Fixture setup only: enter the first blind.
    vec.step_arrays(z, z, z, np.full((1, 3), -1, np.int64), z)
    moves = MoveStats(1)
    for i in range(22):  # 8 hand + 8 joker + 5 reach + one non-move
        check_time(end)
        obs, mask = packed.unpack(host)
        if arrays["fallback"].any() or arrays["terminated"].any() or arrays["truncated"].any():
            raise RuntimeError("unexpected end or substitution in fixture")
        if not i:
            assert mask["action_type_mask"][0, po.A_MOVE_J]
            initial = obs["hand"].clone()
        action = model.act(obs, mask, greedy=True)
        types, sub, src, dst, nt = packed.actions_to_arrays(action)
        evalkit.require_policy_actions(types, mask["action_type_mask"].numpy())
        if types[0] not in MOVES:
            return initial, dict(stop=evalkit.ACTION_NAMES[types[0]], moves=moves.row())
        vec.step_arrays(types, sub, src, dst, nt)
        moves.step(types, np.zeros(1, bool), src, dst[:, 0], dst[:, 1])
    raise RuntimeError("movement budget exceeded")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    end = start + 60
    if sha(WEIGHT) != DIGEST:
        raise ValueError("unexpected checkpoint")
    cpu = torch.device("cpu")
    model = evalkit.load_policy(WEIGHT, cpu).eval()
    cfg = evalkit.eval_env_extra(None, model)
    assert cfg["preview"] and cfg["observe_last_tarot_planet"]
    assert cfg["hand_move_budget"] == cfg["move_budget"] == 8
    trace = Trace(end)
    rows, stats = evalkit.run_panel(model, evalkit.panel_seeds("TST", N, 96000),
        device=cpu, stake=8, unlock="full", deck="blue", greedy=True, amp_dtype=None,
        threads=1, chunk=N, step_cap=CAP, env_extra=cfg, trace=trace)
    totals = {k: sum(r[k] for r in rows) for k in ("steps", "blinds", "won", "truncated")}
    assert len(rows) == N and totals["steps"] == trace.count == stats["env_steps"]
    print(json.dumps(dict(totals=totals, ante=Counter(r["final_ante"] for r in rows),
        moves=dict(zip(MoveStats.columns, trace.stats.row())), unchanged_hand=trace.unchanged,
        joker_available=trace.joker_available, stats=stats)), flush=True)
    reference = None
    for joker in ("j_blueprint", "j_brainstorm"):
        for pair in ([joker, "j_joker"], ["j_joker", joker]):
            hand, result = copy_case(model, cfg, pair, end)
            if reference is not None:
                assert torch.equal(hand, reference)
            reference = hand
            print(pair, result)
    check_time(end)
    print("elapsed_s", round(time.monotonic() - start, 3))


if __name__ == "__main__":
    main()
