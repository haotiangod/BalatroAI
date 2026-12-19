"""Evaluate the common parent and both reward branches on one fresh TST panel."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from compare_training import compare

ENGINE = Path(__file__).resolve().parent.parent / "work" / "Forkei-BalatroAI" / "engine-py"
sys.path.insert(0, str(ENGINE / "python"))
import evalkit
import packed
from resguard import lower_priority


class Behavior:
    """Read only active lanes. Count purchases separately from actual Joker occupancy."""

    def __init__(self):
        self.data = {}

    def pre(self, vec, arrays, a_type, ip, active, seeds, steps):
        obs = packed.PACKED["obs_f"]
        j = obs["jokers"]
        start = j["offset"]
        # J_PRESENT is column 0. In the pinned engine G_ANTE at 17 is ante / goal.
        nj = np.count_nonzero(arrays["obs_f"][:, start:start+j["len"]:j["shape"][1]], axis=1)
        ante = np.rint(8 * arrays["obs_f"][:, obs["global"]["offset"] + 17]).astype(int)
        offset = packed.PACKED["mask_b"]["action_type_mask"]["offset"]
        legal = arrays["mask_b"][:, offset:offset + len(evalkit.ACTION_NAMES)]
        sell = evalkit.ACTION_NAMES.index("sell_joker")
        reroll = evalkit.ACTION_NAMES.index("reroll")
        for i in np.flatnonzero(active):
            entry = self.data.setdefault(seeds[i], Counter())
            name = evalkit.ACTION_NAMES[a_type[i]] if a_type[i] >= 0 else "fallback"
            entry[name] += 1
            entry["peak_jokers"] = max(entry["peak_jokers"], int(nj[i]))
            if name == "select_blind" and ante[i] == 3:
                entry.setdefault("first_a3_jokers", int(nj[i]))
            if name == "end_shop":
                entry["leave_can_sell"] += int(legal[i, sell] > 0)
                entry["leave_can_reroll"] += int(legal[i, reroll] > 0)

    def post(self, arrays, active):
        pass

    def annotate(self, rows):
        for row in rows:
            entry = self.data[row["seed"]]
            for k in ("peak_jokers", "play", "discard", "buy", "buy_and_use", "sell_joker",
                      "open_pack", "reroll", "skip_blind", "end_shop",
                      "leave_can_sell", "leave_can_reroll"):
                row[k] = entry[k]
            row["first_a3_jokers"] = entry.get("first_a3_jokers", -1)


def validate_pair(parent, folders):
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    configs = []
    schedules = []
    for mode, folder in folders.items():
        if (folder / "parent.sha256").read_text(encoding="utf-8-sig").strip().lower() != digest:
            raise ValueError(f"Different parent for {mode}")
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        if (cfg["stake"], cfg["deck"], cfg["unlock_mode"], cfg["obs_version"],
                cfg["no_preview"]) != (8, "blue", "full", 5, False):
            raise ValueError(f"Unexpected task in {folder}")
        env = json.loads(cfg.pop("env_json"))
        expected = (0.1, 0.) if mode == "blind" else (0., 0.1)
        if (env.pop("reward_blind_base"), env.pop("reward_ante_clear")) != expected:
            raise ValueError(f"Unexpected reward in {folder}")
        cfg.pop("run_dir")
        configs.append((cfg, env))
        steps = (folder / "resources.csv").read_text(encoding="utf-8-sig")
        schedules.append([(int(r["global_step"]), int(r["next_seed"]))
                          for r in csv.DictReader(steps.splitlines())])
    if configs[0] != configs[1]:
        raise ValueError("Other training settings differ between branches")
    if not schedules[0] or schedules[0] != schedules[1]:
        raise ValueError("Step or seed schedules differ between branches")
    if schedules[0][-1][0] < configs[0][0]["total_steps"]:
        raise ValueError("Training stopped early")
    return digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parent", type=Path, help="trusted starting checkpoint")
    ap.add_argument("pair", type=Path, help="path prefix before -blind and -ante")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0)
    args = ap.parse_args()
    if args.n < 1 or args.first < 0:
        ap.error("Invalid TST seed range")
    lower_priority()
    torch.set_num_threads(2)
    folders = {mode: Path(f"{args.pair}-{mode}") for mode in ("blind", "ante")}
    digest = validate_pair(args.parent, folders)
    checkpoints = {"parent": args.parent}
    checkpoints.update({k: d / "checkpoints" / "final_model.pt" for k, d in folders.items()})
    seeds = evalkit.panel_seeds("TST", args.n, args.first)
    out = Path(f"{args.pair}-tst-{args.first}-{args.n}")
    out.mkdir(exist_ok=False)
    paths = []
    for tag, checkpoint in checkpoints.items():
        policy = evalkit.load_policy(checkpoint, torch.device("cuda"), obs_version=5)
        policy.eval()
        trace = Behavior()
        rows, stats = evalkit.run_panel(
            policy, seeds, device=torch.device("cuda"), stake=8, unlock="full", deck="blue",
            greedy=True, guard_moves=-1, amp_dtype=torch.float16, threads=8, chunk=512,
            env_extra=dict(obs_version=5, auto_order=False, auto_card_order=False, preview=True,
                           ordered_targets=True, move_budget=8, hand_move_budget=8), trace=trace)
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise ValueError("Missing or unexpected seeds")
        trace.annotate(rows)
        paths.append(out / f"{tag}.csv")
        evalkit.write_rows(rows, paths[-1])
        a3 = [r["first_a3_jokers"] for r in rows if r["first_a3_jokers"] >= 0]
        metrics = {k: sum(r[k] > 0 for r in rows) for k in (
            "sell_joker", "reroll", "skip_blind", "leave_can_sell", "leave_can_reroll")}
        summary = dict(parent_sha256=digest, panel="TST", first=args.first,
                       a3_first_jokers=dict(Counter(a3)), games_with_action=metrics,
                       **evalkit.summarize(rows), **stats)
        (out / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(tag, summary, flush=True)
        if stats.get("env_fallbacks") or stats.get("guard_fallbacks"):
            raise ValueError("Unexpected fallback in evaluation")
        del policy
    compare(paths)
    compare(paths[1:])


if __name__ == "__main__":
    main()
