"""Compare play vs skip once in paired, greedy, local Blue/Gold games."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from skip_report import pairs_by_tag, summarize, write_report
from evaluate_pair import ENGINE, evalkit, lower_priority, packed


PLAY = evalkit.ACTION_NAMES.index("select_blind")
SKIP = evalkit.ACTION_NAMES.index("skip_blind")
TAGS = evalkit.be.tag_keys()


class PairedChoice:
    """Use evalkit's legal override hook once. Even lanes play, odd lanes skip."""

    def __init__(self, ante, blind):
        self.ante = ante
        self.blind = blind
        self.completed = 0

    def reset_chunk(self, n, seeds):
        if n % 2 or seeds[::2] != seeds[1::2]:
            raise ValueError("Each adjacent pair needs the same opening seed")
        self.tag = np.full(n, -1, dtype=int)
        self.original = np.full(n, -1, dtype=int)
        self.boss = np.zeros(n, dtype=int)
        self.skips = np.zeros(n, dtype=int)

    def before(self, arrays, active):
        pass

    def after(self, arrays, ip, active, replan, vec=None):
        # Layout of the pinned engine's src/spec.rs. BlindSelect is state 0.
        g = packed.obs_dict(arrays["obs_f"], arrays["obs_i"])["global"]
        ante = np.rint(8 * g[:, 17]).astype(int)
        self.live_boss = np.where(g[:, 12] > .5, ante, 0)
        target = (active & (self.tag < 0) & (g[:, 0] > .5) & (ante == self.ante)
                  & (g[:, 6 + self.blind] > .5))
        if target.any():
            if not np.array_equal(target[::2], target[1::2]):
                raise ValueError("Pair reached different decisions")
            ix = np.flatnonzero(target)[::2]
            for key in ("obs_f", "obs_i", "mask_b", "mask_i"):
                if not np.array_equal(arrays[key][ix], arrays[key][ix + 1]):
                    raise ValueError(f"Unmatched observations in {key}")
            legal = packed.mask_dict(arrays["mask_b"], arrays["mask_i"])["action_type_mask"]
            if not legal[target][:, [PLAY, SKIP]].all():
                raise ValueError("Both actions must be legal")
            start = 185 + self.blind * len(TAGS)
            tags = g[target, start:start + len(TAGS)]
            if not (tags.sum(axis=1) == 1).all():
                raise ValueError("Missing or ambiguous tag")
            self.tag[target] = tags.argmax(axis=1)
            self.original[target] = ip[target, evalkit.IP_TYPE]
            ip[ix, evalkit.IP_TYPE] = PLAY
            ip[ix + 1, evalkit.IP_TYPE] = SKIP
        self.skips += active & (ip[:, evalkit.IP_TYPE] == SKIP)
        return ip

    def pre(self, vec, arrays, a_type, ip, active, seeds, steps):
        pass

    def post(self, arrays, active):
        cleared = active & (arrays["blind_cleared"] > 0)
        self.boss[cleared] = np.maximum(self.boss[cleared], self.live_boss[cleared])

    def row_extra(self, i):
        return dict(arm="skip" if i % 2 else "play",
                    tag=TAGS[self.tag[i]] if self.tag[i] >= 0 else "",
                    original=int(self.original[i]), highest_boss=int(self.boss[i]),
                    skips=int(self.skips[i]))

    def flush_census(self, append=False):
        self.completed += len(self.tag) // 2
        print(f"{self.completed} pairs evaluated", flush=True)


def opening_seeds(first, n, tag, panel="DEV"):
    """Select by the visible small-blind tag alone, before any policy action."""
    if not tag:
        return evalkit.panel_seeds(panel, n, first)
    if panel != "DEV":
        raise ValueError("Filtered panels are for development only")
    found = []
    idx = TAGS.index(tag)
    for start in range(first, 100000, 256):
        seeds = evalkit.panel_seeds("DEV", min(256, 100000 - start), start)
        vec = evalkit.be.BalatroVecEnv(len(seeds), dict(
            stake=8, deck="blue", unlock_mode="full", obs_version=5,
            auto_order=True, preview=True), threads=4)
        host, arrays = packed.alloc_buffers(len(seeds), pin_memory=False)
        vec.bind_buffers(arrays)
        vec.reset_arrays(seeds)
        g = packed.obs_dict(arrays["obs_f"], arrays["obs_i"])["global"]
        found.extend(seeds[i] for i in np.flatnonzero(g[:, 185 + idx] > .5))
        if len(found) >= n:
            return found[:n]
    raise ValueError("Insufficient matching openings in this seed range")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ENGINE / "runs/bg-pair-5m-blind/checkpoints/final_model.pt")
    parser.add_argument("--ante", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--blind", choices=["small", "big"], default="small")
    parser.add_argument("--first", type=int, default=5000)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--panel", choices=("DEV", "TST"), default="DEV")
    parser.add_argument("--opening-tag", choices=TAGS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 1 or args.first < 0 or args.first + args.n > 100000:
        parser.error("Invalid panel range")
    if args.opening_tag and (args.ante != 1 or args.blind != "small" or args.panel != "DEV"):
        parser.error("Tag filtering requires a DEV opening small blind")
    args.out.mkdir(parents=True, exist_ok=False)
    lower_priority()
    torch.set_num_threads(2)
    device = torch.device("cuda")
    policy = evalkit.load_policy(args.model, device, obs_version=5).eval()
    seeds = opening_seeds(args.first, args.n, args.opening_tag, args.panel)
    probe = PairedChoice(args.ante, int(args.blind == "big"))
    rows, stats = evalkit.run_panel(
        policy, [s for s in seeds for _ in range(2)], device=device, stake=8, unlock="full",
        deck="blue", greedy=True, guard_moves=2, amp_dtype=torch.float16, threads=8,
        chunk=512, step_cap=512, env_extra=dict(obs_version=5, auto_order=True, preview=True),
        shop_strategy=probe, trace=probe)
    evalkit.write_rows(rows, args.out / "games.csv")
    if stats.get("env_fallbacks") or stats.get("guard_fallbacks"):
        raise ValueError("An action was replaced")
    truncated = []
    groups = pairs_by_tag(rows, seeds, excluded=truncated)
    if not groups or (args.ante == 1 and args.blind == "small"
                      and len(groups["all"]) + len(truncated) != args.n):
        raise ValueError("Missing openings")
    if args.opening_tag and any(r["tag"] != args.opening_tag for r in rows):
        raise ValueError("Wrong tag in filtered panel")
    summary = {tag: summarize(pairs, args.ante) for tag, pairs in groups.items()}
    data = dict(panel=args.panel, first=args.first, n=args.n, ante=args.ante, blind=args.blind, stats=stats,
                opening_tag=args.opening_tag, last_seed=seeds[-1], truncated_pairs=truncated,
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), groups=summary)
    (args.out / "summary.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    write_report(args.out, rows, seeds, args.ante, args.blind)
    print(f"Excluded {len(truncated)} truncated pairs", summary["all"])


if __name__ == "__main__":
    main()
