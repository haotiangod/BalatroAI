"""Shared Blue/Gold settings and read-only checkpoint digests."""
import csv
import hashlib
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "work/Forkei-BalatroAI/engine-py"
BASE = 8_159_232
PARENT = "bc6c931cb4bf8ef82b819e4b87fba9b04ad0a6755150634514aa0767ebfd3e6a"
# Complete safe terminal-reward contract (2026-12-21). Every shaping / progress
# coefficient is explicitly zero and sent to the engine, so nothing can fall
# back to the Rust RewardConfig defaults. Only the terminal outcome pays:
# win +1, loss -1. See RULES.md and policy_audit.reward_contract_problems.
REWARD_FIELDS = (
    "live_progress", "reward_position_clear", "reward_blind_base",
    "reward_ante_clear", "reward_boss_extra", "score_coef", "money_coef",
    "deck_quality_coef", "step_penalty", "reward_margin_coef",
    "reward_post_goal_ante", "reward_loss_frac_scale",
    "reward_blind_scale_with_ante", "reward_win_bonus", "reward_loss_fixed",
    "reward_margin_decades",
)
ENV = dict(live_progress=0, reward_position_clear=0, reward_blind_base=0,
           reward_ante_clear=0, reward_boss_extra=0, score_coef=0, money_coef=0,
           deck_quality_coef=0, step_penalty=0, reward_margin_coef=0,
           reward_post_goal_ante=0, reward_loss_frac_scale=0,
           reward_blind_scale_with_ante=False, reward_win_bonus=1.0,
           reward_loss_fixed=-1.0, reward_margin_decades=1.0,
           obs_version=5, auto_card_order=False, auto_order=False, ordered_targets=True,
           move_budget=8, preview=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
