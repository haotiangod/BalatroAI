"""Shared Blue/Gold settings and read-only checkpoint digests."""
import csv
import hashlib
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "work/Forkei-BalatroAI/engine-py"
BASE = 8_159_232
PARENT = "bc6c931cb4bf8ef82b819e4b87fba9b04ad0a6755150634514aa0767ebfd3e6a"
ENV = dict(reward_blind_base=0., reward_ante_clear=0., reward_position_clear=.1,
           reward_blind_scale_with_ante=False, reward_boss_extra=0., reward_win_bonus=1.,
           reward_loss_frac_scale=0., reward_loss_fixed=-1., score_coef=0., money_coef=0.,
           deck_quality_coef=0., step_penalty=0., reward_margin_coef=0., reward_margin_decades=1.,
           obs_version=5, auto_card_order=False, auto_order=False, ordered_targets=True,
           move_budget=8, preview=True)
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
