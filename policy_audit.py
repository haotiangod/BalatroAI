"""Policy-only training configuration and source audit.

The engine must never play for the policy. This module is the single place that says what
"forcing" means and checks a training configuration, a command line, a finished run's
config.json, or a run directory against it.

Automatic ordering, tactical selectors, scripted demonstrations and fixed
preview priors were removed. Require explicit neutral settings on training
commands, manual target order and finite movement budgets. Reject incompatible
checkpoint metadata even when the same settings would be ignored by the engine.
The source scan is a regression check, not a replacement for execution tests.

Usage:
  python policy_audit.py <run-dir>                 # audit a run's config.json / plan.json
  python policy_audit.py --env-json '{...}'        # audit an env config
  python policy_audit.py --command "..."           # audit a trainer command line
  python policy_audit.py --scan <dir>              # scan Python and PowerShell sources for forced-play code
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
import shlex
import sys

PV_KEYS = ("pv_prior", "pv_prior_discard", "pv_prior_anneal")
EXTERNAL_LABELS = ("teacher", "teacher_v2", "coach", "demo", "expert_bc")
TARGETED_TEMPERATURES = ("voucher_temperature", "blind_temperature")

REWARD_ZERO_FIELDS = (
    "live_progress", "reward_position_clear", "reward_blind_base", "reward_ante_clear",
    "reward_boss_extra", "score_coef", "money_coef", "deck_quality_coef", "step_penalty",
    "reward_margin_coef", "reward_post_goal_ante", "reward_loss_frac_scale",
)
REWARD_EXACT = {
    "reward_win_bonus": 1.0,
    "reward_loss_fixed": -1.0,
    "reward_margin_decades": 1.0,
}
REWARD_CONTRACT_FIELDS = REWARD_ZERO_FIELDS + ("reward_blind_scale_with_ante",) + tuple(REWARD_EXACT)


def reward_contract_problems(env, *, require_complete: bool = False) -> list[str]:
    """Terminal-only reward contract: zero shaping, +1 for the win, -1 for the loss.

    Every reward field that appears must be a finite non-boolean number; all shaping and
    progress coefficients must be exactly zero, and the three terminal values must be
    1 / -1 / 1. ``require_complete`` additionally demands all sixteen keys, so the engine
    can never fall back to the Rust ``RewardConfig::default()`` (which still pays
    blind_base 0.15, boss_extra 0.10 and win_bonus 2.0).
    """
    if not isinstance(env, dict):
        return ["env config is not an object: %r" % (env,)]
    v: list[str] = []
    if require_complete:
        for key in REWARD_CONTRACT_FIELDS:
            if key not in env:
                v.append(f"env {key} missing: the terminal-reward contract must be passed in full")
    for key in REWARD_CONTRACT_FIELDS:
        if key not in env:
            continue
        value = env[key]
        if key == "reward_blind_scale_with_ante":
            if value is not False:
                v.append(f"env reward_blind_scale_with_ante must be explicitly false (got {value!r})")
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            v.append(f"env {key} must be a finite non-boolean number (got {value!r})")
            continue
        if key in REWARD_ZERO_FIELDS:
            if value != 0:
                v.append(f"env {key} must be 0: shaping and progress rewards are disabled (got {value!r})")
        elif value != REWARD_EXACT[key]:
            v.append(f"env {key} must be {REWARD_EXACT[key]} (got {value!r})")
    for key, value in env.items():
        if key in REWARD_CONTRACT_FIELDS or value is None:
            continue
        if key.startswith("reward_") or key in (
                "live_progress", "score_coef", "money_coef", "deck_quality_coef", "step_penalty"):
            v.append(f"env {key} is not part of the terminal-reward contract")
    return v



def audit_preferences(cfg):
    """The self-training route cannot assign action labels or favor a named choice."""
    problems = [f"{key} supplies external labels" for key in EXTERNAL_LABELS if cfg.get(key)]
    for key in TARGETED_TEMPERATURES:
        try:
            if float(cfg.get(key, 1)) == 1:
                continue
        except (ValueError, TypeError):
            pass
        problems.append(f"{key} must be 1 for neutral self-training")
    return problems


def audit_env(env, *, require_complete_rewards: bool = False) -> list[str]:
    """Violations of the no-forced-play and terminal-reward rules in one env config dict."""
    if not isinstance(env, dict):
        return ["env config is not an object: %r" % (env,)]
    v: list[str] = []
    if type(env.get("observe_last_tarot_planet", False)) is not bool or (
            env.get("observe_last_tarot_planet") and env.get("obs_version") != 5):
        v.append("observe_last_tarot_planet must be boolean and requires v5 if enabled")
    for k in ("auto_card_order", "auto_order"):
        if env.get(k) is not False:
            v.append("env %s must be explicitly false (got %r)" % (k, env.get(k)))
    if env.get("mask_unmodeled_skips", False) is not False:
        v.append("the policy decides whether to skip")
    for k in env:
        if k.startswith("tactician"):
            v.append("env %s must be unset (got %r): an engine tactician picks the play" % (k, env.get(k)))
    for k in ("build_goal", "build_goal_mix", "build_goal_switch", "reward_type_play"):
        if env.get(k) is not None:
            v.append("env %s must be unset (got %r): targeted hand-type preferences" % (k, env.get(k)))
    for key, limit in (("move_budget", 2**31-1), ("hand_move_budget", 2**32-1)):
        budget = env.get(key, 0 if key == "hand_move_budget" else None)
        if type(budget) is not int or not 0 <= budget <= limit:
            v.append(f"env {key} must be a finite nonnegative integer (got {budget!r})")
    if env.get("ordered_targets") is not True:
        v.append("env ordered_targets must be true (got %r): the policy's Death click order must be honoured"
                 % (env.get("ordered_targets"),))
    goal = env.get("goal_ante")
    if goal is not None and (type(goal) is not int or goal != 8):
        v.append("env goal_ante must be 8: the ante-8 boss ends the run (got %r)" % (goal,))
    for key in ("goal_ante_mix", "goal_mix"):
        if env.get(key) is not None:
            v.append("env %s must be unset: the goal horizon is fixed at ante 8" % key)
    if env.get("endless") is True:
        v.append("env endless must be false: the run ends when the ante-8 boss falls")
    v += reward_contract_problems(env, require_complete=require_complete_rewards)
    return v


def _split_argv(argv) -> dict:
    d: dict[str, str] = {}
    i = 0
    argv = list(argv)
    while i < len(argv):
        a = str(argv[i])
        if a.startswith("--") and "=" in a:
            k, val = a.split("=", 1)
            d[k] = val
            i += 1
        elif a.startswith("--"):
            if i + 1 < len(argv) and not str(argv[i + 1]).startswith("--"):
                d[a] = str(argv[i + 1])
                i += 2
            else:
                d[a] = "true"
                i += 1
        else:
            i += 1
    return d


def audit_argv(argv) -> list[str]:
    """Violations on a trainer argv (without the program name is fine)."""
    d = _split_argv(argv)
    v = audit_preferences({k[2:].replace("-", "_"): x for k,x in d.items()})
    if "--same-luck" in d:
        v.append("--same-luck passed: the demo's forced actions must not enter training")
    ej = d.get("--env-json")
    if ej is None:
        v.append("--env-json missing: cannot prove auto_card_order/auto_order are off")
    else:
        try:
            env_ = json.loads(ej)
        except Exception as e:  # noqa: BLE001
            v.append("--env-json is not valid JSON: %s" % e)
        else:
            v += audit_env(env_, require_complete_rewards=True)
    for k in ("--pv-prior", "--pv-prior-discard", "--pv-prior-anneal"):
        try:
            x = float(d.get(k, 0))
        except ValueError:
            v.append("%s is not a number: %r" % (k, d.get(k)))
            continue
        if x != 0:
            v.append("%s must be 0 (got %s): preview-score prior is a forced-best-score bias" % (k, d.get(k)))
    return v


def audit_command(cmd) -> list[str]:
    """Audit a full command list (program + arguments)."""
    return audit_argv(list(cmd)[1:])


def audit_config(cfg: dict) -> list[str]:
    """Audit a trainer config.json / argparse dump."""
    v = audit_preferences(cfg)
    ej = cfg.get("env_json")
    if isinstance(ej, str):
        try:
            env = json.loads(ej) if ej else {}
        except Exception as e:  # noqa: BLE001
            return ["config env_json is not valid JSON: %s" % e]
    else:
        env = ej or {}
    if not env:
        v.append("config.json has no env_json")
    v += audit_env(env, require_complete_rewards=True)
    for k in PV_KEYS:
        try:
            x = float(cfg.get(k, 0) or 0)
        except (TypeError, ValueError):
            x = float("nan")
        if x != 0:
            v.append("config %s must be 0 (got %r)" % (k, cfg.get(k)))
    for key in ("guard_moves","eval_guard_moves"):
        if cfg.get(key) not in (None, -1):
            v.append(f"{key} may not constrain policy moves")
    if cfg.get("same_luck"):
        v.append("config same_luck is on")
    return v


def require_same_experiment(cfg, action_family, zero_time, branch_weight, observe_history=False):
    """A watchdog restart must preserve the switches of the last completed update."""
    env = cfg.get("env_json") or {}
    if isinstance(env, str):
        env = json.loads(env)
    saved = (cfg.get("p1_action_family"), cfg.get("p1_zero_time_moves", False),
             cfg.get("self_branch_weight"), env.get("observe_last_tarot_planet", False))
    if saved != (action_family, zero_time, branch_weight, observe_history):
        raise ValueError(f"resume would change the self-training experiment, saved={saved}")


def require_night_parent(ck):
    """Reject old or action-conditioned runs before any model or optimizer is restored."""
    if not ck.get("optim") or not ck.get("model") or ck.get("pv_anneal"):
        raise ValueError("need a training checkpoint without a preview schedule")
    cfg = ck.get("config") or {}
    problems = audit_config(cfg)
    if type(cfg.get("policy_only_abi")) is not int or cfg["policy_only_abi"] != 1:
        problems.append("missing policy-only provenance")
    if not cfg.get("p1_enabled") or not all(k in cfg for k in (*PV_KEYS, "same_luck")):
        problems.append("missing P1 self-training settings")
    if problems:
        raise ValueError("incompatible night parent: " + ", ".join(problems))


def audit_run(run_dir) -> list[str]:
    run = Path(run_dir)
    cfgp = run / "config.json"
    if not cfgp.is_file():
        return ["no config.json in %s" % run]
    problems = audit_config(json.loads(cfgp.read_text(encoding="utf8")))
    # A resumed process restarts the cumulative fallback counter at zero.
    progress = run / "progress.csv"
    if progress.is_file():
        with progress.open(encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f), 2):
                if row.get("fallback") != "0":
                    problems.append(f"progress.csv line {i}: nonzero or missing fallback count")
                    break
    return problems


def write_audit(run_dir, problems, extra=None) -> Path:
    p = Path(run_dir) / "audit_forced_play.json"
    p.write_text(json.dumps({
        "checked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "pass": not problems,
        "problems": list(problems),
        "extra": extra or {},
    }, indent=2, ensure_ascii=False), encoding="utf8")
    return p


FORCED_PATTERNS = (
    ("override escape", r"ALLOW_LEGACY_FORCED_ORDER|LEGACY_FORCED_ORDER_OK"),
    ("active first legal substitute", r"legal_actions\([^)]*\)\s*\[0\]|\bfill_fallbacks\("),
    ("expert override", r"\.expert_actions\(|\btactician_override\("),
    ("order solver", r"\.best_joker_order_|\.preview_subset\w*_best_order|\.auto_order_after\("),
    ("auto_order enabled", r"""(?i)\bauto_order\b["']?\s*[:=]\s*\$?true\b"""),
    ("auto_card_order enabled", r"""(?i)\bauto_card_order\b["']?\s*[:=]\s*\$?true\b"""),
    ("ordered_targets disabled", r"""(?i)\bordered_targets\b["']?\s*[:=]\s*\$?false\b"""),
    ("effective pv_prior", r"""(?i)\bpv_?prior(?:_?discard|_?anneal)?\b["']?\s*[=:]\s*(?!0(?:\.0+)?(?![.\d]))[-+]?[0-9.]+"""),
)

SCAN_SKIP = {"target", "runs", ".venv", "node_modules", "__pycache__", ".git", "output", "code", "checkpoints"}


def scan_sources(root) -> tuple[list[str], list[str]]:
    """No whitelist. Any covered violation fails the audit."""
    import re
    root = Path(root)
    pats = [(name, re.compile(rx)) for name, rx in FORCED_PATTERNS]
    bad, legacy = [], []
    for f in sorted([*root.rglob("*.py"), *root.rglob("*.ps1"), *root.rglob("*.rs")]):
        if any(part in SCAN_SKIP for part in f.relative_to(root).parts):
            continue
        if f.name == "policy_audit.py":   # defines the patterns
            continue
        try:
            text = f.read_text(encoding="utf8")
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for name, rx in pats:
                if rx.search(line):
                    bad.append(f"{f}:{i}: [{name}] {line.strip()[:120]}")
    return bad, legacy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default="")
    ap.add_argument("--env-json", default="")
    ap.add_argument("--command", default="")
    ap.add_argument("--scan", default="")
    a = ap.parse_args(argv)
    if a.scan:
        bad, legacy = scan_sources(a.scan)
        if bad:
            print("FAIL (forced-play source scan):")
            for x in bad:
                print("  -", x)
            return 1
        print("PASS (forced-play source scan)")
        return 0
    if a.env_json:
        problems = audit_env(json.loads(a.env_json), require_complete_rewards=True)
    elif a.command:
        problems = audit_argv(shlex.split(a.command))
    elif a.run_dir:
        problems = audit_run(a.run_dir)
    else:
        ap.error("give a run dir, --env-json or --command")
    if problems:
        print("FAIL (forced-play audit):")
        for x in problems:
            print("  -", x)
        return 1
    print("PASS (forced-play audit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
