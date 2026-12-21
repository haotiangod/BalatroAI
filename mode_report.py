"""Read-only mode report for a local training run.

The report deliberately keeps four things separate: direct policy outcomes,
information-mode auxiliary usage, training-time branch feedback, and any
explicitly declared forward search.  A branch feedback log is never treated as
evaluation-time forward search, and ``draw_lookahead`` is never promoted to
forward search.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys


def _read_json(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf8"))


def _number(value):
    if value is None or value == "":
        return 0.0
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _integer(value):
    return int(round(_number(value)))


def _env_config(cfg):
    if not isinstance(cfg, dict):
        return {}
    value = cfg.get("env_json", cfg.get("env", {}))
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _outcomes(path):
    result = {
        "file": path.is_file(),
        "scope": "training_rollouts_only",
        "held_out_evaluation": False,
        "games": 0,
        "wins": 0,
        "truncated": 0,
        "mean_final_ante": None,
        "mean_return": None,
        "mean_steps": None,
        "final_ante_counts": {},
        "counts": {
            "draw_rows": 0,
            "lookahead_rows": 0,
            "hand_searches": 0,
            "joker_searches": 0,
            "clears": 0,
            "shops": 0,
            "plays": 0,
            "discards": 0,
            "moves": 0,
        },
        "note": "Training-rollout aggregates; not a held-out win-rate estimate.",
    }
    if not path.is_file():
        return result
    ante_counts = Counter()
    totals = {key: 0.0 for key in ("final_ante", "return", "steps")}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            result["games"] += 1
            result["wins"] += _integer(row.get("won"))
            result["truncated"] += _integer(row.get("truncated"))
            for key in totals:
                totals[key] += _number(row.get(key))
            ante_counts[str(row.get("final_ante", ""))] += 1
            for key in result["counts"]:
                result["counts"][key] += _integer(row.get(key))
    n = result["games"]
    if n:
        result["mean_final_ante"] = totals["final_ante"] / n
        result["mean_return"] = totals["return"] / n
        result["mean_steps"] = totals["steps"] / n
        result["win_rate"] = result["wins"] / n
        result["truncated_rate"] = result["truncated"] / n
        result["final_ante_counts"] = dict(sorted(
            ante_counts.items(), key=lambda item: (item[0] == "", _number(item[0]))
        ))
    else:
        result["win_rate"] = None
        result["truncated_rate"] = None
    return result


def _branch_feedback(path):
    totals = {
        "attempted": 0, "world_steps": 0, "usable": 0, "duplicate": 0,
        "rejected": 0, "skipped_budget": 0, "overruns": 0, "value_rows": 0,
        "unique_value_rows": 0,
    }
    seconds = {"branch_s": 0.0, "limit_s": 0.0}
    latest = None
    rows = 0
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rows += 1
                for key in totals:
                    totals[key] += _integer(row.get(key))
                for key in seconds:
                    seconds[key] += _number(row.get(key))
                latest = {
                    "global_step": _integer(row.get("global_step")),
                    "branch_s": _number(row.get("branch_s")),
                    "usable": _integer(row.get("usable")),
                    "skipped_budget": _integer(row.get("skipped_budget")),
                    "overruns": _integer(row.get("overruns")),
                }
    return {
        "file": path.is_file(),
        "scope": "training_feedback_only",
        "evaluation_forward_search": False,
        "rows": rows,
        "totals": totals,
        "seconds": seconds,
        "latest": latest,
        "note": "Same-policy branch differences are training feedback, not evaluation search.",
    }


def _decision_speed(path):
    keys = ("rows", "nonmove_rows", "update_s", "play_rest_s", "learn_rest_s",
            "learn_excluding_rest_s", "nonmove_per_s", "nonmove_per_active_s")
    totals = {key: 0.0 for key in keys}
    latest = None
    rows = 0
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rows += 1
                for key in keys:
                    totals[key] += _number(row.get(key))
                latest = {"global_step": _integer(row.get("global_step"))}
                latest.update({key: _number(row.get(key)) for key in keys})
    return {"file": path.is_file(), "rows": rows, "totals": totals, "latest": latest}


def _progress(path):
    last = None
    updates = 0
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                updates += 1
                last = {
                    "update": _integer(row.get("update")),
                    "global_step": _integer(row.get("global_step")),
                    "episodes": _integer(row.get("episodes")),
                    "wall_min": _number(row.get("wall_min")),
                    "sps": _number(row.get("sps")),
                    "ram_free_gb": _number(row.get("ram_free_gb")),
                    "commit_free_gb": _number(row.get("commit_free_gb")),
                }
    return {"file": path.is_file(), "updates": updates, "last": last}


def _forward_search(plan, cfg, env):
    """Only a complete explicit forward_search block counts as real forward search."""
    sources = []
    for label, obj in (("plan", plan), ("config", cfg), ("env", env)):
        if isinstance(obj, dict) and isinstance(obj.get("forward_search"), dict):
            sources.append((label, obj["forward_search"]))
    base = {
        "enabled": False,
        "status": "disabled",
        "scope": "explicit_forward_search",
        "budget": None,
        "sources": [label for label, _ in sources],
        "note": "Only an explicit, complete forward_search block is classified here.",
    }
    if not sources:
        base["reason"] = "no explicit forward_search block in plan/config/env"
        return base

    enabled_values = [block.get("enabled") for _, block in sources
                      if isinstance(block.get("enabled"), bool)]
    if enabled_values and len(set(enabled_values)) > 1:
        base.update(status="conflict",
                    reason="plan/config/env disagree on forward_search.enabled")
        return base
    active = [(label, block) for label, block in sources if block.get("enabled") is True]
    if not active:
        base["reason"] = "explicit forward_search block is disabled"
        return base

    required = ("candidates", "worlds", "depth", "time_limit_s", "truncation_policy")
    problems = []
    budgets = []
    for label, block in active:
        missing = [key for key in required if key not in block]
        if missing:
            problems.append(f"{label}: missing " + ", ".join(missing))
            continue
        for key in ("candidates", "worlds", "depth"):
            value = block.get(key)
            if type(value) is not int or value <= 0:
                problems.append(f"{label}: {key} must be a positive integer")
        limit = block.get("time_limit_s")
        if (isinstance(limit, bool) or not isinstance(limit, (int, float))
                or not math.isfinite(limit) or limit <= 0):
            problems.append(f"{label}: time_limit_s must be positive and finite")
        if block.get("truncation_policy") not in ("error", "keep-live-action"):
            problems.append(f"{label}: invalid truncation_policy")
        budgets.append({key: block.get(key) for key in required})
    if problems:
        base.update(status="incomplete", reason="; ".join(problems))
        return base
    if len(budgets) > 1 and any(budget != budgets[0] for budget in budgets[1:]):
        base.update(status="mismatch", reason="multiple forward_search blocks disagree")
        return base
    base.update(enabled=True, status="enabled", budget=budgets[0],
                source=active[0][0])
    return base


def _warnings(plan, cfg, exit_data):
    out = []
    if isinstance(cfg, dict):
        if cfg.get("resume"):
            out.append("config has nonempty resume")
        if cfg.get("init_model"):
            out.append("config has nonempty init_model")
    if isinstance(plan, dict):
        if plan.get("parent") not in (None, ""):
            out.append("plan has an old parent")
        if plan.get("full_speed") and plan.get("adaptive"):
            out.append("plan enables both full_speed and adaptive")
    if isinstance(exit_data, dict) and exit_data.get("state") == "failed":
        out.append(f"exit state is failed: {exit_data.get('reason', '')}")
    return out


def build_report(run_dir):
    root = Path(run_dir)
    plan = _read_json(root / "plan.json") or {}
    cfg = _read_json(root / "config.json") or {}
    session = _read_json(root / "session.json") or {}
    exit_data = _read_json(root / "exit.json") or {}
    status = _read_json(root / "status.json") or {}
    env = _env_config(cfg)

    outcomes = _outcomes(root / "outcomes.csv")
    branch = _branch_feedback(root / "branch_feedback.csv")
    speed = _decision_speed(root / "decision_speed.csv")
    progress = _progress(root / "progress.csv")
    forward = _forward_search(plan, cfg, env)

    public_aids = bool(env.get("public_aids", False))
    draw_lookahead = bool(env.get("draw_lookahead", False))
    descriptors = bool(cfg.get("descriptors", env.get("descriptors", False)))
    information = {
        "enabled": public_aids or draw_lookahead,
        "public_aids": public_aids,
        "draw_lookahead": draw_lookahead,
        "descriptors": descriptors,
        "external_features": "public-only" if (public_aids or descriptors) else "none",
        "scope": "information_aux",
        "usage": {
            "draw_rows": outcomes["counts"]["draw_rows"],
            "lookahead_rows": outcomes["counts"]["lookahead_rows"],
        },
        "note": ("Public immediate score/probability aids; draw_lookahead is not "
                 "forward search."),
    }

    report = {
        "run_dir": str(root),
        "run_name": root.name,
        "exit": {
            "state": exit_data.get("state", "running" if status else "unknown"),
            "reason": exit_data.get("reason", ""),
            "updated": exit_data.get("updated", ""),
        },
        "plan": {
            "full_speed": bool(plan.get("full_speed", False)),
            "adaptive": bool(plan.get("adaptive", False)),
            "descriptors": bool(plan.get("descriptors", False)),
            "parent": plan.get("parent"),
            "deadline": plan.get("deadline"),
        },
        "session": {
            "public_aids": session.get("public_aids"),
            "draw_lookahead": session.get("draw_lookahead"),
            "full_speed": session.get("full_speed"),
            "adaptive": session.get("adaptive"),
        },
        "direct_policy": outcomes,
        "information": information,
        "training_branch_feedback": branch,
        "forward_search": forward,
        "decision_speed": speed,
        "progress": progress,
        "warnings": _warnings(plan, cfg, exit_data),
    }
    report["mode_flags"] = {
        "direct_policy": True,
        "information": information["enabled"],
        "training_branch_feedback": bool(branch["rows"]),
        "forward_search": forward["enabled"],
    }
    return report


def render_text(report):
    lines = [f"运行: {report['run_name']}  状态: {report['exit']['state']}"
             + (f" ({report['exit']['reason']})" if report["exit"]["reason"] else "")]
    direct = report["direct_policy"]
    if direct["games"]:
        lines.append(
            f"直接策略（训练回合，非留出评估）: {direct['games']} 局, "
            f"通关 {direct['wins']} ({direct['win_rate']:.2%}), "
            f"截断 {direct['truncated']} ({direct['truncated_rate']:.2%})"
        )
    else:
        lines.append("直接策略（训练回合）: 尚无 outcomes.csv 数据")
    info = report["information"]
    lines.append(
        f"信息模式: {'开' if info['enabled'] else '关'} "
        f"(public_aids={info['public_aids']}, draw_lookahead={info['draw_lookahead']}, "
        f"descriptors={info['descriptors']}); "
        f"draw_rows={info['usage']['draw_rows']}, lookahead_rows={info['usage']['lookahead_rows']}"
    )
    branch = report["training_branch_feedback"]
    bt = branch["totals"]
    lines.append(
        f"训练分支反馈（仅训练）: 尝试 {bt['attempted']}, 可用 {bt['usable']}, "
        f"预算跳过 {bt['skipped_budget']}, 耗时 {branch['seconds']['branch_s']:.2f}s"
    )
    fs = report["forward_search"]
    if fs["enabled"]:
        b = fs["budget"]
        lines.append(
            f"真实向前搜索（显式）: candidates={b['candidates']}, worlds={b['worlds']}, "
            f"depth={b['depth']}, time_limit_s={b['time_limit_s']}, "
            f"truncation={b['truncation_policy']}"
        )
    else:
        lines.append(f"真实向前搜索（显式）: 未启用 [{fs['status']}]"
                     + (f" - {fs.get('reason')}" if fs.get("reason") else ""))
    prog = report["progress"]
    if prog["last"]:
        lines.append(
            f"进度: {prog['updates']} 次更新, step={prog['last']['global_step']}, "
            f"episodes={prog['last']['episodes']}, sps={prog['last']['sps']:.2f}"
        )
    for warning in report["warnings"]:
        lines.append(f"警告: {warning}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--json", action="store_true", help="emit structured JSON")
    args = ap.parse_args(argv)
    report = build_report(args.run_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
