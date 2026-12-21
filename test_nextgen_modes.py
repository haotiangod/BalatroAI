import csv
import datetime as dt
import json

import pytest

import mode_report
import nextgen_modes as nm

NOW = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))
UNTIL = "2026-12-20T13:00:00+08:00"


def info_manifest(**kwargs):
    return nm.build_manifest("information", "bg-local-info", UNTIL,
                             descriptors=True, now=NOW, **kwargs)


def search_budget(**overrides):
    value = dict(candidates=8, worlds=16, depth=2, time_limit_s=0.25,
                 truncation_policy="error")
    value.update(overrides)
    return value


def test_information_manifest_is_isolated_and_dry_run():
    manifest = info_manifest()
    assert manifest["schema"] == nm.SCHEMA
    assert manifest["mode"] == "information" and manifest["dry_run"] is True
    assert manifest["information"]["public_aids"] is True
    assert manifest["information"]["draw_lookahead"] is False
    assert manifest["information"]["features"] == "public-only"
    assert manifest["forward_search"]["enabled"] is False
    assert all(manifest["forward_search"][key] is None
               for key in ("candidates", "worlds", "depth", "time_limit_s",
                           "truncation_policy"))
    assert manifest["policy_start"]["parent"] is None
    assert manifest["failure_policy"]["allow_fallback"] is False
    preview = manifest["command_preview"]
    assert preview["currently_runnable"] is True and preview["dry_run_only"] is True
    assert "--public-aids" in preview["argv"]
    assert "--draw-lookahead" not in preview["argv"]
    assert "--resume" not in preview["argv"] and "--init-model" not in preview["argv"]
    assert nm.validate_manifest(manifest, now=NOW) == []


def test_information_lookahead_stays_in_information_mode():
    manifest = info_manifest(draw_lookahead=True)
    assert manifest["information"]["draw_lookahead"] is True
    assert manifest["forward_search"]["enabled"] is False
    assert "--draw-lookahead" in manifest["command_preview"]["argv"]
    assert nm.validate_manifest(manifest, now=NOW) == []


def test_forward_search_requires_complete_budget_and_is_not_lookahead():
    with pytest.raises(ValueError, match="requires"):
        nm.build_manifest("forward-search", "bg-local-search", UNTIL, now=NOW)
    with pytest.raises(ValueError, match="missing"):
        nm.build_manifest("forward-search", "bg-local-search", UNTIL,
                          search={"candidates": 8}, now=NOW)
    with pytest.raises(ValueError, match="independent"):
        nm.build_manifest("forward-search", "bg-local-search", UNTIL,
                          draw_lookahead=True, search=search_budget(), now=NOW)
    with pytest.raises(ValueError, match="must not carry"):
        nm.build_manifest("information", "bg-local-info", UNTIL,
                          search=search_budget(), now=NOW)

    manifest = nm.build_manifest("forward-search", "bg-local-search", UNTIL,
                                 pacing="adaptive", search=search_budget(), now=NOW)
    assert manifest["information"]["public_aids"] is False
    assert manifest["information"]["draw_lookahead"] is False
    fs = manifest["forward_search"]
    assert fs["enabled"] is True and fs["candidates"] == 8 and fs["worlds"] == 16
    assert fs["depth"] == 2 and fs["time_limit_s"] == 0.25
    assert fs["truncation_policy"] == "error"
    preview = manifest["command_preview"]
    assert preview["currently_runnable"] is False
    assert "--draw-lookahead" not in preview["base_argv"]
    assert "--public-aids" not in preview["base_argv"]
    assert "--forward-candidates" in preview["required_forward_flags"]
    assert "--forward-truncation" in preview["required_forward_flags"]
    assert nm.validate_manifest(manifest, now=NOW) == []


@pytest.mark.parametrize("bad", ["other", "bg-local-", "bg-local--x", "bg-local-x-", "../bg-local-x"])
def test_bad_names_rejected(bad):
    with pytest.raises(ValueError):
        nm.validate_name(bad)


def test_deadline_and_pacing_validation():
    naive = "2026-12-20T13:00:00"
    with pytest.raises(ValueError, match="timezone"):
        nm.build_manifest("information", "bg-local-x", naive, now=NOW)
    with pytest.raises(ValueError, match="between one minute"):
        nm.build_manifest("information", "bg-local-x", "2026-12-20T12:00:30+08:00", now=NOW)
    with pytest.raises(ValueError, match="between one minute"):
        nm.build_manifest("information", "bg-local-x", "2026-12-20T20:01:00+08:00", now=NOW)
    manifest = info_manifest(pacing="full-speed")
    assert manifest["pacing"] == {"selected": "full-speed", "full_speed": True,
                                  "adaptive": False}
    broken = json.loads(json.dumps(manifest))
    broken["pacing"]["adaptive"] = True
    assert any("mutually exclusive" in x for x in nm.validate_manifest(broken, now=NOW))


def test_validate_argv_rejects_dangerous_or_conflicting_flags():
    argv = ["python", "train.py", "bg-local-x", "--until", UNTIL,
            "--public-aids", "--full-speed"]
    assert nm.validate_argv(argv, now=NOW) == []
    assert any("mutually exclusive" in x for x in nm.validate_argv(
        argv + ["--adaptive"], now=NOW))
    assert any("requires" in x for x in nm.validate_argv(
        ["python", "train.py", "--draw-lookahead", "--until", UNTIL], now=NOW))
    for flag in ("--resume", "--init-model", "--parent", "--allow-fallback",
                 "--force-fallback"):
        assert any("forbidden" in x for x in nm.validate_argv(
            argv + [flag], now=NOW))


def test_manifest_validation_rejects_old_parent_fallback_and_mode_mixing():
    manifest = info_manifest()
    cases = []
    for mutate, needle in (
        (lambda x: x["policy_start"].__setitem__("parent", "old.pt"), "old parent"),
        (lambda x: x["policy_start"].__setitem__("resume", "ck.pt"), "resume"),
        (lambda x: x["policy_start"].__setitem__("init_model", "w.pt"), "init_model"),
        (lambda x: x["failure_policy"].__setitem__("allow_fallback", True), "fallback"),
        (lambda x: x["forward_search"].__setitem__("enabled", True), "cannot enable"),
        (lambda x: x["information"].__setitem__("public_aids", False), "requires public_aids"),
        (lambda x: x["command_preview"]["argv"].append("--resume"), "forbidden"),
    ):
        broken = json.loads(json.dumps(manifest))
        mutate(broken)
        cases.append((broken, needle))
    for broken, needle in cases:
        problems = nm.validate_manifest(broken, now=NOW)
        assert any(needle in problem for problem in problems), (needle, problems)


def test_forward_manifest_validation_requires_explicit_budget():
    manifest = nm.build_manifest("forward-search", "bg-local-search", UNTIL,
                                 search=search_budget(), now=NOW)
    broken = json.loads(json.dumps(manifest))
    broken["forward_search"]["depth"] = 0
    assert any("positive integer" in x for x in nm.validate_manifest(broken, now=NOW))
    broken = json.loads(json.dumps(manifest))
    broken["information"]["public_aids"] = True
    assert any("independent" in x for x in nm.validate_manifest(broken, now=NOW))
    broken = json.loads(json.dumps(manifest))
    broken["command_preview"]["currently_runnable"] = True
    assert any("non-runnable" in x for x in nm.validate_manifest(broken, now=NOW))


def test_cli_plan_writes_only_manifest_and_check_passes(tmp_path, capsys):
    out = tmp_path / "info.json"
    rc = nm.main(["plan", "--mode", "information", "--name", "bg-local-info",
                  "--until", UNTIL, "--descriptors", "--out", str(out),
                  "--now", NOW.isoformat()])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads(out.read_text(encoding="utf8"))
    assert printed["schema"] == saved["schema"] == nm.SCHEMA
    assert nm.main(["check", str(out), "--now", NOW.isoformat()]) == 0
    assert "PASS" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["info.json"]


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _synthetic_run(root, *, plan, env, branch_rows=1):
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(plan), encoding="utf8")
    cfg = {"descriptors": True, "resume": "", "init_model": "",
           "env_json": json.dumps(env)}
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    (root / "session.json").write_text(json.dumps({
        "public_aids": env.get("public_aids", False),
        "draw_lookahead": env.get("draw_lookahead", False),
    }), encoding="utf8")
    _write_csv(root / "outcomes.csv", [
        "won", "truncated", "final_ante", "return", "steps", "draw_rows",
        "lookahead_rows", "hand_searches", "joker_searches", "clears",
        "shops", "plays", "discards", "moves",
    ], [
        {"won": 1, "truncated": 0, "final_ante": 8, "return": 1.0, "steps": 20,
         "draw_rows": 7, "lookahead_rows": 0, "hand_searches": 3,
         "joker_searches": 1, "clears": 8, "shops": 2, "plays": 5,
         "discards": 2, "moves": 4},
        {"won": 0, "truncated": 1, "final_ante": 2, "return": -1.0, "steps": 10,
         "draw_rows": 5, "lookahead_rows": 0, "hand_searches": 2,
         "joker_searches": 0, "clears": 1, "shops": 1, "plays": 3,
         "discards": 1, "moves": 2},
    ])
    branch_fields = [
        "global_step", "weight", "attempted", "world_steps", "usable",
        "duplicate", "rejected", "skipped_budget", "overruns", "limit_s",
        "branch_s", "value_rows", "unique_value_rows", "mean_abs_delta",
    ]
    _write_csv(root / "branch_feedback.csv", branch_fields, [
        {"global_step": 2048, "weight": 0.1, "attempted": 10, "world_steps": 80,
         "usable": 8, "duplicate": 1, "rejected": 0, "skipped_budget": 5,
         "overruns": 0, "limit_s": 2.0, "branch_s": 1.5, "value_rows": 64,
         "unique_value_rows": 40, "mean_abs_delta": 0.1}
        for _ in range(branch_rows)
    ])
    _write_csv(root / "decision_speed.csv", [
        "global_step", "rows", "nonmove_rows", "update_s", "play_rest_s",
        "learn_rest_s", "learn_excluding_rest_s", "nonmove_per_s",
        "nonmove_per_active_s",
    ], [
        {"global_step": 2048, "rows": 100, "nonmove_rows": 60, "update_s": 4.0,
         "play_rest_s": 1.0, "learn_rest_s": 1.5, "learn_excluding_rest_s": 0.5,
         "nonmove_per_s": 30.0, "nonmove_per_active_s": 50.0}
    ])
    _write_csv(root / "progress.csv", [
        "update", "global_step", "wall_min", "sps", "episodes", "ram_free_gb",
        "commit_free_gb",
    ], [
        {"update": 1, "global_step": 2048, "wall_min": 1.0, "sps": 500.0,
         "episodes": 100, "ram_free_gb": 3.0, "commit_free_gb": 5.0}
    ])
    (root / "exit.json").write_text(json.dumps({
        "state": "failed", "reason": "SafetyStop: low ram_gib: 1.13",
        "updated": "2026-12-20T12:30:00+08:00",
    }), encoding="utf8")


def test_report_keeps_information_branch_and_search_separate(tmp_path):
    root = tmp_path / "run"
    _synthetic_run(root,
                   plan={"full_speed": True, "adaptive": False, "parent": None,
                         "descriptors": True},
                   env={"public_aids": True, "draw_lookahead": False})
    report = mode_report.build_report(root)
    assert report["direct_policy"]["games"] == 2
    assert report["direct_policy"]["wins"] == 1
    assert report["direct_policy"]["truncated"] == 1
    assert report["direct_policy"]["win_rate"] == 0.5
    assert report["direct_policy"]["scope"] == "training_rollouts_only"
    assert report["information"]["enabled"] is True
    assert report["information"]["public_aids"] is True
    assert report["information"]["draw_lookahead"] is False
    assert report["information"]["usage"] == {"draw_rows": 12, "lookahead_rows": 0}
    branch = report["training_branch_feedback"]
    assert branch["scope"] == "training_feedback_only"
    assert branch["evaluation_forward_search"] is False
    assert branch["totals"]["attempted"] == 10
    assert branch["totals"]["usable"] == 8
    assert report["forward_search"]["enabled"] is False
    assert report["forward_search"]["status"] == "disabled"
    assert report["mode_flags"] == {
        "direct_policy": True, "information": True,
        "training_branch_feedback": True, "forward_search": False,
    }
    assert report["decision_speed"]["totals"]["update_s"] == 4.0
    assert report["progress"]["last"]["global_step"] == 2048
    assert any("failed" in x for x in report["warnings"])
    text = mode_report.render_text(report)
    assert "直接策略" in text and "信息模式" in text
    assert "训练分支反馈" in text and "真实向前搜索" in text


def test_report_requires_complete_explicit_forward_search_block(tmp_path):
    root = tmp_path / "search"
    plan = {
        "full_speed": False, "adaptive": True, "parent": None,
        "forward_search": {
            "enabled": True, "candidates": 8, "worlds": 16, "depth": 2,
            "time_limit_s": 0.25, "truncation_policy": "error",
        },
    }
    _synthetic_run(root, plan=plan,
                   env={"public_aids": False, "draw_lookahead": False})
    report = mode_report.build_report(root)
    assert report["forward_search"]["enabled"] is True
    assert report["forward_search"]["status"] == "enabled"
    assert report["forward_search"]["budget"]["candidates"] == 8
    assert report["forward_search"]["budget"]["truncation_policy"] == "error"
    assert report["mode_flags"]["forward_search"] is True
    assert report["mode_flags"]["training_branch_feedback"] is True

    partial = tmp_path / "partial"
    partial_plan = json.loads(json.dumps(plan))
    del partial_plan["forward_search"]["depth"]
    _synthetic_run(partial, plan=partial_plan,
                   env={"public_aids": False, "draw_lookahead": False})
    report = mode_report.build_report(partial)
    assert report["forward_search"]["enabled"] is False
    assert report["forward_search"]["status"] == "incomplete"
    assert "depth" in report["forward_search"]["reason"]
