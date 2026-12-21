"""Dry-run manifests and validation for the two next-generation inference modes.

This module never launches training.  It emits an information-mode manifest or an
independent forward-search manifest and validates their safety boundaries.  The
current ``train.py`` only implements the information-mode switches; forward-search
fields are a contract for the next trainer and are explicitly marked non-runnable.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import sys

SCHEMA = "nextgen-mode-manifest-v1"
MODES = ("information", "forward-search")
PACINGS = ("quiet", "adaptive", "full-speed")
TRUNCATIONS = ("error", "keep-live-action")
MIN_DEADLINE_SECONDS = 60
MAX_DEADLINE_SECONDS = 8 * 3600

_BLOCKED_FLAGS = {
    "--resume", "--init-model", "--parent", "--restore", "--checkpoint",
    "--allow-fallback", "--fallback",
}
_FORWARD_KEYS = (
    "candidates", "worlds", "depth", "time_limit_s", "truncation_policy",
)


def validate_name(name):
    """Require a fresh bg-local-* slug with a nonempty safe suffix."""
    prefix = "bg-local-"
    if not isinstance(name, str) or not name.startswith(prefix):
        raise ValueError("use a new bg-local-... name without path separators")
    suffix = name[len(prefix):]
    if (not suffix or suffix.startswith("-") or suffix.endswith("-")
            or not suffix.replace("-", "").isalnum()):
        raise ValueError("use a new bg-local-... name without path separators")


def parse_until(value, *, now=None):
    """Require a timezone-aware deadline with 1 minute to 8 hours remaining."""
    try:
        until = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid --until: {exc}") from exc
    if not isinstance(until, dt.datetime) or until.tzinfo is None or until.utcoffset() is None:
        raise ValueError("--until must be timezone-aware ISO 8601")
    if now is None:
        now = dt.datetime.now().astimezone()
    if not isinstance(now, dt.datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("validation now must be timezone-aware")
    remaining = int((until - now).total_seconds())
    if not MIN_DEADLINE_SECONDS <= remaining <= MAX_DEADLINE_SECONDS:
        raise ValueError("need between one minute and eight hours remaining")
    return until, remaining


def _flag_token(token):
    return str(token).split("=", 1)[0].strip().lower()


def validate_argv(argv, *, now=None):
    """Validate a trainer argv preview without importing or running train.py."""
    problems = []
    if not isinstance(argv, (list, tuple)):
        return ["argv must be a list"]
    argv = [str(x) for x in argv]
    lowered = [_flag_token(x) for x in argv]
    for token in lowered:
        if token in _BLOCKED_FLAGS or "fallback" in token:
            problems.append(f"forbidden flag in preview: {token}")
    if "--full-speed" in lowered and "--adaptive" in lowered:
        problems.append("--full-speed and --adaptive are mutually exclusive")
    if "--draw-lookahead" in lowered and "--public-aids" not in lowered:
        problems.append("--draw-lookahead requires --public-aids")
    if "--until" in lowered:
        i = lowered.index("--until")
        raw = argv[i]
        if "=" in raw:
            value = raw.split("=", 1)[1]
        elif i + 1 < len(argv):
            value = argv[i + 1]
        else:
            value = ""
        if not value:
            problems.append("--until has no value")
        else:
            try:
                parse_until(value, now=now)
            except ValueError as exc:
                problems.append(f"invalid preview deadline: {exc}")
    return problems


def _base_argv(name, until, *, descriptors, pacing):
    argv = ["python", "-B", "-s", "-X", "utf8", "-u", "train.py",
            name, "--until", until]
    if descriptors:
        argv.append("--descriptors")
    if pacing == "adaptive":
        argv.append("--adaptive")
    elif pacing == "full-speed":
        argv.append("--full-speed")
    return argv


def _check_search_budget(search):
    if not isinstance(search, dict):
        raise ValueError("forward search requires an explicit budget object")
    missing = [key for key in _FORWARD_KEYS if key not in search]
    if missing:
        raise ValueError("forward search is missing: " + ", ".join(missing))
    for key in ("candidates", "worlds", "depth"):
        value = search[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    limit = search["time_limit_s"]
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("time_limit_s must be a positive finite number")
    if search["truncation_policy"] not in TRUNCATIONS:
        raise ValueError("truncation_policy must be one of: " + ", ".join(TRUNCATIONS))


def build_manifest(mode, name, until, *, descriptors=False, pacing="quiet",
                   draw_lookahead=False, search=None, now=None):
    """Build a dry-run manifest.  Nothing is executed and no run directory is made."""
    if mode not in MODES:
        raise ValueError("mode must be one of: " + ", ".join(MODES))
    if pacing not in PACINGS:
        raise ValueError("pacing must be one of: " + ", ".join(PACINGS))
    validate_name(name)
    until_dt, seconds = parse_until(until, now=now)
    until_text = until_dt.isoformat(timespec="seconds")
    info_enabled = mode == "information"
    search_enabled = mode == "forward-search"
    if search_enabled:
        if draw_lookahead:
            raise ValueError("forward-search manifest is independent; draw_lookahead belongs to information mode")
        if search is None:
            raise ValueError("forward search requires candidates, worlds, depth, time_limit_s, truncation_policy")
        _check_search_budget(search)
        search_block = {"enabled": True, "kind": "resample-and-value",
                        **{key: search[key] for key in _FORWARD_KEYS}}
        public_aids = False
        lookahead = False
    else:
        if search is not None:
            raise ValueError("information manifest must not carry a forward-search budget")
        search_block = {"enabled": False, "kind": "resample-and-value",
                        **{key: None for key in _FORWARD_KEYS}}
        public_aids = True
        lookahead = bool(draw_lookahead)

    base = _base_argv(name, until_text, descriptors=bool(descriptors), pacing=pacing)
    if info_enabled:
        argv = base + ["--public-aids"]
        if lookahead:
            argv.append("--draw-lookahead")
        preview = {
            "currently_runnable": True,
            "dry_run_only": True,
            "argv": argv,
        }
    else:
        required = []
        for flag, key in (("--forward-candidates", "candidates"),
                          ("--forward-worlds", "worlds"),
                          ("--forward-depth", "depth"),
                          ("--forward-time-limit-s", "time_limit_s"),
                          ("--forward-truncation", "truncation_policy")):
            required.extend([flag, str(search[key])])
        preview = {
            "currently_runnable": False,
            "dry_run_only": True,
            "base_argv": base,
            "required_forward_flags": required,
            "note": ("This revision of train.py has no forward-search ABI; "
                     "--draw-lookahead is not a forward-search substitute."),
        }

    manifest = {
        "schema": SCHEMA,
        "mode": mode,
        "dry_run": True,
        "name": name,
        "until": until_text,
        "remaining_seconds_at_generation": seconds,
        "policy_start": {
            "kind": "cold-start",
            "parent": None,
            "sha256": None,
            "resume": None,
            "init_model": None,
        },
        "pacing": {
            "selected": pacing,
            "full_speed": pacing == "full-speed",
            "adaptive": pacing == "adaptive",
        },
        "information": {
            "public_aids": public_aids,
            "draw_lookahead": lookahead,
            "descriptors": bool(descriptors),
            "features": "public-only" if public_aids else "none",
            "reported_separately": True,
        },
        "forward_search": search_block,
        "training_feedback": {
            "training_only": True,
            "evaluation_forward_search": False,
        },
        "failure_policy": {
            "allow_fallback": False,
            "silent_retry": False,
            "invalid_action": "error",
        },
        "command_preview": preview,
    }
    problems = validate_manifest(manifest, now=now)
    if problems:
        raise ValueError("generated manifest failed validation: " + "; ".join(problems))
    return manifest


def validate_manifest(data, *, now=None):
    """Return every schema and safety problem found in a manifest."""
    if not isinstance(data, dict):
        return ["manifest must be a JSON object"]
    p = []
    if data.get("schema") != SCHEMA:
        p.append(f"schema must be {SCHEMA}")
    if data.get("dry_run") is not True:
        p.append("dry_run must be true")
    mode = data.get("mode")
    if mode not in MODES:
        p.append("mode must be information or forward-search")
    try:
        validate_name(data.get("name", ""))
    except ValueError as exc:
        p.append(str(exc))
    try:
        parse_until(data.get("until", ""), now=now)
    except ValueError as exc:
        p.append(str(exc))

    ps = data.get("policy_start")
    if not isinstance(ps, dict):
        p.append("policy_start is missing")
    else:
        if ps.get("kind") != "cold-start":
            p.append("policy_start.kind must be cold-start")
        if ps.get("parent") is not None or ps.get("sha256") is not None:
            p.append("old parent or checkpoint digest is forbidden")
        if ps.get("resume") not in (None, False, ""):
            p.append("resume is forbidden for a new experiment")
        if ps.get("init_model") not in (None, False, ""):
            p.append("init_model is forbidden for a new experiment")

    fp = data.get("failure_policy")
    if not isinstance(fp, dict):
        p.append("failure_policy is missing")
    else:
        if fp.get("allow_fallback") is not False:
            p.append("silent fallback is forbidden")
        if fp.get("silent_retry") is not False:
            p.append("silent retry is forbidden")
        if fp.get("invalid_action") != "error":
            p.append("invalid actions must error instead of choosing another action")

    pace = data.get("pacing")
    if not isinstance(pace, dict):
        p.append("pacing is missing")
    else:
        selected = pace.get("selected")
        if selected not in PACINGS:
            p.append("pacing.selected is invalid")
        if not isinstance(pace.get("full_speed"), bool) or not isinstance(pace.get("adaptive"), bool):
            p.append("pacing flags must be booleans")
        elif pace["full_speed"] and pace["adaptive"]:
            p.append("pacing.full_speed and pacing.adaptive are mutually exclusive")
        if selected == "full-speed" and not pace.get("full_speed"):
            p.append("full-speed pacing must set full_speed")
        if selected == "adaptive" and not pace.get("adaptive"):
            p.append("adaptive pacing must set adaptive")
        if selected == "quiet" and (pace.get("full_speed") or pace.get("adaptive")):
            p.append("quiet pacing cannot also be adaptive or full-speed")

    info = data.get("information")
    if not isinstance(info, dict):
        p.append("information block is missing")
        info = {}
    for key in ("public_aids", "draw_lookahead", "descriptors"):
        if not isinstance(info.get(key), bool):
            p.append(f"information.{key} must be boolean")
    if info.get("draw_lookahead") and not info.get("public_aids"):
        p.append("draw_lookahead requires public_aids")
    if mode == "information" and info.get("public_aids") is not True:
        p.append("information mode requires public_aids")
    if mode == "forward-search" and (info.get("public_aids") is not False or info.get("draw_lookahead") is not False):
        p.append("forward-search manifest is independent and cannot enable information aids")

    fs = data.get("forward_search")
    if not isinstance(fs, dict):
        p.append("forward_search block is missing")
        fs = {}
    if mode == "information":
        if fs.get("enabled") is not False:
            p.append("information mode cannot enable forward_search")
        if any(fs.get(key) is not None for key in _FORWARD_KEYS):
            p.append("information mode cannot carry a forward-search budget")
    elif mode == "forward-search":
        if fs.get("enabled") is not True:
            p.append("forward-search mode must enable forward_search")
        for key in ("candidates", "worlds", "depth"):
            value = fs.get(key)
            if type(value) is not int or value <= 0:
                p.append(f"forward_search.{key} must be a positive integer")
        limit = fs.get("time_limit_s")
        if (isinstance(limit, bool) or not isinstance(limit, (int, float))
                or not math.isfinite(limit) or limit <= 0):
            p.append("forward_search.time_limit_s must be a positive finite number")
        if fs.get("truncation_policy") not in TRUNCATIONS:
            p.append("forward_search.truncation_policy is invalid")

    cp = data.get("command_preview")
    if not isinstance(cp, dict):
        p.append("command_preview is missing")
    elif mode == "information":
        if cp.get("argv") is not None:
            p.extend("information command: " + x for x in validate_argv(cp["argv"], now=now))
            argv = [str(x) for x in cp["argv"]]
            if "--public-aids" not in argv:
                p.append("information command must include --public-aids")
            if ("--draw-lookahead" in argv) != bool(info.get("draw_lookahead")):
                p.append("information command draw-lookahead disagrees with manifest")
        else:
            p.append("information command preview has no argv")
    elif mode == "forward-search":
        if cp.get("currently_runnable") is not False:
            p.append("current train.py cannot run forward search; preview must be non-runnable")
        base = cp.get("base_argv")
        if base is None:
            p.append("forward-search command preview has no base_argv")
        else:
            p.extend("forward-search base: " + x for x in validate_argv(base, now=now))
            if any(_flag_token(x) == "--public-aids" for x in base):
                p.append("forward-search base command cannot include public aids")
        flags = cp.get("required_forward_flags")
        if not isinstance(flags, list) or not flags:
            p.append("forward-search command preview lacks required_forward_flags")
    return p


def require_manifest(data, *, now=None):
    problems = validate_manifest(data, now=now)
    if problems:
        raise ValueError("; ".join(problems))
    return data


def _parse_now(text):
    if not text:
        return None
    value = dt.datetime.fromisoformat(text)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("--now must be timezone-aware")
    return value


def _cmd_plan(args):
    search = None
    if args.mode == "forward-search":
        search = {
            "candidates": args.candidates,
            "worlds": args.worlds,
            "depth": args.depth,
            "time_limit_s": args.time_limit_s,
            "truncation_policy": args.truncation,
        }
    manifest = build_manifest(
        args.mode, args.name, args.until, descriptors=args.descriptors,
        pacing=args.pacing, draw_lookahead=args.draw_lookahead, search=search,
        now=_parse_now(args.now),
    )
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
    sys.stdout.write(text)
    return 0


def _cmd_check(args):
    path = Path(args.manifest)
    data = json.loads(path.read_text(encoding="utf8"))
    problems = validate_manifest(data, now=_parse_now(args.now))
    if args.argv_json:
        argv = json.loads(Path(args.argv_json).read_text(encoding="utf8"))
        problems.extend(validate_argv(argv, now=_parse_now(args.now)))
    if problems:
        for item in problems:
            print("FAIL:", item)
        return 1
    print(f"PASS: {path} ({data.get('mode')})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="emit a dry-run manifest and command preview")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--name", required=True, help="new bg-local-... run name")
    p.add_argument("--until", required=True, help="timezone-aware ISO 8601 deadline")
    p.add_argument("--descriptors", action="store_true")
    p.add_argument("--pacing", choices=PACINGS, default="quiet")
    p.add_argument("--draw-lookahead", action="store_true",
                   help="information mode only; not a forward-search substitute")
    p.add_argument("--candidates", type=int)
    p.add_argument("--worlds", type=int)
    p.add_argument("--depth", type=int)
    p.add_argument("--time-limit-s", type=float)
    p.add_argument("--truncation", choices=TRUNCATIONS, default="error")
    p.add_argument("--out", default="", help="optional manifest output path")
    p.add_argument("--now", default="", help=argparse.SUPPRESS)
    p.set_defaults(func=_cmd_plan)

    c = sub.add_parser("check", help="validate a saved manifest")
    c.add_argument("manifest")
    c.add_argument("--argv-json", default="", help="optional JSON argv list to validate")
    c.add_argument("--now", default="", help=argparse.SUPPRESS)
    c.set_defaults(func=_cmd_check)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
