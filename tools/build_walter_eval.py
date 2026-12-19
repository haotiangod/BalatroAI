"""Prepare the pinned Walter adapter in isolation and build with offline Cargo.

Run from BalatroAI with Python 3.10+:
    python -B tools/build_walter_eval.py --check
    python -B tools/build_walter_eval.py --prepare-only
    python -B tools/build_walter_eval.py

The two source trees are read only. A local Cargo registry cache is required
only for the build. No Python extension, weights or evaluation are involved.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / "work" / "walter-audit-1218"
JACK_REV = "8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975"
WALTER_REV = "c2565fe31f2578b60cf87d4b9fc713a433b516ce"
JACK = AUDIT / "jack"
WALTER = AUDIT / "now" / ("balatro-ai-" + WALTER_REV)
BUILD = ROOT.parent / "work" / "walter-eval-build"
ADAPTER = ROOT / "tools" / "walter_eval.rs"
BIN_SRC = "audit/src/bin/walter_eval.rs"
EXE = "target/release/walter_eval" + (".exe" if os.name == "nt" else "")

# LF-normalized build inputs only, checked against the two pinned upstream
# Git trees. The historical staging directory also contains unrelated runs,
# patched crates and target/. None of those enter this digest or the build.
JACK_SHA = "3601cb0575e4be7d2059ceac228f55fcdb76c69273fbf0af99f07d2cf7caf7d5"
WALTER_SHA = "0f201bf14dc4cea139733870279f2433855ce7cf4cfee6df312840f30598c05a"
OLD_TOML = "34c88a05ca7afdca1fa6f8196b67696c38f80fb58980585a263d5824ac22f65f"
OLD_LOCK = "0939d71c6ad7cd53fb0e9498e4ff9c1181c50276d4e9edf7a4510a6c230ef9f0"
REF = "balatro_v4_mod_bundle/reference/"
ENV = "crates/jackdaw-env/src/"

# Expose the patched jackdaw-env crate under the adapter's env_now import.
# The existing workspace dependency versions and registry checksums stay put.
MANIFEST = b'''[package]
name = "audit"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
env-now = { package = "jackdaw-env", path = "../crates/jackdaw-env" }
jackdaw-bot.workspace = true
jackdaw-core.workspace = true
jackdaw-data.workspace = true
serde_json.workspace = true
'''
LOCK_ENTRY = b'''[[package]]
name = "audit"
version = "0.1.0"
dependencies = [
 "jackdaw-bot",
 "jackdaw-core",
 "jackdaw-data",
 "jackdaw-env",
 "serde_json",
]

'''


def digest(files):
    return sha256(b"".join(
        path.encode() + b"\0" + sha256(data).digest()
        for path, data in sorted(files.items())
    )).hexdigest()


def checked_inputs(root, names, expected, rev):
    files = {name: (root / name).read_bytes().replace(b"\r\n", b"\n") for name in names}
    # The first audit inserted three local workspace members. Only recognize
    # its exact two files, restore upstream in memory, then verify the tree.
    if sha256(files.get("Cargo.toml", b"")).hexdigest() == OLD_TOML:
        files["Cargo.toml"] = files["Cargo.toml"].replace(
            b'    "audit", "crates/env-now", "crates/env-old",\n', b"")
    if sha256(files.get("Cargo.lock", b"")).hexdigest() == OLD_LOCK:
        separator = b"[[package]]\n"
        files["Cargo.lock"] = separator.join(
            entry for entry in files["Cargo.lock"].split(separator)
            if not entry.startswith((b'name = "audit"\n', b'name = "env-now"\n', b'name = "env-old"\n'))
        )
    actual = digest(files)
    if actual != expected:
        raise ValueError(f"{root} does not match {rev}: expected {expected}, got {actual}")
    return files


def sources(jack, walter):
    names = ["Cargo.toml", "Cargo.lock", "LICENSE", "xtask/Cargo.toml", "xtask/src/main.rs",
             "crates/jackdaw-py/build.rs", "third_party/balatrobot/v1.5.2/src/lua/utils/openrpc.json"]
    for crate in ("bot", "core", "data", "env", "py"):
        folder = f"crates/jackdaw-{crate}"
        names.append(folder + "/Cargo.toml")
        names.extend(p.relative_to(jack).as_posix() for p in (jack / folder / "src").rglob("*.rs"))
    files = checked_inputs(jack, names, JACK_SHA, JACK_REV)
    imports = checked_inputs(walter, [REF + "analysis.rs", REF + "observation.rs",
                                      "RedDeckAI/red_deck.rs"], WALTER_SHA, WALTER_REV)
    files[ENV + "observation.rs"] = imports[REF + "observation.rs"]
    files[ENV + "observation/analysis.rs"] = imports[REF + "analysis.rs"]
    files[ENV + "red_deck.rs"] = imports["RedDeckAI/red_deck.rs"]
    # Only the helper's visibility changes in red_deck.rs. The application
    # controls preview policy in tools/walter_eval.rs.
    for path, old, new in (
        ("Cargo.toml", b"\nmembers = [\n", b'\nmembers = [\n    "audit",\n'),
        ("Cargo.lock", b'[[package]]\nname = "block-buffer"', LOCK_ENTRY + b'[[package]]\nname = "block-buffer"'),
        (ENV + "lib.rs", b"pub mod observation;", b"pub mod observation;\npub mod red_deck;"),
        (ENV + "gym.rs", b"fn entity_source(", b"pub(crate) fn entity_source("),
        (ENV + "gym.rs", b"fn entity_takes(", b"pub(crate) fn entity_takes("),
        (ENV + "red_deck.rs", b"fn global_to_local_entity(", b"pub fn global_to_local_entity("),
    ):
        if files[path].count(old) != 1:
            raise ValueError(f"unexpected integration point in {path}")
        files[path] = files[path].replace(old, new)
    files["audit/Cargo.toml"] = MANIFEST
    files[BIN_SRC] = ADAPTER.read_bytes()
    return files


def metadata(files):
    return dict(jackdaw_rev=JACK_REV, walter_rev=WALTER_REV,
                jackdaw_sha256=JACK_SHA, walter_sha256=WALTER_SHA,
                adapter_sha=sha256(files[BIN_SRC]).hexdigest(), source_sha=digest(files),
                lock_sha=sha256(files["Cargo.lock"]).hexdigest())


def stage(out, files, plan):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "build.json"
    if any(out.iterdir()):
        if not manifest.is_file():
            raise ValueError(f"unmanaged directory {out}, specify a fresh --out")
        for dest in (manifest, out / BIN_SRC, out / "target", out / EXE):
            # Cargo hard-links the finished binary to its hashed build artifact.
            # Only accept additional names within the managed target tree.
            linked = dest.is_file() and dest.stat().st_nlink > 1
            if linked and dest == out / EXE:
                siblings = (p for p in dest.parent.rglob("walter_eval*")
                            if p.is_file() and p.resolve() == p and p.samefile(dest))
                linked = sum(1 for _ in siblings) != dest.stat().st_nlink
            if dest.resolve() != dest or linked:
                raise ValueError(f"linked output {dest}, specify a fresh --out")
        old = json.loads(manifest.read_bytes())
        # A second invocation may refresh our local adapter. Never overlay
        # edited sources, stale Rust modules or a foreign Cargo configuration.
        actual = {}
        for top in out.iterdir():
            if top.name not in ("target", "build.json"):
                for p in ([top] if top.is_file() else top.rglob("*")):
                    if p.is_file():
                        actual[p.relative_to(out).as_posix()] = p.read_bytes()
        if old.get("source_sha") != digest(actual) or actual.keys() != files.keys() or any(
                actual[k] != v for k, v in files.items() if k != BIN_SRC):
            raise ValueError(f"modified build tree {out}, specify a fresh --out")
        if actual[BIN_SRC] != files[BIN_SRC]:
            (out / BIN_SRC).write_bytes(files[BIN_SRC])
    else:
        for name, data in files.items():
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(data)
    manifest.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jack", type=Path, default=JACK)
    parser.add_argument("--walter", type=Path, default=WALTER)
    parser.add_argument("--out", type=Path, default=BUILD)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check pinned sources without writing files")
    mode.add_argument("--prepare-only", action="store_true", help="stage files without invoking Cargo")
    args = parser.parse_args(argv)
    jack, walter, out = (p.resolve() for p in (args.jack, args.walter, args.out))
    if any(out.is_relative_to(src) or src.is_relative_to(out) for src in (jack, walter, ROOT)):
        parser.error("choose an isolated --out outside both inputs and the repository")
    files = sources(jack, walter)
    plan = dict(metadata(files), status="checked", output=str(out))
    if not args.check:
        plan["status"] = "prepared"
        stage(out, files, plan)
        if not args.prepare_only:
            cmd = ["cargo", "build", "--release", "--offline", "--locked", "-j", "1",
                   "-p", "audit", "--bin", "walter_eval", "--target-dir", str(out / "target")]
            subprocess.run(cmd, cwd=out, env=dict(os.environ, CARGO_NET_OFFLINE="true"), check=True)
            exe = out / EXE
            plan.update(status="built", command=cmd, exe_sha=sha256(exe.read_bytes()).hexdigest(),
                        rustc=subprocess.check_output(["rustc", "-Vv"], cwd=out, text=True).strip(),
                        cargo=subprocess.check_output(["cargo", "-V"], cwd=out, text=True).strip())
            (out / "build.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
