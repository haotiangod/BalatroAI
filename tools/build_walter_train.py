"""Build the independent public-train-v1 JSON-lines worker using the v3 pinned inputs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

if __package__:
    from . import build_walter_eval as pinned
else:
    import build_walter_eval as pinned


BUILD = pinned.ROOT.parent / "work" / "walter-train-build"
STREAM = Path(__file__).with_name("walter_stream.rs")
DRAW = Path(__file__).with_name("walter_draw.rs")
EXE = pinned.EXE
PROTOCOL = "public-train-v1"


def sources(jack=pinned.JACK, walter=pinned.WALTER):
    files = pinned.sources(jack, walter)
    source = files[pinned.BIN_SRC].decode("utf-8").replace("\r\n","\n")
    if source.count("\nfn main() {") != 1 or source.count("\n#[cfg(test)]\nmod tests {") != 1:
        raise ValueError("unexpected v3 entry point")
    # Keep all v3 Lane behavior and its tests. Supply a separate worker entry point.
    shared, tail = source.split("\nfn main() {", 1)
    tests = tail[tail.index("\n#[cfg(test)]\nmod tests {"):]
    files[pinned.BIN_SRC] = (
        shared + "\nmod draw {\n    use super::*;\n" + DRAW.read_text(encoding="utf8")
        + "\n}\n" + STREAM.read_text(encoding="utf8") + tests
    ).encode("utf8")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--test", action="store_true", help="also run the worker's Rust tests")
    args = parser.parse_args(argv)
    out = BUILD.resolve()
    if out != BUILD or out == pinned.BUILD.resolve():
        parser.error("expected an isolated training build directory")
    files = sources()
    plan = dict(pinned.metadata(files), status="checked", output=str(out), protocol=PROTOCOL,
                base_adapter_sha=sha256(pinned.ADAPTER.read_bytes()).hexdigest(),
                stream_sha=sha256(STREAM.read_bytes()).hexdigest(),
                draw_sha=sha256(DRAW.read_bytes()).hexdigest())
    if not args.check:
        plan["status"] = "prepared"
        pinned.stage(out, files, plan)
        if not args.prepare_only:
            flags = ["--release", "--offline", "--locked", "-j", "2", "-p", "audit",
                     "--bin", "walter_eval", "--target-dir", str(out/"target")]
            env = dict(os.environ, CARGO_NET_OFFLINE="true")
            cmd = ["cargo", "build", *flags]
            subprocess.run(cmd, cwd=out, env=env, check=True)
            if args.test:
                subprocess.run(["cargo","test",*flags,"--","--test-threads=1"],
                               cwd=out,env=env,check=True)
            plan.update(status="built", command=cmd, exe_sha=sha256((out/EXE).read_bytes()).hexdigest(),
                        rustc=subprocess.check_output(["rustc","-Vv"],cwd=out,text=True).strip(),
                        cargo=subprocess.check_output(["cargo","-V"],cwd=out,text=True).strip())
            (out/"build.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf8")
    print(json.dumps(plan,indent=2))


if __name__ == "__main__":
    main()
