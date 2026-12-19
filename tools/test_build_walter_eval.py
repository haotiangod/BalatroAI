"""Offline input and staging checks. No Rust build or evaluation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import build_walter_eval as build


class BuildWalterTests(unittest.TestCase):
    def test_pin_checks_paths_and_contents_but_normalizes_crlf(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            pin = build.digest({"a": b"x\ny"})
            (root / "a").write_bytes(b"x\r\ny")
            self.assertEqual(build.checked_inputs(root, ["a"], pin, "rev"), {"a": b"x\ny"})
            (root / "a").write_bytes(b"x\nz")
            (root / "b").write_bytes(b"x\ny")
            for path in ("a", "b"):
                with self.assertRaisesRegex(ValueError, "rev"):
                    build.checked_inputs(root, [path], pin, "rev")

    def test_unmanaged_out_or_modified_files_are_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            files = {build.BIN_SRC: b"source", "Cargo.lock": b"lock"}
            foreign = root / "Cargo.lock"
            foreign.write_bytes(b"user")
            with self.assertRaisesRegex(ValueError, "unmanaged"):
                build.stage(root, files, build.metadata(files))
            self.assertEqual(foreign.read_bytes(), b"user")
            out = root / "managed"
            build.stage(out, files, build.metadata(files))
            files[build.BIN_SRC] = b"new adapter"
            build.stage(out, files, build.metadata(files))
            self.assertEqual((out / build.BIN_SRC).read_bytes(), b"new adapter")
            (out / "Cargo.lock").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "modified"):
                build.stage(out, files, build.metadata(files))
            self.assertEqual((out / "Cargo.lock").read_bytes(), b"modified")

    def test_original_workspace_is_never_a_target(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build.main(["--prepare-only", "--out", str(build.JACK / "audit")])

    @unittest.skipUnless(build.JACK.is_dir() and build.WALTER.is_dir(), "local archives unavailable")
    def test_local_inputs_prepare_a_standalone_adapter_without_cargo(self):
        with tempfile.TemporaryDirectory() as name, patch.object(build.subprocess, "run") as cargo:
            out = Path(name).resolve() / "new"
            with contextlib.redirect_stdout(io.StringIO()):
                build.main(["--check", "--out", str(out)])
                self.assertFalse(out.exists())
                build.main(["--prepare-only", "--out", str(out)])
            cargo.assert_not_called()
            self.assertFalse((out / "target").exists())
            self.assertEqual((out / build.BIN_SRC).read_bytes(), build.ADAPTER.read_bytes())
            self.assertEqual(json.loads((out / "build.json").read_bytes())["status"], "prepared")
            lock = (out / "Cargo.lock").read_bytes()
            self.assertEqual(lock.count(build.LOCK_ENTRY), 1)
            self.assertNotIn(b'env-old', lock)
            self.assertNotIn(b'env-now', lock)
            self.assertEqual(build.sha256(lock.replace(build.LOCK_ENTRY, b"")).hexdigest(),
                             "d474de3f5abd88e664f4ff05d982017ab92a7ac70fb1fe02a3e999dcca1f75a1")
            red = (out / build.ENV / "red_deck.rs").read_bytes()
            self.assertEqual(red.replace(b"pub fn global_to_local_entity(", b"fn global_to_local_entity("),
                             (build.WALTER / "RedDeckAI/red_deck.rs").read_bytes().replace(b"\r\n", b"\n"))


if __name__ == "__main__":
    unittest.main()
