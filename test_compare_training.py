"""Tests for the training and evaluation summaries. Standard library only."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from compare_training import compare, panel, throughput


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def csv(self, name, games):
        file = self.folder / name
        file.write_text("seed,won,truncated,blinds,final_ante\n" + games, encoding="utf-8")
        return file

    def test_pairs_by_key(self):
        a = self.csv("a.csv", "aa,0,0,5,2\nbb,0,0,2,1\n")
        b = self.csv("b.csv", "bb,0,0,3,2\naa,0,0,6,3\n")
        with redirect_stdout(io.StringIO()) as out:
            compare([a, b])
        self.assertIn("paired change vs first=+1.000 +/- 0.000", out.getvalue())

    def test_panel_integrity(self):
        a = self.csv("a.csv", "aa,0,0,5,2\n")
        duplicate = self.csv("dup.csv", "aa,0,0,5,2\naa,0,0,2,1\n")
        with self.assertRaises(ValueError):
            panel(duplicate)
        b = self.csv("b.csv", "bb,0,0,5,2\n")
        with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            compare([a, b])

    def test_truncations_are_reported(self):
        a = self.csv("a.csv", "aa,0,1,5,2\n")
        with redirect_stdout(io.StringIO()) as out:
            compare([a])
        self.assertIn("truncated=1", out.getvalue())
        self.assertNotIn("paired change", out.getvalue())

    def test_only_latest_session_and_cumulative_fallback(self):
        cfg = dict(n_envs=10, rollout_len=6, amp="fp16")
        (self.folder / "config.json").write_text(json.dumps(cfg))
        (self.folder / "progress.csv").write_text(
            "update,global_step,wall_min,sps,t_act,t_env,t_update,fallback,loss_pi,loss_v,entropy,approx_kl\n"
            "1,60,5,0.2,1,1,1,10,0,0,1,0\n"
            "1,120,1,1,1,1,2,3,0,0,1,0\n"
            "2,180,2,1,1,1,2,4,0,0,1,0\n"
            "3,240,3,1,1,1,2,4,0,0,1,0\n")
        result = throughput(self.folder, 1)
        self.assertEqual(result["steps"], 120)
        self.assertEqual(result["fallback"], 1)
        self.assertEqual(result["phase_percent"], [25, 25, 50])
        self.assertEqual(result["wall_sps"], 1)


if __name__ == "__main__":
    unittest.main()
