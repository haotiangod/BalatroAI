"""Check that the paired skip experiment changes a single legal decision."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from probe_skip import PLAY, SKIP, TAGS, PairedChoice, evalkit, opening_seeds, packed
from skip_report import local_review, pairs_by_tag, summarize, write_report


class SkipTests(unittest.TestCase):
    def setUp(self):
        self.choice = PairedChoice(1, 0)
        seeds = ["DEV05001", "DEV05001"]
        self.choice.reset_chunk(2, seeds)
        cfg = dict(stake=8, deck="blue", unlock_mode="full", obs_version=5,
                   preview=True, auto_order=True)
        self.vec = evalkit.be.BalatroVecEnv(2, cfg, threads=1)
        self.host, self.arrays = packed.alloc_buffers(2)
        self.vec.bind_buffers(self.arrays)
        self.vec.reset_arrays(seeds)
        self.active = np.ones(2, dtype=bool)
        obs = packed.obs_dict(self.arrays["obs_f"], self.arrays["obs_i"])
        self.g = obs["global"]
        self.x = obs["g_x"]

    def decide(self):
        ip = np.zeros((2, evalkit.IP_TYPE + 1), dtype=int)
        ip[:, evalkit.IP_TYPE] = PLAY
        return self.choice.after(self.arrays, ip, self.active, None)[:, evalkit.IP_TYPE].tolist()

    def test_blue_gold_opening_and_one_override(self):
        self.assertEqual(set(TAGS), set(evalkit.be.env_spec()["MODELED_SKIP_TAGS"]))
        self.assertEqual(len(TAGS), 24)
        self.assertEqual(self.g[0, 26], 5)
        self.assertAlmostEqual(2 ** float(self.g[0, 21]) - 1, 4, places=5)
        self.assertEqual(self.g[0, 23:26].tolist(), [1, 1, 0])
        self.assertEqual(self.x[0, 11], 1)
        self.assertAlmostEqual(self.x[0, 19] * 5, 1)
        self.assertAlmostEqual(2 ** (float(self.x[0, 18]) * 8) - 1, 4, places=5)
        self.assertEqual(self.decide(), [PLAY, SKIP])
        self.assertEqual(self.choice.row_extra(0)["tag"], "tag_investment")
        self.assertEqual(self.decide(), [PLAY, PLAY])
        self.assertEqual(self.choice.skips.tolist(), [0, 1])

    def test_mismatch_is_rejected(self):
        self.g[1, 21] = 0
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.decide()

    def test_visible_filter(self):
        self.assertEqual(opening_seeds(5000, 1, "tag_investment"), ["DEV05001"])

    def test_exclude_both_arms_bound_missing_and_no_network_by_default(self):
        def row(seed, arm, boss, truncated=0):
            return dict(seed=seed, arm=arm, highest_boss=boss, won=0, original=PLAY,
                        truncated=truncated, tag="tag_holo")
        rows = [row("a", "play", 1), row("a", "skip", 2),
                row("b", "play", 3), row("b", "skip", 1, 1)]
        with TemporaryDirectory() as tmp, patch("skip_report.http.client.HTTPConnection") as network:
            path = write_report(Path(tmp), rows, ["a", "b"], 1, "small")
            network.assert_not_called()
            report = path.read_text(encoding="utf-8")
            self.assertIn("截断 1 对，有效 1 对", report)
            self.assertIn("[-0.500, +3.000]", report)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                write_report(Path(tmp), rows[:-1], ["a", "b"], 1, "small")

    def test_local_model_cannot_supply_new_claims(self):
        with patch("skip_report.http.client.HTTPConnection") as connection:
            reply = connection.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = ('{"model":"qwen3.5-4b-local:latest","done_reason":"stop",'
                                       '"response":"\\"unverified\\""}')
            with self.assertRaisesRegex(ValueError, "Unexpected review"):
                local_review("facts", {"A": "approved"})
            connection.assert_called_once_with("127.0.0.1", 11434, timeout=100)

    def test_boss_clear_requires_achievement_and_active_lane(self):
        self.g[:, 0] = 0
        self.g[:, 12] = 1
        self.decide()
        self.arrays["blind_cleared"][:] = [1, 0]
        self.choice.post(self.arrays, self.active)
        self.assertEqual(self.choice.boss.tolist(), [1, 0])
        self.g[:, 17] = 2 / 8
        self.active[0] = False
        self.decide()
        self.arrays["blind_cleared"][:] = 1
        self.choice.post(self.arrays, self.active)
        self.assertEqual(self.choice.boss.tolist(), [1, 2])

    def test_match_by_seed_ignore_unreached_and_reject_truncation(self):
        def row(seed, arm, boss):
            return dict(seed=seed, arm=arm, highest_boss=boss, won=0, original=PLAY,
                        truncated=0, tag="tag_investment" if seed != "c" else "")
        rows = [row("a", "skip", 2), row("b", "play", 1), row("a", "play", 1),
                row("b", "skip", 1), row("c", "play", 0), row("c", "skip", 0)]
        groups = pairs_by_tag(rows, ["a", "b", "c"])
        summary = summarize(groups["all"], 2)
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["skip_better"], 1)
        self.assertEqual(summary["skip"]["boss2"], 1)
        self.assertEqual(summary["mean_diff"], .5)
        rows[0]["truncated"] = 1
        with self.assertRaisesRegex(ValueError, "Truncation"):
            pairs_by_tag(rows, ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
