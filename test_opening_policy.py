"""Offline checks for tag fitting and counterfactual scoring. No GPU or model needed."""

import json
from pathlib import Path
import tempfile
import unittest

from opening_policy import checked_report, fit, load_panel, score, select


def pair(tag, play, skip, original=0):
    return {arm: dict(tag=tag, original=original, arm=arm, highest_boss=boss, won=int(boss == 8))
            for arm, boss in [("play", play), ("skip", skip)]}


class OpeningTests(unittest.TestCase):
    def test_sparse_unknown_and_uncertain_tags_preserve_the_network(self):
        table = fit({"clear": [pair("clear", 1, 2)] * 64,
                     "sparse": [pair("sparse", 1, 3)] * 63,
                     "uncertain": [pair("uncertain", 2, 1), pair("uncertain", 1, 2)] * 100,
                     "bad": [pair("bad", 4, 2)] * 64})
        self.assertEqual(select(table, "clear", 0), 1)
        for tag in ["sparse", "uncertain", "bad", "unseen"]:
            self.assertFalse(select(table, tag, 0))
            self.assertEqual(select(table, tag, 1), 1)
        with self.assertRaises(ValueError):
            select(table, "clear", -1)

    def test_decisions_ignore_test_outcomes_and_preserve_natural_skips(self):
        data = score({"a": {"skip": True}}, [pair("a", 2, 1), pair("b", 2, 8), pair("c", 0, 8, 1)])
        self.assertEqual(data["baseline"]["wins"], 1)
        self.assertEqual(data["policy"]["wins"], 1)
        self.assertEqual(data["policy"]["opening_skips"], 2)
        self.assertEqual(data["worse"], 1)
        self.assertAlmostEqual(data["delta"], -1/3)

    def test_reject_wrong_panel_and_fallback_exclude_truncated_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = dict(panel="TST", first=3000, n=2, ante=1, blind="small", model_sha256="m", stats={})
            path = folder / "summary.json"
            path.write_text(json.dumps(cfg))
            games = folder / "games.csv"
            games.write_text("seed,arm,tag,original,highest_boss,won,truncated\n"
                             "TST03000,play,tag_foil,0,1,0,0\nTST03000,skip,tag_foil,0,2,0,0\n"
                             "TST03001,play,tag_foil,0,2,0,0\nTST03001,skip,tag_foil,0,1,0,1\n")
            with self.assertRaisesRegex(ValueError, "Wrong panel"):
                load_panel(folder, "DEV")
            groups, meta = load_panel(folder, "TST")
            self.assertEqual(meta["excluded"], 1)
            self.assertEqual(len(groups["all"]), 1)
            result = dict(training={"panel": "DEV", "model_sha256": "m"}, evaluation=meta,
                          tags=["tag_foil"], score=score({"tag_foil": {"skip": True}}, groups["all"]))
            (folder / "opening_result.json").write_text(json.dumps(result))
            self.assertIn("有效 1 对", checked_report(folder))
            games.write_text(games.read_text().replace("0,2,0,0", "0,3,0,0"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                checked_report(folder)
            cfg["stats"]["env_fallbacks"] = 1
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "action fallback"):
                load_panel(folder, "TST")


if __name__ == "__main__":
    unittest.main()
