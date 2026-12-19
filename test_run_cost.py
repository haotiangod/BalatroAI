"""Deterministic offline checks. No game, checkpoint load or GPU required."""
import csv
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from run_cost import panel, work_rows
from run_lanes import LanePlan, padded_width


class CostTests(unittest.TestCase):
    def test_empty_and_overflow(self):
        self.assertEqual(LanePlan.from_active([False]*5).scatter([]), [None]*5)
        for args in [(2,1),(-1,3),(1,2,3)]:
            with self.assertRaises(ValueError):
                padded_width(*args)
        for lengths in ([], [0], [769], [2, -1]):
            with self.assertRaises(ValueError):
                work_rows(lengths)

    def test_stable_mapping_and_padding(self):
        plan = LanePlan.from_active([False, True, False, True, True, False], minimum=2)
        self.assertEqual(plan.indices, (1,3,4,4))
        self.assertEqual(plan.scatter([11,33,44,999]), [None,11,None,33,44,None])
        with self.assertRaises(ValueError):
            plan.scatter([11,33,44])

    def test_fixed_width_and_last_partial_chunk(self):
        self.assertEqual(work_rows([2,2,1,1,4],4,1),
                         dict(valid=10,full=12,padded=10,ticks=6,tails=[2,4]))
        self.assertEqual(work_rows([768]+[1]*511)["padded"], 512+767*32)

    def test_event_counts_match_every_tick(self):
        rng = random.Random(19)
        for n in (1,7,32,33,100,512):
            lengths = [rng.randrange(1,100) for _ in range(n)]
            cost = work_rows(lengths)
            seen = [0]*n
            total = 0
            for tick in range(max(lengths)):
                mask = [tick < v for v in lengths]
                plan = LanePlan.from_active(mask)
                total += plan.width
                result = plan.scatter(list(plan.indices))
                for i,v in enumerate(result):
                    self.assertEqual(v, i if mask[i] else None)
                    seen[i] += int(v is not None)
            self.assertEqual(seen, lengths)
            self.assertEqual(total, cost["padded"])
            self.assertLessEqual(cost["valid"], total)
            self.assertLessEqual(total, cost["full"])

    def test_bad_evidence_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"plain.csv"
            with path.open("w",newline="") as dest:
                csv.writer(dest).writerows([["seed","steps","truncated"],["TST00001",5,0]])
            data = dict(csv=hashlib.sha256(path.read_bytes()).hexdigest(),
                        stats=dict(env_steps=5,wall_s=1))
            (root/"plain.json").write_text(json.dumps(data))
            self.assertEqual(panel(root,"plain",1,1,512)["valid"], 5)
            with self.assertRaisesRegex(ValueError, "order"):
                panel(root,"plain",2,1,512)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                panel(root,"plain",1,1,512)


if __name__ == "__main__":
    unittest.main()
