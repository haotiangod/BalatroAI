import json
import tempfile
import unittest
from pathlib import Path
import family_pilot as fp


class TestFamilyPilot(unittest.TestCase):
    def test_foreground_is_separate_and_keeps_both_siblings_free(self):
        import foreground_pace as fg
        groups = [(0,6),(1,7),(2,8),(3,9),(4,10),(5,11)]
        self.assertEqual(fg.choose_cpus(groups,range(12)), [2,3,4,5,8,9,10,11])
        with self.assertRaises(RuntimeError):
            fg.choose_cpus(groups,range(8))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=fp.prepare(root, foreground=True)
            self.assertIn("foreground_pace.py",manifest)
            src=(root/"code/train_v3.py").read_text(encoding="utf8")
            self.assertIn("from foreground_pace import ForegroundPace as Pace",src)
            self.assertLess(src.index("st_fp[t].copy_(fp)"),src.index("branches.observe("))
            self.assertLess(src.index("ip_host.copy_(ip)"),src.index("branches.observe("))
            self.assertLess(src.index("branches.observe("),src.index("n_fin = vec.step_arrays("))

    def test_experiments_change_only_the_requested_option(self):
        for experiment, difference in (("observe", ["--self-branch-weight","0.0"]),
                                       ("clock", ["--p1-zero-time-moves"])):
            a,b = [fp.command(Path("."), enabled, experiment=experiment, micro=512, updates=8)
                   for enabled in (False,True)]
            self.assertNotIn("--p1-action-family",b)
            self.assertEqual(b,a+difference)
            self.assertEqual(a[a.index("--micro-batch")+1],"512")
        with self.assertRaises(ValueError):
            fp.command(Path("."), True, updates=49)
        a,b = [fp.command(Path("."), enabled, experiment="micro") for enabled in (False,True)]
        self.assertEqual([(x,y) for x,y in zip(a,b,strict=True) if x!=y],[("128","512")])
        a,b = [fp.command(Path("."), enabled, experiment="feedback") for enabled in (False,True)]
        self.assertEqual([(x,y) for x,y in zip(a,b,strict=True) if x!=y],[("0.0","0.1")])
        self.assertTrue(json.loads(a[a.index("--env-json")+1])["observe_last_tarot_planet"])

    def test_comparison_only_toggles_residual(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = fp.prepare(root)
            self.assertIn("train_v3.py", manifest)
            a, b = [fp.command(root, x) for x in (True,False)]
            self.assertEqual(b, [x for x in a if x != "--p1-action-family"])
            self.assertEqual(int(a[a.index("--total-steps")+1]),fp.BASE+fp.ROWS*fp.UPDATES)
            self.assertNotIn("--self-branch-weight",a)
            self.assertFalse(json.loads(a[a.index("--env-json")+1])["auto_order"])
            code = (root/"code/train_v3.py").read_text(encoding="utf8")
            self.assertIn("action_digest.update",code)
            replica = fp.command(root, False, 1)
            self.assertEqual(replica[replica.index("--seed")+1], "1")
            self.assertEqual(replica[replica.index("--env-seed-start")+1], "100000")
            self.assertEqual(fp.BASE, 0)
            for cmd in (a,b,replica):
                self.assertNotIn("--resume",cmd)
                self.assertNotIn("--init-model",cmd)
            self.assertNotIn("clean_parent.pt", code)
            self.assertIn("import hashlib",code)
            with self.assertRaises(ValueError):
                fp.command(root, True, -1)
            self.assertIn("torch.manual_seed(args.seed)",code.split("vec.reset_arrays()")[-1])

    def test_stop_when_hot_or_unknown(self):
        for cpu,gpu in [(None,40),(95,41),(81,60)]:
            with self.assertRaises(RuntimeError):
                fp.check_temperature(cpu,gpu)
        fp.check_temperature(75,40)

    def test_first_batch_drift(self):
        x = dict(actions="hash", predictions="pred", next_seed=7, clears=4)
        fp.require_match(x,x)
        for key in x:
            with self.assertRaises(ValueError):
                fp.require_match(x,dict(x,**{key:"mismatch"}))
