"""Report integrity only. No model imports, simulator steps or writes."""
import unittest

import knowledge_checklist as kc


class SensitivityTests(unittest.TestCase):
    def test_threshold_is_strict_and_missing_is_distinct(self):
        self.assertEqual(kc.mark(None),kc.NO)
        self.assertEqual(kc.mark(-1e-4),"≤")
        self.assertEqual(kc.mark(0.0001001,True),"✓↻")
        self.assertEqual(kc.intervention({},"missing"),("—","—"))
        with self.assertRaises(ValueError):
            kc.mark(float("nan"))

    def test_ambiguous_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            kc.index([dict(key="a"),dict(key="a")])


@unittest.skipUnless(kc.GAME.is_file() and kc.FORK.is_dir(),"requires local catalog and game names")
class ChecklistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = kc.names()
        cls.data = kc.reports()
        cls.tables = {t.title:t.rows for t in kc.sections(cls.labels,cls.data,kc.passed())}

    def test_full_catalog(self):
        groups,_ = kc.inventory()
        self.assertEqual(len(self.tables),26)
        jokers = self.tables["传奇小丑"]+self.tables["其余小丑"]
        self.assertEqual({r[1] for r in jokers},set(groups["JOKERS"]))
        self.assertEqual(len(self.tables["基础扑克牌"]),52)
        self.assertEqual(len(self.tables["牌型"]),12)
        self.assertEqual(len(self.tables["动作"]),19)
        for name,key in (("幻灵牌","SPECTRALS"),("星球牌","PLANETS"),("塔罗牌","TAROTS"),
                         ("补充包","BOOSTERS"),("挑战","CHALLENGES"),("优惠券","VOUCHERS"),
                         ("跳盲标签","TAGS"),("小盲、大盲和 Boss","BLINDS")):
            self.assertEqual([r[1] for r in self.tables[name]],groups[key])
        for rows in self.tables.values():
            for row in rows:
                self.assertEqual(len(row),8)
                self.assertEqual(row[6],kc.NO)
                self.assertNotIn("|","".join(row))

    def test_missing_data_never_confers_credit(self):
        empty = {k:{} for k in kc.FILES}
        for t in kc.sections(self.labels,empty,set()):
            for r in t.rows:
                self.assertNotIn(kc.YES,r[2:7])
                self.assertEqual(r[4:7],(kc.NO,)*3)

    def test_separate_identity_sensitivity_and_action_change(self):
        if not all(self.data.values()):
            self.skipTest("requires local reports")
        rows = self.tables["传奇小丑"]+self.tables["其余小丑"]
        for i,model in enumerate(("main","night"),4):
            stats = self.data["catalog"]["models"][model]["groups"]["jokers"]
            self.assertEqual(sum(r[i].startswith("✓") for r in rows),stats["sensitive"])
            self.assertEqual(sum("↻" in r[i] for r in rows),stats["greedy_changed"])
        self.assertTrue(all(r[3]=="合成" and r[2]==kc.NO for r in self.tables["跳盲标签"]))
        self.assertTrue(all(r[2:7]==(kc.NO,)*5 for r in self.tables["通关标贴"]))
        base = self.tables["小丑版本"][0]
        self.assertEqual(base[4:6],(kc.NO,kc.NO))

    def test_deterministic_document(self):
        doc = kc.generate()
        self.assertEqual(doc,kc.generate())
        self.assertEqual(doc.count('<a id="part-'),len(self.tables))
        self.assertEqual(doc.count("](#part-"),len(self.tables))
