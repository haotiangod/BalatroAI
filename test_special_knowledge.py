"""Fixed legal fixtures only, no training or policy-driven steps."""
import unittest
import numpy as np
import torch

import special_knowledge as sk


class SpecialKnowledgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec,cls.info = sk.spectral_rows()
        cls.legend,cls.jokers = sk.legend_rows()
        cls.hand,cls.cards = sk.hand_rows()
        cls.dyn,cls.effects = sk.dynamic_rows()

    def test_spectral_descriptors_and_six_fields_are_separate(self):
        table = sk.descriptors()
        self.assertEqual([table[k]["unique"] for k in ("spectral","legendary","enhancement")],[18,5,8])
        self.assertEqual(len(self.info["effect_groups"]),8)
        zero = [r["key"] for r in self.info["rows"] if not any(r["effect"])]
        self.assertEqual(len(zero),7)
        self.assertTrue({"c_wraith","c_soul"}.issubset(zero))
        self.assertFalse(table["consumable_rarity_columns"])
        _,m = sk.packed.unpack(self.spec)
        self.assertTrue(m["consumable_use_mask"][:,0].all())
        self.assertTrue(m["consumable_sell_mask"][:,0].all())

    def test_real_spectral_results(self):
        results = sk.spectral_results()
        self.assertEqual(results["c_soul"]["rarity"][1],4)
        self.assertIn(results["c_soul"]["held"][1],sk.LEGENDS)
        self.assertEqual(results["c_wraith"]["rarity"][1],3)
        self.assertEqual(results["c_wraith"]["cash"],0)
        self.assertEqual(results["c_hex"]["edition"][0],3)
        self.assertEqual(results["c_ectoplasm"]["edition"][0],4)
        self.assertEqual(results["c_ectoplasm"]["hand_size"],7)

    def test_edition_and_other_card_modifiers(self):
        self.assertEqual(len(self.jokers),25)
        for key in sk.LEGENDS:
            variants = [r for r in self.jokers if r["key"]==key]
            self.assertEqual([r["token"][3] for r in variants],[0,1,2,3,4])
            self.assertEqual([r["joker_slots"] for r in variants],[5,5,5,5,6])
        self.assertEqual([r["modified"]["score"] for r in self.cards[:3]],[66,176,24])
        self.assertEqual(len(self.cards),15)
        self.assertEqual([r["code"] for r in self.cards[3:11]],list(range(1,9)))
        self.assertEqual([r["code"] for r in self.cards[11:]],[1,2,3,4])

    def test_public_legendary_triggers(self):
        c,t,y1,y2,h,p = self.effects
        self.assertEqual(c["xmult"],[1,3])
        self.assertEqual(t["with_joker"],[30,16])
        self.assertEqual(t["without_joker"],[15,16])
        self.assertEqual(y1["remaining"],3)
        self.assertEqual([r["remaining"] for r in y2["progress"]],[23,18,13,8,3,23])
        self.assertEqual([r["xmult"] for r in y2["progress"]],[1,1,1,1,1,2])
        self.assertTrue(h["disabled"])
        self.assertEqual(p["items"],["c_hermit","c_hermit"])
        self.assertEqual(p["negative"],[0,1])

    def test_masks_and_originals_remain_intact(self):
        for data,rows,field,n in ((self.spec,self.info["rows"],"effect",11),
                                  (self.spec,self.info["rows"],"consumables_id",18),
                                  (self.legend,self.jokers,"jokers_id",25),
                                  (self.legend,self.jokers,"joker_edition",20),
                                  (self.hand,self.cards,"modifier",15),
                                  (self.hand,self.cards,"score_preview",15),
                                  (self.dyn,self.effects,"dynamic",6)):
            old = sk.snapshot(data)
            alt = sk.ablate(data,rows,field)
            for k in sk.PUBLIC:
                np.testing.assert_array_equal(data[k],old[k])
            for k in ("mask_b","mask_i"):
                np.testing.assert_array_equal(alt[k],old[k])
            self.assertEqual(np.logical_or.reduce([(data[k]!=alt[k]).any(1) for k in sk.PUBLIC]).sum(),n)

    def test_legal_pairs_include_the_specified_target(self):
        class Audit:
            def evaluate(self,o,m,action):
                t = int(action["a_type"][0])
                if t==sk.po.A_USE_C:
                    assert torch.equal(action["a_ntgt"],m["use_target_bounds"][:,0,0])
                    assert (action["a_tgt"][action["a_ntgt"]==1,0]==0).all()
                return {"logp":-action["a_type"].float()}
        for section,data in (("spectral",self.spec),("legendary",self.legend),("hand",self.hand)):
            o,m = sk.packed.unpack({k:torch.from_numpy(v.copy()) for k,v in data.items()})
            ratio = sk.ratio(Audit(),o,m,section)
            self.assertEqual(len(ratio),len(data["obs_i"]))
            m["action_type_mask"][0,:] = False
            with self.assertRaisesRegex(ValueError,"illegal decision"):
                sk.ratio(Audit(),o,m,section)
