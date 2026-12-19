"""Check each fixture, exact masking scope and rescoring of the original decision."""
import unittest

import numpy as np
import torch

import catalog_probe as cp


class CatalogProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys = cp.source_keys()
        cls.panels = {k:cp.center_panel(k,v) for k,v in cls.keys.items()}
        cls.panels.update(cp.card_panels())

    def test_every_held_center_matches_the_engine_id(self):
        for group,n in (("jokers",150),("planets",12)):
            data,rows = self.panels[group]
            obs,m = cp.packed.unpack(data)
            self.assertEqual([r["key"] for r in rows],self.keys[group])
            self.assertEqual(len({r["id"] for r in rows}),n)
            self.assertTrue(m["action_type_mask"][:,cp.po.A_PLAY].all())
            catalog = cp.be.catalog_keys()
            for i,r in enumerate(rows):
                self.assertTrue(r["identity_confirmed"])
                self.assertEqual(catalog[obs[r["field"]][i,r["slot"]]],r["key"])

    def test_all_planets_raise_different_hand_levels(self):
        _,rows = self.panels["planets"]
        self.assertEqual({r["levelled_hand"] for r in rows},set(cp.HAND_TYPES))
        self.assertEqual(len({tuple(r["token"][3:9]) for r in rows}),1)
        self.assertEqual(rows[0]["levelled_hand"],"Pair")

    def test_public_card_coverage(self):
        b,rows = self.panels["cards"]
        o,m = cp.packed.unpack(b)
        self.assertEqual({r["key"] for r in rows},{s+"_"+r for s in cp.SUITS for r in cp.RANKS})
        self.assertEqual({r["id"] for r in rows},set(range(52)))
        for i,r in enumerate(rows):
            h = o["hand"][i,r["slot"]]
            self.assertTrue(m["card_mask"][i,r["slot"]])
            self.assertEqual(h[20],1)
            self.assertEqual(h[22],0)
            self.assertEqual(h[cp.RANKS.index(r["rank"])],1)
            self.assertEqual(h[13+cp.SUITS.index(r["suit"])],1)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            cp.card_panels(limit=1)

    def test_interventions_are_local(self):
        for group,(b,rows) in self.panels.items():
            saved = cp.snapshot(b)
            alt = cp.ablate(group,b,rows)
            for k in cp.PUBLIC:
                np.testing.assert_array_equal(saved[k],b[k])
            for k in ("mask_b","mask_i"):
                np.testing.assert_array_equal(alt[k],saved[k])
            o = cp.packed.unpack(alt)[0]
            for i,r in enumerate(rows):
                if group in cp.CARD_FIELDS:
                    self.assertFalse(o["hand"][i,r["slot"],cp.CARD_FIELDS[group][1]].any())
                else:
                    self.assertEqual(o[r["field"]][i,r["slot"]],0)

    def test_rescore_uses_original_action_even_when_greedy_changes(self):
        class Policy:
            def act(self,o,m,greedy):
                n = len(o["consumables_id"])
                ip = torch.zeros(n,cp.po.IP_COLS,dtype=torch.long)
                ip[:,cp.po.IP_VALID] = 1
                ip[:,cp.po.IP_TYPE] = cp.po.A_PLAY
                ip[:,cp.po.IP_SUB] = (o["consumables_id"][:,0]==0).long()
                return cp.po.unpack_act(ip,torch.zeros(n,3))

            def evaluate(self,o,m,actions):
                return {"logp":actions["a_sub"].float()-1}

        b,rows = self.panels["planets"]
        originals = [dict(row) for row in rows]
        stats = cp.probe(Policy(),"fixture","planets",b,originals)
        self.assertEqual(stats["greedy_changed"],12)
        self.assertTrue(all(r["fixture"]["abs_delta_logp"]==1 for r in originals))
