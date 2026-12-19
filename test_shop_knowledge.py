import unittest

import numpy as np
import torch

import shop_knowledge as sk


class TestShopKnowledge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b,cls.rows,cls.meta = sk.load_shops()

    def test_legal_pairs_without_outcome_selection(self):
        self.assertEqual(self.meta["archive_rows"],404)
        self.assertEqual(self.meta["all_prices"],{7:2,10:402})
        self.assertEqual(len(self.rows),99)
        self.assertTrue(sk.eligible(self.b).all())
        self.assertTrue(all(r["cash"]-r["bankrupt_at"]>=r["price"] for r in self.rows))
        self.assertEqual(sk.dollars(np.array([-2.,0.,3.])).tolist(),[-3,0,7])

    def test_only_requested_columns_change(self):
        source = sk.snapshot(self.b)
        for field in sk.FIELDS:
            alt = sk.ablate(self.b,field)
            for k in sk.PUBLIC:
                np.testing.assert_array_equal(self.b[k],source[k])
            for k in ("mask_b","mask_i"):
                np.testing.assert_array_equal(alt[k],source[k])
            count = sum(np.any(alt[k]!=source[k],axis=0).sum() for k in ("obs_i","obs_f"))
            self.assertEqual(count,2 if field=="both_ids" else 1)

    def test_joint_action_and_illegal_pointer(self):
        class Pair:
            def evaluate(self,o,m,a):
                buy = a["a_type"]==sk.po.A_BUY
                assert torch.all(a["a_ptr"]==torch.where(buy,sk.ROW,-1))
                return {"logp":torch.where(buy,-4.,-1.)}
        b = sk.snapshot(self.b)
        np.testing.assert_array_equal(sk.score(Pair(),b),np.full(len(self.rows),-3.))
        sk.packed.unpack(b)[1]["shop_mask"][0,sk.ROW] = False
        with self.assertRaisesRegex(ValueError,"illegal pair"):
            sk.score(Pair(),b)
