import unittest
import math

import torch

import sys
from voucher_train import ENGINE, ENV
sys.path.insert(0, str(ENGINE / "python"))
import evalkit
import packed
from rule_inputs import BASE_CHIPS, RuleInputs, ladder


class InputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.be = evalkit.be
        cls.model = RuleInputs(cls.be, 32)
        cls.vec = cls.be.BalatroVecEnv(8, dict(ENV, deck="blue", stake=8, unlock_mode="full"), threads=1)
        cls.h, cls.a = packed.alloc_buffers(8, pin_memory=False)
        cls.vec.bind_buffers(cls.a)
        cls.vec.reset_arrays(evalkit.panel_seeds("DEV", 8, 61000))

    def fresh(self):
        return {k:v.clone() for k,v in packed.obs_dict(self.h["obs_f"], self.h["obs_i"]).items()}

    def test_ladder_matches_gold_oracle(self):
        table = ladder().view(9, 9, 4)
        rows = (ENGINE.parent/"engine/tests/fixtures/blind_ladder_vectors.tsv").read_text().splitlines()
        self.assertEqual(len(rows), 180)
        for i, line in enumerate(rows[120:128], 1):
            cells = line.split("\t")
            self.assertEqual(int(cells[1]), 3)
            self.assertEqual(int(cells[2]), i)
            for current in range(i+1):
                for k, price in enumerate(cells[4:7]):
                    self.assertAlmostEqual(table[current, i-current, k].item(), math.log2(1+float(price))/16, 6)
        self.assertEqual(BASE_CHIPS[0], 100)
        self.assertEqual(float(table[8, 1:].abs().sum()), 0)

    def test_real_observation_and_zero_output(self):
        obs = self.fresh()
        g, shop = self.model(obs)
        self.assertEqual(float(g.detach().abs().sum() + shop.detach().abs().sum()), 0)
        context, info = self.model.features(obs)
        self.assertTrue(torch.equal(context[:,36:39], obs["g_pv"][:,7:10]))
        self.assertTrue(torch.allclose(context[:, :2], obs["g_pv"][:,7:9]))
        self.assertAlmostEqual(float(context[0,4]), math.log2(1001)/16, 6)
        self.assertTrue(torch.isfinite(context).all())
        self.assertFalse(info.any())

    def test_cash_and_coupon_are_distinct(self):
        obs = self.fresh()
        g = obs["global"]
        g[:,185:209] = 0
        g[0,185+self.be.tag_keys().index("tag_coupon")] = 1
        g[1:,185+self.be.tag_keys().index("tag_voucher")] = 1
        g[2,21] = math.log2(11)
        g[3,129+self.model.sale] = 1
        g[4,129+self.model.sale] = g[4,129+self.model.liquid] = 1
        context,_ = self.model.features(obs)
        self.assertEqual(float(context[0,-2]), 0)
        self.assertAlmostEqual(float(context[1,-2]), -.6, 6)
        self.assertEqual(float(context[2,-2]), 0)
        self.assertAlmostEqual(float(context[3,-2]), -.3, 6)
        self.assertAlmostEqual(float(context[4,-2]), -.1, 6)
        self.assertFalse(torch.equal(context[0], context[1]))

    def test_shop_prices_upper_effects_and_gradients(self):
        obs = self.fresh()
        for i, k in enumerate(("v_blank", "v_antimatter", "v_hieroglyph", "v_petroglyph")):
            obs["shop_id"][i,4] = self.be.catalog_keys().index(k)
            obs["shop"][i,4,4] = 1
            obs["shop"][i,4,6] = math.log2(11)
        obs["global"][1,21] = math.log2(12)
        _, s = self.model.features(obs)
        self.assertTrue(torch.equal(s[0,4,37:74], s[1,4,:37]))
        self.assertTrue(torch.equal(s[2,4,37:74], s[3,4,:37]))
        self.assertEqual(float(s[1,4,37:74].sum()), 0)
        self.assertEqual(float(s[0,4,-1]), 0)
        self.assertEqual(float(s[1,4,-1]), 1)
        self.assertFalse(s[:,6].any())
        self.model.zero_grad(set_to_none=True)
        g,shop = self.model(obs)
        (g.sum()+shop.sum()).backward()
        for branch in (self.model.to_global,self.model.to_shop):
            self.assertGreater(float(branch[-1].weight.grad.abs().sum()),0)

    def test_ante_drop_and_empty_padding(self):
        obs = self.fresh()
        obs["global"][:,17] = torch.tensor([-1,0,1,2,3,4,7,8])/8
        context,_ = self.model.features(obs)
        self.assertTrue(torch.equal(context[0,:36], context[1,:36]))
        self.assertAlmostEqual(float(context[1,4]), math.log2(301)/16, 6)
        self.assertFalse(context[7,4:36].any())
