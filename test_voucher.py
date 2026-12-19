"""Explicit preferences for a named action must fail before inference."""
import sys
import unittest
import torch

from voucher_train import ENGINE
sys.path.insert(0, str(ENGINE/"python"))
import packed
from policy import BalatroPolicy, A_BUY, A_END_SHOP, SHOP_VOUCHER_ROW, voucher_rows


class VoucherTemperature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads,old)
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.net=BalatroPolicy(d_model=48,n_layers=1,n_heads=4,d_ff=96,d_trunk=96)

    def test_targeted_temperature_is_forbidden(self):
        for field in ("voucher_temperature", "blind_temperature"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                setattr(self.net, field, 2.5)
