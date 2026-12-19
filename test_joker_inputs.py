import unittest

import numpy as np

import joker_inputs as ji


class JokerInputsTests(unittest.TestCase):
    def test_copy_direction_changes_preview(self):
        for key in ("j_blueprint", "j_brainstorm"):
            inactive = ji.combo_snapshot(key, False)[0]
            active = ji.combo_snapshot(key, True)[0]
            self.assertTrue((inactive["hand"] == active["hand"]).all())
            self.assertTrue((active["g_pv"][:,1] > inactive["g_pv"][:,1]).all())

    def test_catalog_and_snapshots(self):
        catalog = ji.catalog()
        self.assertEqual(len(catalog), 150)
        self.assertEqual(len({r["key"] for r in catalog}), 150)
        for key in ["j_blueprint", "j_brainstorm", "j_joker"]:
            row = next(r for r in catalog if r["key"] == key)
            self.assertTrue(row["features"])
            obs, mask = ji.snapshot(key)
            self.assertTrue((obs["jokers_id"][:, 0] == row["id"]).all())
            self.assertTrue(mask["action_type_mask"][:, 2].all())
            masked = ji.without_scores(obs)
            self.assertTrue(obs["sub_play"][:, :, 2].any())
            self.assertFalse(masked["sub_play"][:, :, 2].any())
            self.assertTrue(np.array_equal(masked["sub_play"][:, :, :2], obs["sub_play"][:, :, :2]))
            self.assertTrue(np.array_equal(masked["g_pv"][:, 3:5], obs["g_pv"][:, 3:5]))
