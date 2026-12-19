"""CPU fixtures only. Do not launch an evaluation or fit weights."""
import unittest

import numpy as np
import torch

import knowledge_probe as kp


class KnowledgeProbeTests(unittest.TestCase):
    @unittest.skipUnless("LAST_TP_SET" in kp.po.R5,"extension predates the public history option")
    def test_history_is_opt_in_and_only_changes_its_reserved_columns(self):
        for seed in (992,1192):
            default,original = kp.fool_case(seed)
            _,disabled = kp.fool_case(seed,observe=False)
            for k in kp.PUBLIC:
                self.assertEqual(disabled[k].tobytes(),original[k].tobytes())
            enabled,_ = kp.history_case(original,seed)
            self.assertEqual(enabled["results"],default["results"])
            self.assertTrue(enabled["only_history_changed"])
            self.assertEqual(enabled["equal_inputs"],
                             dict(obs_f=False,obs_i=True,mask_b=True,mask_i=True))
            # Tarot positions in content order (0-based): Temperance 14, Hermit 9.
            self.assertEqual([np.flatnonzero(x).tolist() for x in enabled["features"]],
                             [[0,4,8],[0,3,9]])

    @unittest.skipUnless("LAST_TP_SET" in kp.po.R5,"extension predates the public history option")
    def test_history_requires_revision_five(self):
        for v in (3,4):
            with self.assertRaisesRegex(ValueError,"observe_last_tarot_planet"):
                kp.new_fixture(1,obs_version=v,observe_last_tarot_planet=True)
            with self.assertRaisesRegex(ValueError,"observe_last_tarot_planet"):
                kp.be.BalatroVecEnv(1,dict(obs_version=v,observe_last_tarot_planet=True),threads=1)

    def test_fool_has_a_public_history_alias(self):
        for seed in (992, 1192):
            row, before = kp.fool_case(seed)
            self.assertEqual(row["results"], ["c_temperance", "c_hermit"])
            self.assertEqual(row["cash"], [8,8])
            self.assertTrue(all(row["equal_inputs"].values()))
            self.assertEqual(set(before),set(kp.PUBLIC))
            for vals in before.values():
                np.testing.assert_array_equal(vals[0],vals[1])

    def test_effect_group_is_not_an_item_id(self):
        keys, tables = kp.coverage()
        self.assertEqual({k:len(v) for k,v in keys.items()},
                         dict(tarot=22,voucher=32,boss=28,tag=24))
        self.assertTrue(all(v["covered"] == len(keys[k]) for k,v in tables.items()))
        b = kp.fixtures("tarot",keys["tarot"])
        groups = kp.coarse_effects(keys["tarot"],b)
        self.assertEqual(len(groups),5)
        self.assertTrue(any({"c_death","c_chariot","c_justice"}.issubset(g["keys"]) for g in groups))
        self.assertEqual(sum(len(g["keys"]) for g in groups),22)

    def test_masking_never_changes_the_fixture_or_legality(self):
        for key, names in (("tarot",["c_death"]),("voucher",["v_grabber"]),
                           ("boss",["bl_eye"]),("tag",["tag_orbital"]),("money",[5])):
            original = kp.fixtures(key,names)
            saved = {k:v.copy() for k,v in original.items()}
            alt = kp.masked(key, original)
            for k in kp.PUBLIC:
                np.testing.assert_array_equal(original[k],saved[k])
            for k in ("mask_b","mask_i"):
                np.testing.assert_array_equal(alt[k],saved[k])
            self.assertTrue(any(not np.array_equal(alt[k],original[k]) for k in ("obs_i","obs_f")))

    def test_skip_sensitivity_survives_saturated_greedy_probability(self):
        class Saturated:
            def act(self,obs,m,greedy):
                n = len(obs["global"])
                ip = torch.zeros(n,kp.po.IP_COLS,dtype=torch.long)
                ip[:,kp.po.IP_TYPE] = kp.po.A_SELECT
                return kp.po.unpack_act(ip,torch.zeros(n,3))

            def evaluate(self,obs,m,action):
                skip = action["a_type"]==kp.po.A_SKIP
                value = obs["global"][:,21] - 30.
                return {"logp":torch.where(skip,value,0.)}

        money = [0, 15]
        result = kp.compare(Saturated(),"money",money,kp.fixtures("money",money))
        self.assertEqual(result["choice_changed"],0)
        self.assertEqual(result["logp_sensitive"],0)
        self.assertEqual(result["skip_log_odds_sensitive"],1)
        self.assertEqual(result["rows"][1]["abs_delta_skip_log_odds"],4.)
