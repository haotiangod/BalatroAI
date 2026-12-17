"""Regression checks for evaluation accounting and training controls."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluate_pair import Behavior, evalkit, packed, validate_pair


class PairTests(unittest.TestCase):
    def test_trace_tracks_active_lanes_and_first_ante_three_visit(self):
        trace = Behavior()
        _, arrays = packed.alloc_buffers(2)
        obs = packed.PACKED["obs_f"]
        arrays["obs_f"].fill(0)
        arrays["mask_b"].fill(0)
        arrays["obs_f"][:, obs["global"]["offset"] + 17] = 3 / 8
        j = obs["jokers"]
        arrays["obs_f"][0, j["offset"]] = 1
        mask = packed.PACKED["mask_b"]["action_type_mask"]["offset"]
        arrays["mask_b"][0, mask + evalkit.ACTION_NAMES.index("sell_joker")] = 1

        def decision(action):
            actions = np.full(2, evalkit.ACTION_NAMES.index(action))
            trace.pre(None, arrays, actions, None, np.array([True, False]), ["a", "b"], None)

        decision("select_blind")
        arrays["obs_f"][0, j["offset"] + j["shape"][1]] = 1
        decision("end_shop")
        decision("select_blind")
        row = {"seed": "a"}
        trace.annotate([row])
        self.assertNotIn("b", trace.data)
        self.assertEqual(row["first_a3_jokers"], 1)
        self.assertEqual(row["peak_jokers"], 2)
        self.assertEqual(row["leave_can_sell"], 1)
        self.assertEqual(row["leave_can_reroll"], 0)

    def test_pair_requires_shared_checkpoint_config_and_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "checkpoint"
            parent.write_bytes(b"test")
            digest = hashlib.sha256(b"test").hexdigest()
            folders = {k: root / k for k in ("blind", "ante")}
            for mode, folder in folders.items():
                folder.mkdir()
                env = dict(reward_ante_clear=0.1 if mode == "ante" else 0,
                           reward_blind_base=0.1 if mode == "blind" else 0)
                cfg = dict(run_dir=str(folder), resume=str(parent),
                           stake=8, deck="blue", unlock_mode="full", no_preview=False,
                           obs_version=5, total_steps=16, env_json=json.dumps(env), amp="fp16")
                (folder / "config.json").write_text(json.dumps(cfg))
                (folder / "parent.sha256").write_text(digest)
                (folder / "resources.csv").write_text("global_step,next_seed\n16,32\n")
            self.assertEqual(validate_pair(parent, folders), digest)
            (folders["ante"] / "resources.csv").write_text("global_step,next_seed\n16,48\n")
            with self.assertRaisesRegex(ValueError, "schedules"):
                validate_pair(parent, folders)
            parent.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "parent"):
                validate_pair(parent, folders)


if __name__ == "__main__":
    unittest.main()
