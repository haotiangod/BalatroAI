"""CPU checks for the skip exploration path and the matched pilot."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate_skip_pilot import ARMS, PLAY, SKIP, Trace, evalkit, opening_probabilities, packed, validate
from policy import BalatroPolicy, blind_temperature


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def setUp(self):
        self.seeds = ["DEV05000", "DEV05001"]
        self.vec = evalkit.be.BalatroVecEnv(2, dict(stake=8, deck="blue", unlock_mode="full",
                                                    obs_version=5, preview=True, auto_order=True), threads=1)
        self.host, self.arrays = packed.alloc_buffers(2, pin_memory=False)
        self.vec.bind_buffers(self.arrays)
        self.vec.reset_arrays(self.seeds)

    def test_temperature_only_for_binary_masks_and_gradients(self):
        mask = torch.zeros(4, 18, dtype=torch.bool)
        mask[:2, [PLAY, SKIP]] = True
        mask[1, 4] = True
        mask[2, [PLAY, 4]] = True
        logits = torch.ones(mask.shape, requires_grad=True)
        self.assertIs(blind_temperature(logits, mask, 1.), logits)
        result = blind_temperature(logits, mask, 4.)
        self.assertEqual(result[:, 0].tolist(), [.25, 1., 1., 1.])
        result.sum().backward()
        torch.testing.assert_close(logits.grad, result)

    def test_sampling_replay_and_greedy_use_expected_probabilities(self):
        obs, masks = packed.unpack(self.host)
        pol = BalatroPolicy(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_trunk=64,
                            obs_v4=True, obs_r5=True).eval()
        with torch.no_grad():
            pol.type_head.weight.zero_()
            pol.type_head.bias.zero_()
            pol.type_head.bias[PLAY] = 4
        original = pol.act(obs, masks, greedy=True)
        expected_skip = torch.sigmoid(torch.tensor(-4.)).item()
        info = opening_probabilities(pol, torch.device("cpu"), self.seeds, chunk=1)
        self.assertAlmostEqual(info["average"], expected_skip, places=6)
        pol.blind_temperature = 4.
        greedy = pol.act(obs, masks, greedy=True)
        torch.testing.assert_close(greedy["logp"], original["logp"])
        self.assertEqual(greedy["a_type"].tolist(), [PLAY, PLAY])
        sampled = pol.act(obs, masks, greedy=False)
        evaluated = pol.evaluate(obs, masks, sampled)
        torch.testing.assert_close(sampled["logp"], evaluated["logp"])
        expected = torch.log_softmax(torch.tensor([1., 0.]), dim=-1)
        torch.testing.assert_close(sampled["logp"], expected[(sampled["a_type"] == SKIP).long()])
        self.assertNotIn("blind_temperature", pol.state_dict())
        with self.assertRaisesRegex(ValueError, "temperature"):
            opening_probabilities(pol, torch.device("cpu"), self.seeds)

    def test_trace_excludes_inactive_lanes_and_repeated_boss(self):
        trace = Trace()
        active = np.array([True, False])
        def decision(step):
            trace.pre(None, self.arrays, np.array([SKIP, PLAY]), None, active,
                      self.seeds, np.array([step, step]))
        decision(1)
        self.assertEqual(list(trace.records), self.seeds[:1])
        row = trace.records[self.seeds[0]]
        self.assertEqual((row["choices"], row["skips"]), (1, 1))
        obs, masks = packed.unpack(self.arrays)
        masks["action_type_mask"][:, 4] = True
        obs["global"][:, 12] = 1
        self.arrays["blind_cleared"][:] = 1
        for ante in (3, 2):
            obs["global"][:, 17] = ante / 8
            decision(2)
            trace.post(self.arrays, active)
        self.assertEqual((row["highest_boss"], row["choices"], row["all_skips"]), (3, 1, 3))

    def test_identical_schedule_and_parent_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "parent.pt"
            torch.save(dict(global_step=16, env_seed_index=24), parent)
            folders = {k: Path(tmp) / k for k in ARMS}
            for k, path in folders.items():
                path.mkdir()
                blind, pos, temp = ARMS[k]
                env = dict(reward_blind_base=blind, reward_position_clear=pos, reward_ante_clear=0.,
                           reward_win_bonus=1., reward_loss_fixed=-1., reward_boss_extra=0.,
                           reward_blind_scale_with_ante=False, auto_order=True, preview=True)
                cfg = dict(run_dir=str(path), env_json=json.dumps(env), blind_temperature=temp,
                           stake=8, deck="blue", obs_version=5, unlock_mode="full", amp="fp16",
                           n_envs=2, rollout_len=4, total_steps=24)
                (path / "parent.sha256").write_text(hashlib.sha256(parent.read_bytes()).hexdigest())
                (path / "config.json").write_text(json.dumps(cfg))
                (path / "progress.csv").write_text("global_step,fallback,lr,loss_pi,loss_v,entropy,approx_kl\n"
                                                    "24,0,0.0001,0,0,1,0\n")
                (path / "blind_choices.csv").write_text("global_step,binary_choices,skips\n24,2,1\n")
                (path / "resources.csv").write_text("global_step,next_seed\n24,34\n")
            self.assertEqual(validate(parent, folders)["explore"]["train_skips"], 1)
            path = folders["explore"]
            (path / "resources.csv").write_text("global_step,next_seed\n24,36\n")
            with self.assertRaisesRegex(ValueError, "seed cursor"):
                validate(parent, folders)
            (path / "parent.sha256").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "Parent differs"):
                validate(parent, folders)


if __name__ == "__main__":
    unittest.main()
