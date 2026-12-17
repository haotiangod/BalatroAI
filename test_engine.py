"""Smoke checks for the compiled extension. No GPU, checkpoints or game files required."""

import unittest

import balatro_env as be


class EngineTests(unittest.TestCase):
    def test_seed_cursor_is_restorable(self):
        vec = be.BalatroVecEnv(3, {"deck": "blue", "stake": 8, "unlock_mode": "full"})
        vec.auto_seed_index = 3_899_520
        vec.reset_arrays()
        first = vec.current_seeds()
        cursor = vec.auto_seed_index
        self.assertEqual(cursor, 3_899_523)
        vec.reset_arrays()
        next_seeds = vec.current_seeds()
        self.assertTrue(set(first).isdisjoint(next_seeds))
        restored = be.BalatroVecEnv(3, {})
        restored.auto_seed_index = cursor
        restored.reset_arrays()
        self.assertEqual(restored.current_seeds(), next_seeds)
        self.assertEqual(restored.auto_seed_index, cursor + 3)

    def test_reward_bindings(self):
        be.BalatroVecEnv(1, dict(reward_loss_fixed=-1., reward_ante_clear=.1,
                                 reward_blind_base=0., reward_blind_scale_with_ante=False))
        be.BalatroVecEnv(1, dict(reward_position_clear=.1, reward_blind_base=0., reward_boss_extra=0.))
        with self.assertRaises(ValueError):
            be.BalatroVecEnv(1, dict(reward_position_clear=-.1))
        for key in ("reward_ante_clear", "reward_loss_fixed", "reward_position_clear"):
            with self.assertRaises(ValueError):
                be.BalatroVecEnv(1, {key: float("nan")})


if __name__ == "__main__":
    unittest.main()
