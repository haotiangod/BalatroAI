import random
import unittest
from branch_budget import SearchBudget, proposals, paired_gain, roots


class TestBudget(unittest.TestCase):
    def test_shop_exit_reserve_never_duplicates_or_drops_anchor_or_top(self):
        from branch_budget import reserve_exit
        self.assertEqual(reserve_exit([8,8,15,10],(0,1)),[(0,1,2)])
        self.assertEqual(reserve_exit([15,8,10,8],(0,1)),[(0,1,2),(0,1,3)])
        self.assertEqual(reserve_exit([8,15,10],(0,1)),[(0,1,2)])
        self.assertEqual(reserve_exit([8,15],(0,1)),[(0,1)])
        self.assertEqual(reserve_exit([8,10,8],(0,1)),[(0,1,2)])

    def test_race_keeps_anchor_and_does_not_peek(self):
        from branch_budget import race_weights
        import numpy as np
        early = np.array([[1, 1, 0], [0, 1, 1], [2, 0, 1], [1, 1, 2]])
        final = np.array([[1, 1, 2], [0, 1, 0], [2, 0, 1], [1, 2, 2]])
        # Loser of the screen cannot reappear. Ties choose a random finalist,
        # then equal final scores keep the original.
        np.testing.assert_allclose(race_weights(early, final),
                                   [[1,0,0], [.5,.5,0], [1,0,0], [0,0,1]])
        np.testing.assert_allclose(race_weights(early[:, :2], final[:, :2]),
                                   [[1,0], [0,1], [1,0], [0,1]])
        with self.assertRaises(ValueError):
            race_weights(early, final[:, :2])
        with self.assertRaises(ValueError):
            race_weights(early, final * float("nan"))

    def test_include_original_distinct_and_explore(self):
        actions = [(16,0,1), (16,1,0), (7,0,1), (7,1,0), (2,1)]
        scores = [0,-1,2,-10,-100]
        pool = set()
        for i in range(50):
            group = proposals(actions,scores,random.Random(i))
            self.assertEqual(group[:2], (0,2))
            self.assertEqual(len(group), 3)
            pool.add(group[2])
        self.assertEqual(pool, {3,4})
        self.assertEqual(proposals([(6,0,1,2),(6,0,2,1)], [0,0], random.Random(42)),(0,1))
        with self.assertRaises(ValueError):
            proposals(actions,scores,random.Random(9),4)

    def test_priority_and_random_audit(self):
        candidates = {i: i/80 for i in range(80)}
        a = roots(candidates, random.Random(9))
        self.assertEqual(a, roots(candidates, random.Random(9)))
        self.assertEqual(len(set(a)), 16)
        self.assertTrue(set(range(68,80)).issubset(a))
        self.assertTrue(set(a[:4]).isdisjoint(range(68,80)))
        self.assertEqual(roots({}, random.Random(9)), [])
        with self.assertRaises(ValueError):
            roots({1: float("nan")}, random.Random(9))

    def test_step_time_and_episode_caps(self):
        budget = SearchBudget()
        budget.begin_update(20.)
        for _ in range(16):
            self.assertTrue(budget.reserve(12, 3, .01))
            budget.finish(.01)
        self.assertFalse(budget.reserve(12, 3, .01))
        self.assertFalse(budget.reserve(13, 2, .01))
        budget.begin_update(19.)
        self.assertFalse(budget.reserve(13, 3, 1.))
        self.assertTrue(budget.reserve(13, 2, .05))
        budget.finish(1.)
        self.assertFalse(budget.reserve(14, 3, .001))
        budget.begin_update(5.)
        self.assertFalse(budget.reserve(12, 2, .001))
        budget.end_episode(12)
        self.assertTrue(budget.reserve(12, 2, .001))
        self.assertEqual(budget.max_steps, 16)
        self.assertFalse(budget.finish(.26))
        self.assertEqual(budget.overruns, 1)

    def test_holdout_does_not_select(self):
        import numpy as np
        x = np.array([[0,0,1,1],[0,0,2,2],[1,1,0,0]])
        self.assertEqual(paired_gain(x,[0,1]), (0.,0.))
        self.assertEqual(paired_gain(x,[0,1,2]), (-1.,1.))
