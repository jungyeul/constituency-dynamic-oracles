"""Pure search tests independent of the Stanza neural implementation."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracles.rollout import bounded_rollout


class ToyAdapter:
    action_ids = (0, 1, 2)
    def __init__(self):
        self.tails = 0
    def legal_ids(self, state):
        return list(self.action_ids)
    def completable(self, state, action):
        return action != 2
    def apply_many(self, states, actions):
        return [(state[0] + 1, state[1] + (a,)) for state, a in zip(states, actions)]
    def finished(self, state):
        return state[0] >= 3
    def rank_many(self, states):
        return [[0, 1, 2] for _ in states]
    def loss(self, state, owner):
        assert self.finished(state)
        return sum(state[1]) + owner
    def loss_tree(self, tree, owner):
        return self.loss(tree, owner)
    def complete_tail(self, state):
        self.tails += 1
        count = 3 - state[0]
        return (3, state[1] + (0,) * count), count, False


class RolloutSearchTests(unittest.TestCase):
    def test_full_terminal_loss_and_dead_end_rejection(self):
        adapter = ToyAdapter()
        result, stats = bounded_rollout(adapter, [(0, ())], [[2, 1, 0]],
                                       dict(root_candidates=3, neural_horizon=4))
        self.assertEqual(result[0]['loss'], 0)
        self.assertEqual(result[0]['action'], 0)
        self.assertEqual(result[0]['costs'][2], math.inf)
        self.assertEqual(stats['terminal_rollouts'], 2)
        self.assertEqual(stats['tail_rollouts'], 0)

    def test_pruning_is_explicit_and_tail_is_complete(self):
        adapter = ToyAdapter()
        result, stats = bounded_rollout(adapter, [(0, ())], [[1, 0, 2]],
                                       dict(root_candidates=1, neural_horizon=0))
        self.assertEqual(result[0]['action'], 1)
        self.assertEqual(result[0]['loss'], 1)
        self.assertEqual(result[0]['costs'][0], math.inf)
        self.assertEqual(stats['pruned_roots'], 1)
        self.assertEqual(stats['tail_steps'], 2)
        self.assertEqual(stats['tail_rollouts'], 1)

    def test_batched_owners_are_not_mixed(self):
        result, _ = bounded_rollout(ToyAdapter(), [(0, ()), (0, ())], [[0, 1, 2]] * 2,
                                   dict(root_candidates=2, neural_horizon=1))
        self.assertEqual([r['loss'] for r in result], [0, 1])


if __name__ == '__main__':
    unittest.main()
