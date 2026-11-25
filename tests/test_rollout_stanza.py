"""Actual-transition R2 checks, including exact exhaustive small instances."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/stanza'), str(ROOT / 'support/spmrl')]
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import Shift, Reduce, TransitionScheme
from stanza.models.constituency.canonical_top_down import CanonicalNT, CanonicalShift, CanonicalReduce, CanonicalFinish
from stanza.models.constituency.tree_reader import read_trees
from oracles.reachability import ReachabilityOracle
from oracles.rollout import RolloutOracle, StanzaRolloutAdapter, SearchLimitExceeded, isolated_inference
from oracles.structure import CompletionGuard, tree_loss

SETTINGS = dict(root_candidates=4, neural_horizon=4, max_live_states=64)


def model_and_state(system, text):
    tree = read_trees(text)[0]
    scheme = TransitionScheme.BOTTOM_UP if system == 'bu' else TransitionScheme.CANONICAL_PAIRED_TOP_DOWN
    model = SimpleModel(scheme, unary_limit=0, root_labels=('TOP',))
    model.args = {'phrase_labels': ['TOP', 'A', 'B']}
    model.transitions = ([Shift(), Reduce('TOP', 1), Reduce('A', 1), Reduce('A', 2), Reduce('B', 2)]
                         if system == 'bu' else
                         [CanonicalNT('TOP'), CanonicalNT('A'), CanonicalNT('B'),
                          CanonicalShift(), CanonicalReduce(), CanonicalFinish()])
    state = model.initial_state_from_words([[(word, 'PRED') for word in tree.leaf_labels()]])[0]
    return model, tree, state


class StanzaRolloutTests(unittest.TestCase):
    def test_search_restores_rng_modes_and_leaves_gradients_unchanged(self):
        import random
        import torch
        model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.5))
        model.train()
        model[1].eval()
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        modes = [m.training for m in model.modules()]
        cpu_rng, python_rng = torch.get_rng_state().clone(), random.getstate()
        gradients = [p.grad.clone() for p in model.parameters()]
        with isolated_inference(model):
            self.assertFalse(model.training)
            self.assertFalse(model(torch.ones(1, 3)).requires_grad)
            torch.rand(8)
            random.random()
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertEqual(python_rng, random.getstate())
        self.assertEqual(modes, [m.training for m in model.modules()])
        for parameter, gradient in zip(model.parameters(), gradients):
            self.assertTrue(torch.equal(parameter.grad, gradient))

    def test_exact_enumeration_matches_r1_including_all_costs(self):
        for system, text in [('bu', '(TOP (A (NN x) (NN y)))'), ('td', '(TOP (A (B (NN x))))')]:
            model, gold, state = model_and_state(system, text)
            exact = RolloutOracle(model, gold).query_exhaustive(state)
            r1 = ReachabilityOracle(model, gold)
            self.assertEqual(exact['loss'], r1.query(state)[0])
            for i, loss in exact['costs'].items():
                child = model.bulk_apply([state], [model.transitions[i]], fail=True)[0]
                self.assertEqual(loss, r1.query(child)[0])
            self.assertTrue(exact['exact'])

    def test_exhaustive_budget_exhaustion_never_claims_exactness(self):
        model, gold, state = model_and_state('td', '(TOP (A (NN x)))')
        with self.assertRaises(SearchLimitExceeded):
            RolloutOracle(model, gold).query_exhaustive(state, max_states=1)

    def test_rollouts_use_no_r1_chart_and_are_upper_bounds(self):
        for system in ('bu', 'td'):
            model, gold, state = model_and_state(system, '(TOP (A (NN x) (NN y)))')
            context = RolloutOracle(model, gold)
            with patch('oracles.reachability.Problem.query', side_effect=AssertionError('R1 called')):
                results, stats = RolloutOracle.query_many([context], [state], None, SETTINGS)
            r1 = ReachabilityOracle(model, gold)
            answer = results[0]
            self.assertGreaterEqual(answer['loss'], r1.query(state)[0])
            for i, cost in answer['costs'].items():
                child = model.bulk_apply([state], [model.transitions[i]], fail=True)[0]
                self.assertGreaterEqual(cost, r1.query(child)[0])
            self.assertGreater(stats['terminal_rollouts'], 0)

    def test_tail_cache_keeps_sentences_and_pos_separate(self):
        for system in ('bu', 'td'):
            model, gold, first = model_and_state(system, '(TOP (A (NN same) (NN first)))')
            second = model.initial_state_from_words([[('same', 'OTHER'), ('second', 'OTHER')]])[0]
            contexts = [RolloutOracle(model, gold)] * 2
            adapter = StanzaRolloutAdapter(contexts, SETTINGS)
            a, _, _ = adapter.complete_tail(first)
            b, _, cached = adapter.complete_tail(second)
            self.assertFalse(cached)
            self.assertEqual(a.leaf_labels(), ['same', 'first'])
            self.assertEqual(b.leaf_labels(), ['same', 'second'])
            self.assertEqual([p.label for p in b.yield_preterminals()], ['OTHER', 'OTHER'])

    def test_completion_guards_match_previous_boolean_viability(self):
        model, gold, state = model_and_state('bu', '(TOP (A (NN x) (NN y)))')
        context = RolloutOracle(model, gold)
        guard = CompletionGuard(context.actions, 2)
        self.assertEqual([v < float('inf') for v in guard.distance], [False, True, True])


if __name__ == '__main__':
    unittest.main()
