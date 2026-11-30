"""Execution optimization preserves legal actions, tails and rollout targets."""
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/stanza'), str(ROOT / 'support/spmrl')]
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import Shift, Reduce, TransitionScheme
from stanza.models.constituency.canonical_top_down import CanonicalNT, CanonicalShift, CanonicalReduce, CanonicalFinish
from stanza.models.constituency.tree_reader import read_trees
from oracles import rollout
from oracles.structure import Action, structural_completion, structural_key

SETTINGS = dict(root_candidates=4, neural_horizon=3, max_live_states=64)


class ReferenceAdapter(rollout.StanzaRolloutAdapter):
    def legal_ids(self, state):
        return [i for i, a in enumerate(self.model.transitions) if a.is_legal(state, self.model)]

    def rank_many(self, states):
        if self.ranker:
            return self.ranker(states)
        if not hasattr(self.model, 'parameters'):
            return [list(self.action_ids) for _ in states]
        result = []
        for start in range(0, len(states), self.settings['max_live_states']):
            logits, _, _ = self.model.predict(states[start:start + self.settings['max_live_states']], is_legal=False)
            result.extend(logits.argsort(descending=True, stable=True).tolist())
            self.model_forwards += 1
        return result

    def complete_tail(self, state):
        key = (id(state.word_queue), structural_key(state, self.model))
        if key in self.tail_cache:
            tree, count = self.tail_cache[key]
            return tree, count, True
        sequence, tree = structural_completion(state, self.model, self.contexts[0].actions, self.guard)
        self.tail_cache[key] = (tree, len(sequence))
        return tree, len(sequence), False


def fixture(system, n):
    scheme = TransitionScheme.BOTTOM_UP if system == 'bu' else TransitionScheme.CANONICAL_PAIRED_TOP_DOWN
    model = SimpleModel(scheme, unary_limit=2, root_labels=('TOP', 'ROOT'))
    labels = ['A' + str(i) for i in range(12)]
    model.args = {'phrase_labels': ['TOP', 'ROOT', *labels]}
    model.transitions = ([Shift(), Reduce('TOP', 1), Reduce('ROOT', 1), Reduce('TOP', 2),
                          *[Reduce(x, k) for x in labels for k in (1, 2, 3, 5)]] if system == 'bu' else
                         [CanonicalNT('TOP'), *[CanonicalNT(x) for x in labels], CanonicalShift(),
                          CanonicalReduce(), CanonicalFinish(), CanonicalNT('ROOT')])
    gold = read_trees('(TOP (A0 ' + ' '.join('(P w' + str(i) + ')' for i in range(n)) + '))')[0]
    words = [('w' + str(i), 'PRED') for i in range(n)]
    state = model.initial_state_from_words([words])[0]
    return model, gold, words, state


class RolloutExecutionTests(unittest.TestCase):
    def test_bu_grouping_reduces_checks_and_preserves_custom_action_rules(self):
        model, gold, _, state = fixture('bu', 3)
        class CustomReduce(Reduce):
            def is_legal(self, state, model):
                return self.label[0] == 'ALLOWED' and super().is_legal(state, model)
        model.transitions.extend([CustomReduce('ALLOWED', 2), CustomReduce('DENIED', 2)])
        shift = next(a for a in model.transitions if isinstance(a, Shift))
        for _ in range(3):
            state = model.bulk_apply([state], [shift], fail=True)[0]
        context = rollout.RolloutOracle(model, gold)
        optimized = rollout.StanzaRolloutAdapter([context], SETTINGS)
        reference = ReferenceAdapter([context], SETTINGS)
        calls = [0]
        original = Reduce.is_legal
        def counted(action, current, parser):
            calls[0] += 1
            return original(action, current, parser)
        with patch.object(Reduce, 'is_legal', counted):
            expected = reference.legal_ids(state)
            previous_calls = calls[0]
            calls[0] = 0
            actual = optimized.legal_ids(state)
            self.assertLess(calls[0], previous_calls)
        self.assertEqual(actual, expected)
        self.assertIn(len(model.transitions) - 2, actual)
        self.assertNotIn(len(model.transitions) - 1, actual)

    def test_random_prefixes_preserve_legal_lists_and_complete_tail_actions(self):
        rng = random.Random(731)
        for system in ('td', 'bu'):
            for n in (1, 3, 7):
                model, gold, words, state = fixture(system, n)
                context = rollout.RolloutOracle(model, gold)
                adapter = rollout.StanzaRolloutAdapter([context], SETTINGS)
                reference = ReferenceAdapter([context], SETTINGS)
                for step in range(120):
                    if state.finished(model) or state.num_transitions > n * 12:
                        state = model.initial_state_from_words([words])[0]
                    legal = reference.legal_ids(state)
                    self.assertEqual(adapter.legal_ids(state), legal)
                    if step % 11 == 0:
                        sequence, expected_tree = structural_completion(state, model, context.actions, adapter.guard)
                        trace, apply = [], SimpleModel.bulk_apply
                        def record(self, states, actions, *args, **kwargs):
                            trace.extend(repr(a) for a in actions)
                            return apply(self, states, actions, *args, **kwargs)
                        current = rollout.StanzaRolloutAdapter([context], SETTINGS)
                        with patch.object(SimpleModel, 'bulk_apply', record):
                            tree, count, cached = current.complete_tail(state)
                        self.assertEqual(trace, [repr(a) for a in sequence])
                        self.assertEqual(str(tree), str(expected_tree))
                        self.assertEqual(count, len(sequence))
                        self.assertFalse(cached)
                    viable = [i for i in legal if adapter.completable(state, i)]
                    state = model.bulk_apply([state], [model.transitions[rng.choice(viable)]], fail=True)[0]

    def test_stable_ranking_uses_same_logits_and_respects_custom_predictors(self):
        import torch
        from stanza.models.constituency.lstm_model import LSTMModel
        class TinyModel(LSTMModel):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.transition_scheme = TransitionScheme.CANONICAL_PAIRED_TOP_DOWN
                self.transitions = [CanonicalNT('TOP'), CanonicalNT('A'), CanonicalShift()]
            def forward(self, states):
                return torch.tensor([[1., 1., 2.]] * len(states))
        model = TinyModel()
        context = SimpleNamespace(model=model, actions=(Action(2, root=True), Action(2), Action(0)), n=2)
        adapter = rollout.StanzaRolloutAdapter([context], SETTINGS)
        self.assertEqual(adapter.rank_many([None, None]), ReferenceAdapter([context], SETTINGS).rank_many([None, None]))
        self.assertEqual(adapter.rank_many([None]), [[2, 0, 1]])
        with patch.object(model, 'predict', return_value=(torch.tensor([[3., 1., 2.]]), None, None)) as custom:
            self.assertEqual(adapter.rank_many([None]), [[0, 2, 1]])
            custom.assert_called_once()

    def test_full_rollout_results_and_search_counts_match_reference(self):
        for system in ('td', 'bu'):
            model, gold, _, state = fixture(system, 3)
            context = rollout.RolloutOracle(model, gold)
            actual = rollout.RolloutOracle.query_many([context], [state], None, SETTINGS)
            with patch.object(rollout, 'StanzaRolloutAdapter', ReferenceAdapter):
                expected = rollout.RolloutOracle.query_many([context], [state], None, SETTINGS)
            self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
