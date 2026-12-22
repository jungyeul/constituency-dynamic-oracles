"""Exercise R1 through the unmodified Stanza transition implementations."""
from collections import Counter
from pathlib import Path
import os
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('SPMRL_DATA', str(ROOT/'data/spmrl')))
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/stanza'), str(ROOT / 'support/spmrl')]
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import Shift, Reduce, TransitionScheme
from stanza.models.constituency.canonical_top_down import CanonicalNT, CanonicalShift, CanonicalReduce, CanonicalFinish
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.tree_reader import read_trees
from oracles.reachability import ReachabilityOracle


def loss(tree, gold):
    def collect(current):
        counter = Counter()
        def walk(t, start, root=False):
            if t.is_preterminal():
                return start + 1
            end = start
            for child in t.children:
                end = walk(child, end)
            if not root:
                counter[t.label, start, end] += 1
            return end
        walk(current, 0, True)
        return counter
    a, b = collect(tree), collect(gold)
    return sum((a - b).values()) + sum((b - a).values())


class StanzaReachabilityTests(unittest.TestCase):
    def test_actual_transition_exhaustion(self):
        count = 0
        for system, text, unary in (
            ('bu', '(TOP (A (A (NN x))) (B (NN y)))', 1),
            ('bu', '(TOP (A (NN x) (NN y) (NN z)))', 0),
            ('td', '(TOP (A (B (NN x))))', 0),
            ('td', '(TOP (A (NN x) (NN y)))', 0)):
            gold = read_trees(text)[0]
            scheme = TransitionScheme.BOTTOM_UP if system == 'bu' else TransitionScheme.CANONICAL_PAIRED_TOP_DOWN
            model = SimpleModel(scheme, unary, root_labels=('TOP',))
            model.args = {'phrase_labels': ['TOP', 'A', 'B']}
            if system == 'bu':
                model.transitions = [Shift(), Reduce('TOP', 1), Reduce('TOP', 2),
                                     Reduce('A', 1), Reduce('A', 2), Reduce('B', 3)]
            else:
                model.transitions = [CanonicalNT('TOP'), CanonicalNT('A'), CanonicalNT('B'),
                                     CanonicalShift(), CanonicalReduce(), CanonicalFinish()]
                if len(gold.leaf_labels()) == 2:
                    model.transitions.remove(CanonicalNT('B'))
            oracle = ReachabilityOracle(model, gold)
            initial = model.initial_state_from_words([[(w, 'PREDICTED') for w in gold.leaf_labels()]])[0]
            memo, states = {}, {}
            def exact(state):
                # Include history length for the actual finite transition guard.
                key = (state.word_position, state.num_transitions,
                       tuple(str(x) for x in state.all_constituents(model)), state.finished(model))
                if key in memo:
                    return memo[key]
                states[key] = state
                if state.finished(model):
                    answer = loss(state.get_tree(model), gold)
                else:
                    answer = min((exact(model.bulk_apply([state], [a], fail=True)[0])
                                  for a in model.transitions if a.is_legal(state, model)), default=float('inf'))
                memo[key] = answer
                return answer
            exact(initial)
            for key, state in states.items():
                value, action = oracle.query(state)
                self.assertEqual(value, memo[key], (system, state.to_string(model)))
                if action is not None:
                    successor = model.bulk_apply([state], [action], fail=True)[0]
                    self.assertEqual(exact(successor), value)
                    # SHIFT must preserve the separately supplied XPOS.
                    if isinstance(action, (Shift, CanonicalShift)):
                        self.assertEqual(model.get_top_constituent(successor.constituents).label, 'PREDICTED')
            count += len(states)
        self.assertGreater(count, 1000)

    @unittest.skipUnless(all((DATA/l/'train.mrg').exists() for l in ('basque','german','korean')), 'Optional licensed SPMRL corpus replay')
    def test_real_corpus_reference_and_forced_errors(self):
        from stanza.models.constituency.tree_reader import read_tree_file
        rng = random.Random(1111)
        for language in ('basque', 'german', 'korean'):
            trees = read_tree_file(str(DATA / language / 'train.mrg'))[:30]
            for scheme in (TransitionScheme.BOTTOM_UP, TransitionScheme.CANONICAL_PAIRED_TOP_DOWN):
                sequences = [build_sequence(t, scheme) for t in trees]
                inventory = list(dict.fromkeys(a for seq in sequences for a in seq))
                model = SimpleModel(scheme, 10, root_labels=('TOP',))
                model.transitions = inventory
                model.args = {'phrase_labels': sorted({a.label[0] for a in inventory if hasattr(a, 'label')})}
                for tree, sequence in zip(trees[:5], sequences):
                    state = model.initial_state_from_words([[(w, 'PRED') for w in tree.leaf_labels()]])[0]
                    oracle = ReachabilityOracle(model, tree)
                    for action in sequence:
                        self.assertEqual(oracle.query(state)[0], 0)
                        state = model.bulk_apply([state], [action], fail=True)[0]
                    # Off-reference roll-in followed by repeated exact targets.
                    state = model.initial_state_from_words([[(w, 'PRED') for w in tree.leaf_labels()]])[0]
                    for _ in range(12):
                        choices = [a for a in inventory if a.is_legal(state, model)]
                        if state.finished(model) or not choices:
                            break
                        candidate = model.bulk_apply([state], [rng.choice(choices)], fail=True)[0]
                        if oracle.query(candidate)[0] != float('inf'):
                            state = candidate
                    value, _ = oracle.query(state)
                    while not state.finished(model):
                        current, action = oracle.query(state)
                        self.assertEqual(current, value)
                        state = model.bulk_apply([state], [action], fail=True)[0]
                    self.assertEqual(loss(state.get_tree(model), tree), value)


if __name__ == '__main__':
    unittest.main()
