"""R3 legal continuation, immutable prefix and coverage checks on real transitions."""
from collections import Counter
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/stanza'), str(ROOT / 'support/spmrl')]
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import TransitionScheme, Shift, Reduce
from stanza.models.constituency.canonical_top_down import CanonicalNT as NT, CanonicalShift as TDShift, CanonicalReduce as Close, CanonicalFinish as Finish
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.tree_reader import read_trees
from oracles.repair import RepairOracle, InvalidRepair
from oracles.reachability import ReachabilityOracle
from oracles.structure import tree_loss


def fixture(system, text, extras=(), unary=4):
    tree = read_trees(text)[0]
    scheme = TransitionScheme.BOTTOM_UP if system == 'bu' else TransitionScheme.CANONICAL_PAIRED_TOP_DOWN
    model = SimpleModel(scheme, unary_limit=unary, root_labels=('TOP',))
    model.transitions = list(dict.fromkeys([*build_sequence(tree, scheme), *extras]))
    labels = {a.label[0] for a in model.transitions if hasattr(a, 'label')}
    model.args = {'phrase_labels': sorted(labels)}
    supplied = [(w, f'PRED_{i}') for i, w in enumerate(tree.leaf_labels())]
    state = model.initial_state_from_words([supplied])[0]
    return model, tree, state, RepairOracle(model, tree)


def advance(model, state, oracle, count):
    for _ in range(count):
        _, action = oracle.query(state)
        after = model.bulk_apply([state], [action], fail=True)[0]
        oracle.observe(state, action, after)
        state = after
    return state


TD_TREE = '(TOP (S (NP (NN a) (NN b)) (VP (VB c))))'


class RepairTests(unittest.TestCase):
    def check_case(self, system, text, prefix, action, extras=(), unary=4):
        model, gold, state, oracle = fixture(system, text, [*extras, action], unary)
        state = advance(model, state, oracle, prefix)
        history = tuple(state.all_transitions(model))
        plan = oracle.plan
        proposed = oracle.preview(state, action)
        explicit = oracle.repair(state, action, plan)
        self.assertEqual(explicit.continuation, proposed.continuation)
        self.assertEqual(explicit.loss, proposed.loss)
        self.assertEqual(oracle.plan, plan)
        self.assertEqual(tuple(state.all_transitions(model)), history)
        after = model.bulk_apply([state], [action], fail=True)[0]
        observed = oracle.observe(state, action, after)
        self.assertEqual(observed.rule, proposed.rule)
        self.assertEqual(observed.continuation, proposed.continuation)
        prefix_counts = oracle.structural(after)['built']
        current = after
        while not current.finished(model):
            loss, target = oracle.query(current)
            self.assertEqual(loss, proposed.loss)
            next_state = model.bulk_apply([current], [target], fail=True)[0]
            oracle.observe(current, target, next_state)
            current = next_state
        tree = current.get_tree(model)
        self.assertEqual(tree, proposed.tree)
        self.assertEqual(tree_loss(tree, oracle.raw_gold, model.root_labels), proposed.loss)
        self.assertEqual(tree.leaf_labels(), gold.leaf_labels())
        self.assertEqual([pt.label for pt in tree.yield_preterminals()], [f'PRED_{i}' for i in range(oracle.n)])
        final_counts = Counter(oracle.tree_info(tree)[2])
        self.assertFalse(prefix_counts - final_counts)
        self.assertEqual(oracle.query(current)[1], None)
        return proposed

    def test_td_error_pairs(self):
        cases = [
            (1, NT('X'), 'TD_RETAIN_GOLD_UNDER_EXTRA_OPEN', 1),
            (2, TDShift(), 'TD_SHIFT_PAST_MISSED_OPENS', 1),
            (4, Close(), 'TD_CLOSE_EARLY', 2),
            (3, NT('X'), 'TD_EXTRA_OPEN_ONE_CHILD', 1),
            (5, TDShift(), 'TD_CLOSE_AFTER_LATE_SHIFT', 3),
            (5, NT('VP'), 'TD_DELAY_CLOSE_MATCH_NEXT_OPEN', 2),
            (5, NT('X'), 'TD_DELAY_CLOSE_AROUND_NEXT_CHILD', 3),
        ]
        for prefix, action, rule, loss in cases:
            result = self.check_case('td', TD_TREE, prefix, action)
            self.assertEqual(result.rule, rule)
            self.assertEqual(result.loss, loss)
            self.assertFalse(result.fallback)

    def test_td_equal_span_unary_rotation_and_nested_skip(self):
        r = self.check_case('td', '(TOP (A (B (NN a))))', 1, NT('B'))
        self.assertEqual((r.rule, r.loss), ('TD_ROTATE_EQUAL_SPAN_UNARY', 0))
        r = self.check_case('td', '(TOP (S (A (NN a)) (VB b)))', 1, NT('A'))
        self.assertEqual((r.rule, r.loss), ('TD_SKIP_NESTED_OPENS', 1))

    def test_td_guarded_candidates_and_explicit_fallback(self):
        r = self.check_case('td', '(TOP (A (B (C (D (NN a))))))', 4, NT('X'), unary=0)
        self.assertEqual(r.rule, 'TD_REPLACE_OPEN_LABEL')
        self.assertTrue(r.rejected)
        r = self.check_case('td', '(TOP (A (B (C (D (E (NN a)) (Y (NN b)))))))',
                            7, NT('X'), unary=0)
        self.assertTrue(r.fallback)
        self.assertEqual(r.rule, 'TD_STRUCTURAL_FALLBACK')

    def test_bu_label_arity_and_shift_repairs(self):
        r = self.check_case('bu', TD_TREE, 2, Reduce('X', 2), [Reduce('NP', 1)])
        self.assertEqual((r.rule, r.loss), ('BU_REPAIR_LABEL', 1))
        r = self.check_case('bu', TD_TREE, 2, Reduce('NP', 1))
        self.assertEqual((r.rule, r.loss), ('BU_RECOUNT_ARITY', 1))
        r = self.check_case('bu', '(TOP (S (NN a) (NP (NN b) (NN c))))', 3,
                            Reduce('NP', 3), [Reduce('S', 1)])
        self.assertEqual((r.rule, r.loss), ('BU_RECOUNT_ARITY', 2))
        self.assertEqual(r.edits['deleted_swallowed_boundary'], 1)
        r = self.check_case('bu', '(TOP (S (NP (NN a) (NN b)) (VB c)))', 2,
                            Shift(), [Reduce('S', 3)])
        self.assertEqual((r.rule, r.loss), ('BU_SHIFT_PAST_PENDING_REDUCTIONS', 1))
        self.assertEqual(r.edits['recounted_reduction_arity'], 1)

    def test_bu_extra_reductions_and_consumed_future_node(self):
        r = self.check_case('bu', '(TOP (S (NN a) (NN b) (VB c)))', 2,
                            Reduce('X', 2), [Reduce('S', 2)])
        self.assertEqual((r.rule, r.loss), ('BU_EARLY_REDUCE', 1))
        r = self.check_case('bu', '(TOP (S (NN a) (NN b)))', 1, Reduce('X', 1))
        self.assertEqual((r.rule, r.loss), ('BU_EXTRA_UNARY', 1))
        r = self.check_case('bu', '(TOP (S (NN a) (NP (NN b) (NN c))))', 3, Reduce('S', 3))
        self.assertEqual(r.loss, 1)
        self.assertEqual(r.edits['consumed_matching_reduction'], 1)
        r = self.check_case('bu', '(TOP (A (B (NN a))))', 1, Reduce('A', 1))
        self.assertEqual(r.loss, 0)

    def test_bu_inventory_fallback_is_valid_but_can_be_suboptimal(self):
        text = '(TOP (Z (NN a) (NN b) (NN c) (NN d)))'
        model, gold, state, oracle = fixture('bu', text, [Reduce('A', 2), Reduce('Z', 2)])
        state = advance(model, state, oracle, 4)
        result = oracle.preview(state, Reduce('A', 2))
        child = model.bulk_apply([state], [Reduce('A', 2)], fail=True)[0]
        optimal = ReachabilityOracle(model, gold).query(child)[0]
        self.assertTrue(result.fallback)
        self.assertEqual((result.loss, optimal), (4, 2))

    def test_terminal_truncation_and_incompletable_decisions(self):
        model, _, state, oracle = fixture('bu', '(TOP (Z (NN a) (NN b)))')
        state = advance(model, state, oracle, 3)
        # Original plan now wants ROOT, so use a root before the phrase instead.
        model, _, state, oracle = fixture('bu', '(TOP (Z (NN a) (NN b)))', [Reduce('TOP', 2)])
        state = advance(model, state, oracle, 2)
        self.assertEqual(oracle.preview(state, Reduce('TOP', 2)).rule, 'TERMINAL_TRUNCATION')
        model, _, state, oracle = fixture('bu', '(TOP (Z (NN a) (NN b) (NN c) (NN d)))', [Reduce('A', 3)])
        state = advance(model, state, oracle, 3)
        self.assertTrue(Reduce('A', 3).is_legal(state, model))
        with self.assertRaises(InvalidRepair):
            oracle.preview(state, Reduce('A', 3))

    def test_no_r1_or_r2_fallback_and_arbitrary_prefix_queries(self):
        model, gold, state, oracle = fixture('td', TD_TREE, [NT('X')])
        state = advance(model, state, oracle, 3)
        action = NT('X')
        after = model.bulk_apply([state], [action], fail=True)[0]
        with patch('oracles.reachability.Problem.query', side_effect=AssertionError('R1 called')), \
             patch('oracles.rollout.bounded_rollout', side_effect=AssertionError('R2 called')):
            result = oracle.observe(state, action, after)
            rebuilt = RepairOracle(model, gold)
            self.assertEqual(rebuilt.query(after), oracle.query(after))
            self.assertEqual(rebuilt.plan, result.continuation)

    def test_all_viable_legal_deviations_and_repeated_errors(self):
        rng = random.Random(1111)
        for system in ('bu', 'td'):
            extras = [Reduce('X', 1), Reduce('X', 2), Reduce('S', 3)] if system == 'bu' else [NT('X')]
            for _ in range(8):
                model, _, state, oracle = fixture(system, TD_TREE, extras)
                for step in range(300):
                    if state.finished(model):
                        break
                    _, target = oracle.query(state)
                    viable = [a for i, a in enumerate(model.transitions)
                              if a.is_legal(state, model) and oracle.guard.allows(state, i)]
                    for action in viable:
                        result = oracle.preview(state, action)
                        self.assertIsNotNone(result.tree)
                    # Mix genuine deviations with following the repaired reference.
                    action = rng.choice(viable) if rng.random() < .4 else target
                    after = model.bulk_apply([state], [action], fail=True)[0]
                    oracle.observe(state, action, after)
                    state = after
                self.assertTrue(state.finished(model))


if __name__ == '__main__':
    unittest.main()
