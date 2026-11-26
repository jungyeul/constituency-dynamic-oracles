"""Regression checks for the shared SPMRL BU/TD condition and TD POS actions."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/stanza'))
sys.path.insert(0, str(ROOT / 'support/spmrl'))
sys.path.insert(0, str(ROOT))
from scripts.spmrl_static import commands, CONFIG
from stanza.models.constituency_parser import parse_args
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import TransitionScheme, Transition
from stanza.models.constituency.canonical_top_down import (
    CanonicalNT, CanonicalShift, CanonicalReduce, CanonicalFinish, max_open_nodes, transition_limit,
)


class AlignmentTests(unittest.TestCase):
    def test_resolved_configuration_matches_bu_reference(self):
        reference = json.loads((ROOT / 'configs/spmrl2027-reference.json').read_text())['resolved_parser_arguments']
        for system in ('td', 'bu'):
            args = SimpleNamespace(system=system, language='basque', data=ROOT / 'data/spmrl/basque',
                                   output=Path('/tmp/alignment-check'), device='cpu', epochs=10)
            train, _ = commands(args)
            native = parse_args(train)
            for key, expected in reference.items():
                actual = native[key]
                if not isinstance(actual, (str, int, float, bool, list, dict, type(None))):
                    actual = str(actual)
                self.assertEqual(actual, expected, (system, key))

    def test_neural_and_bu_action_sources_match_frozen_reference(self):
        reference = json.loads((ROOT / 'configs/spmrl2027-reference.json').read_text())
        for name, expected in reference['unchanged_neural_source_sha256'].items():
            file = ROOT / 'vendor/stanza/stanza' / name
            source = file.read_bytes()
            if name == 'models/constituency/trainer.py':
                # Correct an uninitialized variable only in the PEFT branch;
                # the archived non-pretrained baseline never enters it.
                fixed = b'build_peft_wrapper(bert_model, args, tlogger, adapter_name=peft_name)'
                self.assertEqual(source.count(fixed), 1)
                source = source.replace(fixed, b'build_peft_wrapper(bert_model, temp_args, tlogger, adapter_name=peft_name)')
            if name == 'models/constituency/lstm_model.py':
                # An explicit dtype permits exceptional FP64 decoder replay;
                # FP32 allocation and all model equations remain unchanged.
                fixed = b'out = torch.zeros(len(children_lists), self.hidden_size, device=flat_hx.device, dtype=flat_hx.dtype)'
                self.assertEqual(source.count(fixed), 1)
                source = source.replace(fixed, b'out = torch.zeros(len(children_lists), self.hidden_size, device=flat_hx.device)')
            self.assertEqual(hashlib.sha256(source).hexdigest(), expected, name)

    def test_td_stays_completable_at_open_limit(self):
        model = SimpleModel(TransitionScheme.CANONICAL_TOP_DOWN, 1, False, ('TOP',))
        model.tags = ['NN']
        model.args = {'phrase_labels': ['TOP', 'S']}
        state = model.initial_state_from_words([[('robot', 'IGNORED_INPUT_POS')]])[0]
        def execute(action):
            nonlocal state
            self.assertTrue(action.is_legal(state, model), repr(action))
            state = model.bulk_apply([state], [action])[0]
        execute(CanonicalNT('TOP'))
        limit = (state.sentence_length + 1) * (model.unary_limit + 2)
        while state.num_opens < limit:
            execute(CanonicalNT('S'))
        self.assertFalse(CanonicalNT('S').is_legal(state, model))
        execute(CanonicalNT('NN'))
        self.assertFalse(CanonicalNT('S').is_legal(state, model))
        execute(CanonicalShift())
        while state.num_opens:
            execute(CanonicalReduce())
        execute(CanonicalFinish())
        self.assertTrue(state.finished(model))
        self.assertEqual(next(state.get_tree(model).yield_preterminals()).label, 'NN')

    def test_action_serialization(self):
        for action in [CanonicalNT('NN'), CanonicalShift(), CanonicalReduce(), CanonicalFinish()]:
            self.assertEqual(Transition.from_repr(repr(action)), action)

    def test_td_step_budget_covers_legal_open_depth_at_each_word(self):
        model = SimpleModel(TransitionScheme.CANONICAL_TOP_DOWN, 1, False, ('TOP',))
        model.tags = ['NN']
        model.args = {'phrase_labels': ['TOP', 'S']}
        state = model.initial_state_from_words([[('robot', '_'), ('sees', '_'), ('birds', '_')]])[0]
        def execute(action):
            nonlocal state
            self.assertTrue(action.is_legal(state, model), repr(action))
            state = model.bulk_apply([state], [action])[0]
        execute(CanonicalNT('TOP'))
        for _ in range(state.sentence_length):
            while state.num_opens < max_open_nodes(state.sentence_length, model.unary_limit) - 1:
                execute(CanonicalNT('S'))
            execute(CanonicalNT('NN'))
            execute(CanonicalShift())
            execute(CanonicalReduce())
            while state.num_opens > 1:
                execute(CanonicalReduce())
        execute(CanonicalReduce())
        execute(CanonicalFinish())
        self.assertTrue(state.finished(model))
        self.assertLessEqual(state.num_transitions, transition_limit(state.sentence_length, model.unary_limit))

    def test_full_only_scope_and_seed(self):
        self.assertEqual(CONFIG['active_dataset_family'], 'spmrl')
        self.assertEqual(CONFIG['spmrl']['experiment_regimes'], ['full'])
        self.assertEqual(CONFIG['seed'], 1111)
        self.assertEqual(CONFIG['default_systems'], ['td'])


if __name__ == '__main__':
    unittest.main()
