"""CPU learner test: actual model predictions trigger R3 reference updates."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/stanza'), str(ROOT / 'support/spmrl')]
from test_repair_stanza import fixture, TD_TREE
from stanza.models.constituency.parse_transitions import Reduce
from stanza.models.constituency.canonical_top_down import CanonicalNT
from stanza.models.constituency.transition_sequence import build_sequence
from oracles.training import make_batch_step


class RepairLearningTests(unittest.TestCase):
    def test_both_models_predict_before_repair_and_receive_mean_ce_gradients(self):
        import torch
        for system in ('bu', 'td'):
            wrong = Reduce('X', 1) if system == 'bu' else CanonicalNT('X')
            extras = [wrong, Reduce('X', 2)] if system == 'bu' else [wrong]
            model, gold, _, _ = fixture(system, TD_TREE, extras)
            gold = gold.replace_tags([f'PRED_{i}' for i in range(len(gold.leaf_labels()))])
            initial = torch.zeros(len(model.transitions))
            initial[model.transitions.index(wrong)] = 4.
            model.weights = torch.nn.Parameter(initial)
            model.prediction_calls = 0
            def predict(self, states, is_legal=False):
                self.prediction_calls += 1
                logits = self.weights.unsqueeze(0).expand(len(states), -1)
                indices = logits.argmax(dim=1)
                return logits, [self.transitions[i] for i in indices.tolist()], logits.max(dim=1).values
            model.predict = MethodType(predict, model)
            row = SimpleNamespace(tree=gold, preterminals=list(gold.yield_preterminals()),
                                  gold_sequence=build_sequence(gold, model.transition_scheme))
            targets = {action: torch.tensor([i]) for i, action in enumerate(model.transitions)}
            with TemporaryDirectory() as folder:
                path = Path(folder) / 'queries.jsonl'
                batch = make_batch_step(dict(teacher_forcing_passes=0, model_action_probability=1.),
                                        path, oracle_name='R3')
                stats = batch(1, 0, model, [row], targets, lambda x: x,
                              lambda logits, target: torch.nn.functional.cross_entropy(logits, target),
                              None, {})
                report = json.loads(path.read_text())
            self.assertGreater(model.prediction_calls, 0)
            self.assertGreater(report['repair_deviations'], 0)
            self.assertGreater(report['oracle_queries'], 0)
            self.assertEqual(report['completed'], 1)
            self.assertEqual(stats.nans, 0)
            self.assertTrue(torch.isfinite(model.weights.grad).all())
            self.assertGreater(float(model.weights.grad.abs().sum()), 0)
            self.assertEqual(report['repair_local_successes'] + report['repair_fallback_completions'],
                             report['repair_deviations'])


if __name__ == '__main__':
    unittest.main()
