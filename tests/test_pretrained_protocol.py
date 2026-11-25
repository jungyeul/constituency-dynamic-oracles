"""Guard shared input conditions and the explicitly requested training budget."""
from argparse import Namespace
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pretrained_common import CONFIG, ConstantSchedule
from train_pretrained_parser import commands


class PretrainedProtocol(unittest.TestCase):
    def test_same_tagged_inputs_and_nonseed_settings(self):
        assets = dict(code='de', pretrain=dict(path='vectors.pt'), parser_transformer=dict(path='transformer'))
        plans = []
        for system in ('bu', 'td'):
            args = Namespace(system=system, pos=Path('/shared'), output=Path('/parser'), device='cuda:0', smoke=False)
            train, predict = commands(args, assets)
            self.assertIn('--no_retag', train)
            self.assertEqual(train[train.index('--train_file') + 1], '/shared/train.predicted.mrg')
            self.assertEqual(train[train.index('--epochs') + 1], '10')
            self.assertEqual(train[train.index('--epoch_size') + 1], '0')
            self.assertNotIn('--no_bert_finetune', train)
            self.assertEqual(predict['test'][predict['test'].index('--eval_file') + 1], '/shared/test.predicted.mrg')
            train[train.index('--transition_scheme') + 1] = '<system>'
            plans.append(train)
        self.assertEqual(*plans)

    def test_single_seed_and_no_default_extension(self):
        self.assertEqual(CONFIG['seed'], 1111)
        self.assertEqual(CONFIG['training']['epochs'], 10)
        self.assertEqual(CONFIG['pos_training']['max_steps'], 50000)
        self.assertFalse(CONFIG['pos_training']['ten_pass_cap'])
        result = subprocess.run([sys.executable, str(ROOT / 'run.py'), '--seed', '2222', '--dry-run'], capture_output=True)
        self.assertNotEqual(result.returncode, 0)

    def test_resource_absence_is_explicit(self):
        for language in ('basque', 'hungarian', 'korean'):
            self.assertIsNone(CONFIG['language_resources'][language]['charlm'])
            self.assertTrue(CONFIG['language_resources'][language]['parser_transformer'])

    def test_learning_rates_remain_constant(self):
        schedule = ConstantSchedule()
        for score in (0, 1, 0, 0, 0):
            schedule.step(score)
        self.assertEqual(schedule.state_dict(), {})
        schedule.load_state_dict({})

    def test_r1_changes_no_parser_or_prediction_arguments(self):
        assets = dict(code='eu', pretrain=dict(path='vectors.pt'), parser_transformer=dict(path='transformer'))
        for system in ('bu', 'td'):
            plans = []
            for oracle in ('static', 'R1', 'R2', 'R3'):
                args = Namespace(system=system, oracle=oracle, pos=Path('/shared'),
                                 output=Path('/parser'), device='cuda:0', smoke=False)
                plans.append(commands(args, assets))
            self.assertEqual(plans[0], plans[1])
            self.assertEqual(plans[0], plans[2])
            self.assertEqual(plans[0], plans[3])
        self.assertEqual(CONFIG['dynamic_training']['shared_with'], ['R1', 'R2', 'R3'])
        self.assertEqual(CONFIG['dynamic_training']['teacher_forcing_passes'], 1)
        self.assertEqual(CONFIG['dynamic_training']['model_action_probability'], .5)


if __name__ == '__main__':
    unittest.main()
