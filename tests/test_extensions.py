"""Extension pass accounting, carried development patience, and queue sequencing."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.extension_training import DevelopmentMonitor, TrainingFinished, read_history, stop_reason


def checkpoint(completed=10,best=4):
    return dict(epochs_trained=completed,best_epoch=best,best_f1=80.0,
        optimizer_state_dict={'state':1},scheduler_state_dict={'last_epoch':completed})


def history(completed=10,best=4):
    return [dict(epoch=i,dev_f1=80.0 if i==best else 79.0) for i in range(1,completed+1)]


class ExtensionTests(unittest.TestCase):
    def test_reproduction_command_uses_the_total_budget_and_saved_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=root/'data';data.mkdir();(data/'train.mrg').write_text('(TOP (NN word))\n')
            output=root/'extension'
            result=subprocess.run([sys.executable,str(ROOT/'scripts/extend_spmrl.py'),
                '--system','td','--language','basque','--data',str(data),'--baseline',str(root/'baseline'),
                '--baseline-log',str(root/'baseline.log'),'--output',str(output),'--dry-run'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            plan=json.loads(result.stdout);self.assertEqual(plan['total_pass_cap'],200);self.assertEqual(plan['patience'],20)
            self.assertEqual(plan['train'][plan['train'].index('--epochs')+1],'200')
            self.assertEqual(plan['train'][plan['train'].index('--epoch_size')+1],'0')
            self.assertFalse(output.exists())

    def test_a_stopped_checkpoint_runs_no_additional_passes_on_retry(self):
        from stanza.models.constituency import parser_training
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);saved=checkpoint(24,4);saved['extension_history']=history(24,4)
            monitor=DevelopmentMonitor(saved,[],root/'checkpoint.pt',root/'history.json')
            trainer=object()
            with patch.object(parser_training,'iterate_training') as original:
                monitor.install()
                try:
                    self.assertIs(parser_training.iterate_training({},trainer),trainer)
                    original.assert_not_called()
                finally:
                    monitor.uninstall()

    def test_early_stop_returns_the_trainer_for_native_final_processing(self):
        from stanza.models.constituency import parser_training
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);monitor=DevelopmentMonitor(checkpoint(),history(),root/'checkpoint.pt',root/'history.json')
            trainer=object()
            with patch.object(parser_training,'iterate_training',side_effect=TrainingFinished('development_patience',trainer)):
                monitor.install()
                try:
                    self.assertIs(parser_training.iterate_training(),trainer)
                finally:
                    monitor.uninstall()

    def test_cap_is_total_passes_and_patience_includes_initial_training(self):
        self.assertIsNone(stop_reason(199,190,200,20))
        self.assertEqual(stop_reason(200,199,200,20),'total_pass_cap')
        self.assertIsNone(stop_reason(23,4,200,20))
        self.assertEqual(stop_reason(24,4,200,20),'development_patience')

    def test_saved_history_does_not_reset_patience(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);saved=checkpoint(24,4);saved['extension_history']=history(24,4)
            monitor=DevelopmentMonitor(saved,[],root/'checkpoint.pt',root/'history.json')
            self.assertEqual(monitor.reason,'development_patience')
            self.assertEqual(json.loads((root/'history.json').read_text())['consecutive_nonimproving_passes'],20)

    def test_initial_best_comes_from_saved_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);saved=checkpoint();saved['best_f1']=80.0000004
            monitor=DevelopmentMonitor(saved,history(),root/'checkpoint.pt',root/'history.json')
            self.assertEqual(monitor.best_epoch,4)
            self.assertEqual(monitor.best_f1,80.0000004)
            self.assertEqual(monitor.completed-monitor.best_epoch,6)
            monitor.observe(11,80.0000004)
            self.assertEqual(monitor.best_epoch,4)  # Equal scores do not reset the native strict-improvement rule.

    def test_missing_training_state_or_history_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with self.assertRaises(ValueError):
                DevelopmentMonitor(checkpoint(),history()[:-1],root/'checkpoint.pt',root/'history.json')
            saved=checkpoint();saved.pop('optimizer_state_dict')
            with self.assertRaises(ValueError):
                DevelopmentMonitor(saved,history(),root/'checkpoint.pt',root/'history.json')

    def test_log_reader_uses_parser_f1_and_latest_resumed_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'attempt1.log';b=root/'attempt2.log'
            a.write_text('Dev score: 100.00 tokenizer\n  Dev score      (    1): 72.123456\n')
            b.write_text('  Dev score      (    2): 73.000001\n')
            self.assertEqual([r['dev_f1'] for r in read_history([a,b],2)],[72.123456,73.000001])
            with self.assertRaises(ValueError):read_history([a],2)



if __name__=='__main__':unittest.main()
