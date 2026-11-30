"""Only complete, correctly scored and matched runs enter result tables."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('aggregate_oracles', ROOT / 'scripts/aggregate_oracles.py')
aggregate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aggregate)


class OracleResultTests(unittest.TestCase):
    def fixture(self, root, oracle='static', signature='shared', complete=True, scored=True):
        path = root / oracle / 'bu/basque/seed_1111'
        (path / 'scores').mkdir(parents=True)
        run = dict(status='complete' if complete else 'running',
                   settings=dict(protocol='pretrained-paired-v1', smoke=False, seed=1111,
                                 system='bu', language='basque', pos_ready_sha256=signature),
                   training=dict(epochs=10, best_epoch=8, best_dev_f1=91.))
        (path / 'run.json').write_text(json.dumps(run))
        primary = dict(scorer='EVALB_SPMRL', parameters='spmrl.prm', gold_sha256='gold',
                       score=dict(f1_percent=90., matched_brackets=9, gold_brackets=10, predicted_brackets=10, sentences=1))
        if scored:
            (path / 'scores/evalb_spmrl.json').write_text(json.dumps(primary))
        return path

    def test_incomplete_or_unscored_runs_stay_pending(self):
        for complete, scored in [(False, True), (True, False)]:
            with tempfile.TemporaryDirectory() as directory, patch.object(aggregate, 'LANGUAGES', ('basque',)):
                root = Path(directory)
                self.fixture(root, complete=complete, scored=scored)
                self.assertTrue(all(r['status'] == 'pending' for r in aggregate.collect(root)['results']))

    def test_completed_scores_keep_unrounded_totals(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(aggregate, 'LANGUAGES', ('basque',)):
            root = Path(directory)
            self.fixture(root)
            result = aggregate.collect(root)
            first = result['results'][0]
            self.assertEqual(first['test']['evalb_spmrl']['matched_brackets'], 9)
            self.assertIn('90.00', aggregate.table(result))
            self.assertIn('—', aggregate.table(result))

    def test_different_shared_pos_or_inconsistent_f1_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(aggregate, 'LANGUAGES', ('basque',)):
            root = Path(directory)
            self.fixture(root)
            self.fixture(root, oracle='R1', signature='different')
            with self.assertRaisesRegex(ValueError, 'different shared POS'):
                aggregate.collect(root)
        with tempfile.TemporaryDirectory() as directory, patch.object(aggregate, 'LANGUAGES', ('basque',)):
            root = Path(directory)
            path = self.fixture(root) / 'scores/evalb_spmrl.json'
            record = json.loads(path.read_text())
            record['score']['f1_percent'] = 91.
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'bracket totals'):
                aggregate.collect(root)


if __name__ == '__main__':
    unittest.main()
