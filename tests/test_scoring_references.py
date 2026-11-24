"""Verify reference provenance for both archived and pretrained parser runs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_runs import digest, reference_test_hash


class ReferenceProvenanceTests(unittest.TestCase):
    def test_legacy_reference_is_preserved(self):
        expected = 'a' * 64
        self.assertEqual(reference_test_hash({'data': {'test': expected}}, Path('/unused'), 'basque'), expected)

    def write_upstream(self, root, **overrides):
        path = root / 'shared_pos/basque/1111/ready.json'
        path.parent.mkdir(parents=True)
        upstream = dict(language='basque', seed=1111, smoke=False, data={'test': 'b' * 64})
        upstream.update(overrides)
        path.write_text(json.dumps(dict(status='complete', settings=upstream)))
        settings = dict(protocol='pretrained-paired-v1', language='basque', pos_ready_sha256=digest(path))
        return path, settings

    def test_pretrained_reference_comes_from_linked_pos_training_data(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _, settings = self.write_upstream(root)
            self.assertEqual(reference_test_hash(settings, root, 'basque'), 'b' * 64)

    def test_changed_upstream_record_is_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path, settings = self.write_upstream(root)
            path.write_text(path.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                reference_test_hash(settings, root, 'basque')

    def test_diagnostic_or_wrong_language_upstream_is_rejected(self):
        for overrides in ({'smoke': True}, {'language': 'french'}, {'seed': 2222}):
            with self.subTest(overrides=overrides), TemporaryDirectory() as folder:
                root = Path(folder)
                _, settings = self.write_upstream(root, **overrides)
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    reference_test_hash(settings, root, 'basque')


if __name__ == '__main__':
    unittest.main()
