"""Review diagnostics report zero-count categories explicitly."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/stanza'), str(ROOT / 'support/spmrl'), str(ROOT / 'notebooks')]
from repair_review_utils import synthetic_coverage


class RepairReviewTests(unittest.TestCase):
    def test_synthetic_coverage_includes_zero_fallbacks(self):
        for row in synthetic_coverage(paths=2):
            self.assertEqual(row['local_repair'] + row['fallback'], row['viable_deviation_probes'])
            self.assertEqual(row['completion_coverage'], 1.)


if __name__ == '__main__':
    unittest.main()
