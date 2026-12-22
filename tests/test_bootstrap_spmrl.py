"""Independent checks of pairing, corpus aggregation, tails and correction."""
import itertools
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"analysis"))
import unittest

import numpy as np

from bootstrap_spmrl import (bootstrap_f1, centered_test, corpus_f1,
                            f1_for_indices, holm_adjust, parse_evalb)


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.m = np.array([[1, 0], [8, 9]], dtype=np.int64)
        self.g = np.array([2, 10], dtype=np.int64)
        self.p = np.array([[3, 2], [10, 12]], dtype=np.int64)

    def test_exact_enumeration_is_paired_corpus_f1(self):
        draws = np.array(list(itertools.product(range(2), repeat=2)))
        got = f1_for_indices(self.m, self.g, self.p, draws)
        for i, ids in enumerate(draws):
            for model in range(2):
                m = sum(int(self.m[s, model]) for s in ids)
                g = sum(int(self.g[s]) for s in ids)
                p = sum(int(self.p[s, model]) for s in ids)
                self.assertAlmostEqual(got[i, model], 200 * m / (g + p))
        # A sentence mean would be 60; the corpus score is 72.
        self.assertAlmostEqual(got[1, 0], 72)
        sentence_mean = np.mean(200 * self.m[:, 0] / (self.g + self.p[:, 0]))
        self.assertNotAlmostEqual(got[1, 0], sentence_mean)
        self.assertTrue(np.allclose(got[:, 1] - got[:, 0], -(got[:, 0] - got[:, 1])))

    def test_rng_reproducibility_and_batch_independence(self):
        kw = dict(replicates=1001, seed=1111, language_index=3)
        a = bootstrap_f1(self.m, self.g, self.p, batch_size=13, **kw)
        b = bootstrap_f1(self.m, self.g, self.p, batch_size=128, **kw)
        np.testing.assert_array_equal(a, b)
        # Identical models must produce zero paired difference in every draw.
        dup_m = np.repeat(self.m[:, :1], 2, axis=1)
        dup_p = np.repeat(self.p[:, :1], 2, axis=1)
        dup = bootstrap_f1(dup_m, self.g, dup_p, batch_size=17, **kw)
        np.testing.assert_array_equal(dup[:, 0], dup[:, 1])

    def test_centered_two_sided_tails(self):
        self.assertEqual(centered_test(1, np.array([0, 1, 2]))['p_bootstrap'], .75)
        self.assertEqual(centered_test(-1, np.array([0, -1, -2]))['p_bootstrap'], .75)
        self.assertEqual(centered_test(0, np.array([-1, 0, 1]))['p_bootstrap'], 1)
        self.assertEqual(centered_test(5, np.array([4, 5, 6]))['p_bootstrap'], .25)

    def test_holm_step_down_and_ties(self):
        np.testing.assert_allclose(holm_adjust([.01, .04, .03]), [.03, .06, .06])
        np.testing.assert_allclose(holm_adjust([.01, .01, 1]), [.03, .03, 1])

    def test_scorer_counts_and_failure_detection(self):
        text = (' 1 4 0 50.00 33.33 1 2 3 0 4 4 100.00\n'
                ' 2 12 0 80.00 80.00 8 10 10 0 12 12 100.00\n'
                'Bracketing FMeasure = 72.00\n')
        a = parse_evalb(text, 2)
        np.testing.assert_array_equal(a[:, 2:], [[1, 2, 3], [8, 10, 10]])
        for bad in (text.replace('1 4 0', '1 4 1'), text.replace('2 12 0', '3 12 0'),
                    text.replace('72.00', '73.00')):
            with self.assertRaises(ValueError):
                parse_evalb(bad, 2)

    def test_undefined_f1_rejected(self):
        with self.assertRaises(ValueError):
            corpus_f1(0, 0, 0)


if __name__ == '__main__':
    unittest.main()
