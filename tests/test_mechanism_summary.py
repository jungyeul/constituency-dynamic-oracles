import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"analysis/mechanisms"))

from summarize_audit import summaries,timing_summary


class AnalysisTests(unittest.TestCase):
    def test_sentence_pairs_remain_clustered(self):
        rows=[]
        for oracle in ('R1','R2','R3'):
            for sentence in range(50):
                for position in range(2):
                    regret=2 if oracle=='R2' and position==0 else 0
                    rows.append(dict(language='basque',parser='BU',oracle=oracle,sentence=sentence,
                        position=position,positive_regret=regret>0,action_regret=regret,
                        continuation_gap=4 if oracle=='R2' and position==1 else 0,
                        all_optimal_roots_pruned=False,
                        search=dict(tail_rollouts=1,terminal_rollouts=4)))
        a=next(x for x in summaries(rows,'BU',('basque',)) if x['oracle']=='R2')
        # Every sentence contains one bad and one good action. A bootstrap
        # over individual configurations would spuriously vary these CIs.
        self.assertEqual(a['positive_regret_percent'],50)
        self.assertEqual(a['positive_ci_low'],50)
        self.assertEqual(a['positive_ci_high'],50)
        self.assertEqual(a['mean_action_regret'],1)
        self.assertEqual(a['regret_ci_low'],1)
        self.assertEqual(a['regret_ci_high'],1)
        self.assertEqual(a['mean_continuation_gap'],2)

    def test_timing_uses_sum_of_decisions_then_median_of_trials(self):
        rows=[]
        for repeat in range(5):
            for state in range(12):
                cost=.01*(repeat+1)
                rows.append(dict(language='basque',parser='BU',oracle='R1',repeat=repeat,
                    state_id=str(state),decisions=5 if state<6 else 15,oracle_seconds=cost,
                    common_seconds=.1,total_forward_seconds=.1+cost))
        a=timing_summary(rows,'BU','R1',('basque',))
        self.assertAlmostEqual(a['oracle_ms_per_decision'],3)
        self.assertAlmostEqual(a['forward_ms_per_decision'],13)
        self.assertAlmostEqual(a['median_event_ms'],30)
        self.assertAlmostEqual(a['p95_event_ms'],30)


if __name__=='__main__':unittest.main()
