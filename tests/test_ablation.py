import unittest
from maritime.experiments.ablation import promotion,ARMS,PAIRS

class AblationTests(unittest.TestCase):
    def test_pairs_change_one_factor(self):
        for a,b in PAIRS.values():
            self.assertEqual(sum(ARMS[a][k]!=ARMS[b][k] for k in ARMS[a]),1)
    def test_gated_never_forces_unready_promotion(self):
        failed=[(False,False,False)]*100
        for stage in range(4):
            self.assertIsNone(promotion(stage,1000000,failed,True))
            self.assertEqual(promotion(stage,1000000,failed,False),'residence_deadline')
    def test_readiness_has_same_thresholds(self):
        ready=[(True,False,False)]*75+[(False,False,False)]*25
        for gated in [False,True]:
            self.assertIsNone(promotion(0,100,ready,gated))
            self.assertEqual(promotion(0,16384,ready,gated),'readiness')
            self.assertIsNone(promotion(4,1000000,ready,gated))
    def test_sample_minimum_and_safety_gate(self):
        self.assertIsNone(promotion(0,16384,[(True,False,False)]*59,True))
        self.assertIsNone(promotion(0,16384,[(True,False,True)]*100,True))
        self.assertIsNone(promotion(0,16384,[(True,True,False)]*100,True))
