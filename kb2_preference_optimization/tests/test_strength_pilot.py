import json
import os
from pathlib import Path
import tempfile
import unittest

from kb2_preference_optimization.conditional_strength.selection import select_pareto


class StrengthSelectionTests(unittest.TestCase):
    def test_tradeoff_retains_source_and_improved_AP_but_removes_dominated_point(self):
        def row(step, ap, precision, recall):
            return {'step': step, 'metrics': {'mAP50_95': ap, 'precision': precision, 'operating_recall': recall}}
        history = [row(0, .38, .5, .54), row(1000, .39, .52, .53), row(2000, .385, .51, .52)]
        self.assertEqual(select_pareto(history), [0, 1000])

    def test_exact_ties_do_not_invent_improvement(self):
        m = {'mAP50_95': .38, 'precision': .5, 'operating_recall': .54}
        self.assertEqual(select_pareto([{'step': 0, 'metrics': m}, {'step': 1, 'metrics': m.copy()}]), [0, 1])



if __name__ == '__main__':
    unittest.main()
