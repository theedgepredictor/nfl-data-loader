import unittest

import pandas as pd
from nfl_data_loader.workflows.transforms.general.averages import dynamic_window_all_attrs


class TestPregame(unittest.TestCase):
    def test_vectorized_season_average_excludes_previous_season_after_week_one(self):
        rows = pd.DataFrame({
            "player_id": ["p", "p", "p", "p"],
            "season": [2025, 2026, 2026, 2026],
            "week": [18, 1, 2, 3],
            "yards": [80.0, 20.0, 40.0, 200.0],
        })
        actual = dynamic_window_all_attrs(rows, ["yards"], mode="season_avg").yards.tolist()
        self.assertEqual(actual[1:], [80.0, 20.0, 30.0])

    def test_trade_bye_null_and_order_leave_prior_values_unchanged(self):
        rows = pd.DataFrame({'player_id': ['p'] * 5 + ['q'], 'team': ['A', 'A', 'B', 'B', 'B', 'B'],
                             'season': [2025, 2026, 2026, 2026, 2026, 2026], 'week': [18, 1, 3, 4, 6, 2],
                             'yards': [80, 20, None, 40, 300, 999]})
        shuffled = rows.sample(frac=1, random_state=5)
        for mode, last in [('season_avg', 30), ('season_total', 60)]:
            out = dynamic_window_all_attrs(shuffled, ['yards'], mode=mode)
            self.assertEqual(out.loc[('p', 2026, 6), 'yards'], last)
            self.assertEqual(out.loc[('p', 2026, 4), 'yards'], 20)
        career = dynamic_window_all_attrs(rows, ['yards'], mode='career_avg')
        self.assertEqual(career.loc[('p', 2026, 4), 'yards'], 50)
