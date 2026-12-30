import unittest

import pandas as pd
from nfl_data_loader.utils.formatters.general import df_rename_exavg


class TestPregame(unittest.TestCase):
    def test_exavg_matches_feature_names_regardless_of_column_order(self):
        frame = pd.DataFrame({
            "home_points": [24.0], "home_plays": [62.0],
            "away_plays": [68.0], "away_points": [20.0],
        })
        actual = df_rename_exavg(frame, "home_", "away_").iloc[0].to_dict()
        self.assertEqual(actual, {"exavg_points": 22.0, "exavg_plays": 65.0})

    def test_pair_offense_with_opposing_defense_and_preserve_nulls(self):
        frame = pd.DataFrame({'pass_offense': [24., 0., None], 'pass_defense': [20., 20., 20.]})
        result = df_rename_exavg(frame, '_offense', '_defense')
        self.assertEqual(result.exavg_pass.iloc[:2].tolist(), [22., 10.])
        self.assertTrue(pd.isna(result.exavg_pass.iloc[2]))

    def test_missing_or_duplicate_partner_is_rejected(self):
        for columns in [['home_points', 'away_plays'], ['home_points', 'away_points', 'away_points']]:
            with self.assertRaises(ValueError):
                df_rename_exavg(pd.DataFrame(columns=columns), 'home_', 'away_')
