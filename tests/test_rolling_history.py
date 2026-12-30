import numpy as np
import unittest

import pandas as pd
from nfl_data_loader.workflows.transforms.events.targets import event_targets
from nfl_data_loader.workflows.transforms.events.vegas_lines import make_cover_feature

def game(season, week, home, away, home_score, away_score, spread=0, total=45):
    return {
        "season": season,
        "week": week,
        "home_team": home,
        "away_team": away,
        "home_score": home_score,
        "away_score": away_score,
        "spread_line": spread,
        "total_line": total,
    }




class TestPregame(unittest.TestCase):
    def test_cover_rolling_cannot_read_another_teams_later_game(self):
        # By team-name order, AA's week 3 comes before DD's week 1.
        # The only earlier DD game went over, so DD's week 2 rate must be 0.
        schedule = pd.DataFrame([
            game(2026, 1, "AA", "BB", 20, 10),
            game(2026, 2, "AA", "BB", 20, 10),
            game(2026, 3, "AA", "BB", 20, 10),
            game(2026, 1, "DD", "EE", 30, 26),
            game(2026, 2, "DD", "EE", 30, 26),
        ])
        targets = event_targets(schedule).merge(
            schedule[["season", "week", "home_team", "away_team", "spread_line", "total_line"]],
            on=["season", "week", "home_team", "away_team"],
        )
        _, home = make_cover_feature(targets)
        week2 = home.loc[(home.home_team == "DD") & (home.week == 2)].iloc[0]
        self.assertEqual(week2.home_rolling_under_cover, 0.0)

    def test_pending_previous_game_does_not_dilute_cover_rate(self):
        schedule = pd.DataFrame([
            game(2026, 1, "AA", "BB", 20, 10),
            game(2026, 2, "AA", "BB", np.nan, np.nan),
            game(2026, 3, "AA", "BB", np.nan, np.nan),
        ])
        targets = event_targets(schedule).merge(
            schedule[["season", "week", "home_team", "away_team", "spread_line", "total_line"]],
            on=["season", "week", "home_team", "away_team"],
        )
        _, home = make_cover_feature(targets)
        self.assertEqual(home.loc[home.week == 3, "home_rolling_under_cover"].item(), 1.0)

    def test_missing_line_and_pending_week_do_not_consume_history(self):
        schedule = pd.DataFrame([game(2026, w, 'A', 'B', 20, 10, spread=0 if w == 1 else np.nan)
                                 for w in range(1, 13)])
        keys = ['season', 'week', 'home_team', 'away_team']
        targets = event_targets(schedule).merge(schedule[keys + ['spread_line', 'total_line']], on=keys)
        _, home = make_cover_feature(targets.sample(frac=1, random_state=1))
        self.assertTrue(pd.isna(home.loc[home.week == 1, 'home_rolling_spread_cover'].item()))
        self.assertEqual(home.loc[home.week == 12, 'home_rolling_spread_cover'].item(), 1.0)
