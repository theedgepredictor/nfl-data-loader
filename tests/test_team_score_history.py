import pandas as pd
import pytest

from nfl_data_loader.workflows.transforms.events.score import make_score_feature
from nfl_data_loader.workflows.transforms.general.averages import dynamic_window_rolling_average


def test_schedule_finals_feed_score_history_without_partial_outcomes():
    games = pd.DataFrame(
        [
            (2026, 4, "SEA", "SF", 20, 17),
            (2026, 2, "SEA", "DEN", 70, None),
            (2026, 1, "SEA", "LA", 13, 10),
            (2026, 3, "ARI", "SEA", 6, 9),
        ],
        columns=["season", "week", "home_team", "away_team", "home_score", "away_score"],
    )
    history = make_score_feature(games).query("team == 'SEA'").set_index("week")

    assert history.index.tolist() == [1, 3, 4]
    assert pd.isna(history.loc[1, "ewma_score_offense"])
    assert history.loc[3, "ewma_score_offense"] == 13
    assert history.loc[3, "ewma_score_defense"] == 10
    assert history.loc[4, "ewma_score_offense"] == pytest.approx((13 * 9 + 9 * 11) / 20)


@pytest.mark.parametrize(("mode", "week_one"), [("season_avg", 80), ("season_total", 80)])
def test_team_season_average_uses_real_games_after_bye(mode, week_one):
    team = pd.DataFrame({
        "season": [2025, 2026, 2026, 2026],
        "week": [18, 1, 3, 4],
        "points_shifted": [None, 80, 20, None],
    })

    history = dynamic_window_rolling_average(team, "points", mode)

    assert history.iloc[1:].tolist() == [week_one, 20, 20]


def test_quarter_points_use_game_wide_totals_and_reconcile_to_final():
    from nfl_data_loader.workflows.transforms.events.score import make_qtr_score_group_features

    schedule = pd.DataFrame(
        [
            (2026, 1, "SEA", "LA", 13, 7),
            (2026, 2, "SEA", "ARI", 21, 0),
            (2026, 3, "SEA", "DEN", 24, 10),
        ],
        columns=["season", "week", "home_team", "away_team", "home_score", "away_score"],
    )
    plays = pd.DataFrame(
        [
            (2026, week, "SEA", away, qtr, play, home_score, away_score)
            for week, away, scores in [
                (1, "LA", [(7, 0), (7, 7), (7, 7), (7, 7), (13, 7)]),
                (2, "ARI", [(7, 0), (7, 0), (7, 0), (14, 0)]),
                (3, "DEN", [(7, 0), (10, 0), (17, 0), (24, 10)]),
            ]
            for qtr, (home_score, away_score) in enumerate(scores, 1)
            for play in [qtr * 10]
        ],
        columns=["season", "week", "home_team", "away_team", "qtr", "play_id", "total_home_score", "total_away_score"],
    )

    scores = make_qtr_score_group_features(plays.iloc[::-1], schedule)
    home = scores.query("team == 'SEA'").set_index("week")

    assert home.index.tolist() == [1, 3]
    assert home.loc[3, "avg_q5_points_offense"] == 6
    assert home.loc[3, "avg_q2_points_defense"] == 7
