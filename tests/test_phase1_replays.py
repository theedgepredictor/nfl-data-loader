import pandas as pd
import pytest

from nfl_data_loader.api.sources.events.games.games import edge_game_ids
from nfl_data_loader.workflows.transforms.events.history import TeamHistory
from nfl_data_loader.workflows.transforms.events.score import make_score_feature
from nfl_data_loader.workflows.transforms.events.targets import event_targets
from nfl_data_loader.workflows.transforms.players.fantasy import pregame_fantasy


def test_score_replay_uses_final_availability_and_keeps_rescheduled_identity():
    games = pd.DataFrame([
        (4, "2026-10-01", 40, 3, None, 104),
        (3, "2026-09-24", None, None, None, 103),
        (2, "2026-09-17", 30, 10, "2026-09-25T02:00Z", 102),
        (1, "2026-09-10", 10, 3, None, 101),
        (5, "2026-10-08", None, None, None, 105),
    ], columns=["week", "gameday", "home_score", "away_score", "final_available_at", "espn"])
    games = games.assign(season=2026, home_team="BUF", away_team="NYJ", gametime="20:15",
                         spread_line=0, total_line=40)
    before = games.iloc[[0]]
    assert edge_game_ids(before).equals(edge_game_ids(before.assign(gameday="2026-10-15", week=6)))
    history = make_score_feature(games, include_pending=True).query("team == 'BUF'").set_index("week")
    assert history.loc[3, "ewma_score_offense"] == 10
    assert history.loc[4, "ewma_score_offense"] == pytest.approx(21)
    assert history.loc[5, "ewma_score_offense"] == pytest.approx((10 * (9/11)**2 + 30 * (9/11) + 40) / (1 + 9/11 + (9/11)**2))
    assert event_targets(games).query("week == 3").filter(regex="^actual_").isna().all().all()
    stats = games[["season", "week", "home_team", "home_score"]].rename(
        columns={"home_team": "team", "home_score": "yards"}
    )
    stats.loc[stats.week.eq(5), "yards"] = 999
    dated = TeamHistory(games).evaluate(stats).query("team == 'BUF'").set_index("week")
    assert dated.loc[[3, 4, 5], "yards"].tolist() == [10, 20, 80/3]


def test_fantasy_uses_team_kickoff_and_keeps_one_row_per_player(capsys):
    schedule = pd.DataFrame([
        (1, "BUF", "NYJ", "2026-09-10", "20:15"),
        (1, "LAR", "SF", "2026-09-13", "09:30"),
    ], columns=["week", "home_team", "away_team", "gameday", "gametime"]).assign(season=2026)
    players = pd.DataFrame([
        (1, "a", "Jalen Test", "BUF", "2026-09-10T23:00Z"),
        (2, "b", "Josh Sample", "LAR", "2026-09-13T13:30Z"),
        (3, "c", "On Bye", "KC", None),
        (4, "d", "Josh Somple", "LAR", "2026-09-12 20:00:00"),
    ], columns=["espn_id", "player_id", "name", "team", "projection_observed_at"])
    players = players.assign(season=2026, week=1, position="QB", projected_points=12.0)
    players = pd.concat([players, players.head(1)])
    ecr = pd.DataFrame([
        (1, "a", "BUF", "Jalen Test", "2026-09-09", 8),
        (1, "a", "BUF", "Jalen Test", "2026-09-10", 1),
        (2, "b", "SF", "Josh Sample", "2026-09-11", 1),
        (None, None, "LAR", "Josh Semple", "2026-09-11", 2),
        (4, "d", "LAR", "Josh Somple", "2026-09-11", 7),
    ], columns=["espn_id", "player_id", "team", "mergename", "scrape_date", "ecr"])
    ecr = ecr.assign(season=2026, week=1, pos="QB")
    watson = pd.DataFrame([
        (1, "2026-09-10T23:00:00Z", 11),
        (1, "2026-09-11T00:15:00Z", 90),
        (2, "2026-09-13 10:00:00", 90),
    ], columns=["espn_id", "data_timestamp", "projection_score"])
    watson = watson.assign(season=2026, week=1, player_id=None)
    result = pregame_fantasy(players, watson, ecr, schedule).set_index("espn_id")
    assert result.index.tolist() == [1, 2, 4]
    assert result.loc[1, ["projected_points", "projection_score", "ecr"]].tolist() == [12, 11, 8]
    assert result.loc[2, ["projected_points", "projection_score", "ecr"]].isna().all()
    assert result.loc[4, "ecr"] == 7
    assert pd.isna(result.loc[4, "projected_points"])
    assert "ambiguous" in capsys.readouterr().out
