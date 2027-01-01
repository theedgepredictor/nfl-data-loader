import pandas as pd
import pytest

from nfl_data_loader.api.sources.events.games.games import edge_game_ids, schedule_kickoff
from nfl_data_loader.workflows.transforms.events.history import TeamGameHistory
from nfl_data_loader.workflows.transforms.events.penalty import make_avg_penalty_group_features
from nfl_data_loader.workflows.transforms.events.score import make_score_feature
from nfl_data_loader.workflows.transforms.events.targets import event_targets
from nfl_data_loader.workflows.transforms.players.fantasy import pregame_fantasy


def test_delayed_final_is_counted_once_after_bye_even_with_reordered_games():
    schedule = pd.DataFrame(
        [
            (5, "2026-10-11", "13:00", "SEA", "SF", None, None, None),
            (1, "2026-09-13", "13:00", "SEA", "LA", 22, 10, None),
            (6, "2026-10-18", "13:00", "SEA", "DEN", 70, None, None),
            (4, "2026-10-04", "13:00", "SEA", "BUF", None, None, None),
            (3, "2026-09-27", "13:00", "ARI", "SEA", 30, 13, "2026-10-05T02:00:00Z"),
        ],
        columns=["week", "gameday", "gametime", "home_team", "away_team",
                 "home_score", "away_score", "final_available_at"],
    ).assign(season=2026, spread_line=3, total_line=45)
    history = make_score_feature(schedule)
    assert len(history) == 2 * len(schedule)
    sea = history[history.team.eq("SEA")].set_index("week")
    assert sea.loc[4, "ewma_score_offense"] == 22
    assert sea.loc[4, "ewma_score_defense"] == 10
    for week in (5, 6):
        assert sea.loc[week, "ewma_score_offense"] == pytest.approx((22 * 9 + 13 * 11) / 20)
        assert sea.loc[week, "ewma_score_defense"] == pytest.approx((10 * 9 + 30 * 11) / 20)

    stats = pd.DataFrame({
        "team": ["SEA"] * 3, "season": [2026] * 3, "week": [1, 3, 6],
        "passing_yards": [310, 210, 999],
    })
    passing = TeamGameHistory(schedule).aggregate(stats).query("team == 'SEA'").set_index("week")
    assert passing.loc[[4, 5, 6], "passing_yards"].tolist() == [310, 260, 260]

    results = event_targets(schedule).set_index("week").filter(like="actual_")
    assert results.loc[[4, 5, 6]].isna().all().all()
    assert not results.loc[3, "actual_away_team_win"]

    changed = schedule.copy()
    changed.loc[changed.week.eq(6), ["home_score", "away_score"]] = [4, 91]
    reordered = changed.iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        history.sort_values(["team", "week"]).reset_index(drop=True),
        make_score_feature(reordered).sort_values(["team", "week"]).reset_index(drop=True),
    )


def test_missing_latest_feed_row_is_unavailable_but_a_game_without_penalties_counts_zero():
    schedule = pd.DataFrame(
        [
            (1, "2026-09-13", "SEA", "ARI", 20, 17),
            (2, "2026-09-20", "SEA", "SF", 30, 17),
            (3, "2026-09-27", "SEA", "DEN", 14, 12),
            (4, "2026-10-04", "SEA", "BUF", None, None),
        ],
        columns=["week", "gameday", "home_team", "away_team", "home_score", "away_score"],
    ).assign(season=2026, gametime="13:00")
    history = TeamGameHistory(schedule)
    plays = pd.DataFrame(
        [
            (1, "SEA", "ARI", "SEA", "ARI", "SEA", 10),
            (2, "SEA", "SF", "SEA", "SF", None, None),
        ],
        columns=["week", "home_team", "away_team", "posteam", "defteam", "penalty_team", "penalty_yards"],
    ).assign(season=2026)
    penalty = make_avg_penalty_group_features(plays, history=history).query("team == 'SEA'").set_index("week")
    assert penalty.loc[3, "avg_offensive_penalty"] == 0.5
    assert penalty.loc[3, "avg_offensive_penalty_yards"] == 5
    assert pd.isna(penalty.loc[4, "avg_offensive_penalty"])

    stats = pd.DataFrame({"team": ["SEA"], "season": [2026], "week": [1], "passing_yards": [310]})
    for method in ("mean", "ewma"):
        result = history.aggregate(stats, method=method).query("team == 'SEA'").set_index("week")
        assert result.loc[2, "passing_yards"] == 310
        assert result.loc[[3, 4], "passing_yards"].isna().all()
        with_gap = pd.concat([stats, stats.assign(week=3, passing_yards=250)], ignore_index=True)
        result = history.aggregate(with_gap, method=method).query("team == 'SEA'").set_index("week")
        assert pd.isna(result.loc[4, "passing_yards"])


def test_reschedule_preserves_permanent_game_id_and_changes_cutoff():
    game = pd.DataFrame({
        "season": [2026], "week": [5], "gameday": ["2026-10-08"], "gametime": ["20:15"],
        "home_team": ["SEA"], "away_team": ["SF"], "espn": [401877999],
    })
    rescheduled = game.assign(week=6, gameday="2026-10-18", gametime="16:25")
    pd.testing.assert_series_equal(edge_game_ids(game), edge_game_ids(rescheduled))
    assert edge_game_ids(game).iat[0] == "tep-nfl-espn-401877999"
    assert schedule_kickoff(game).iat[0] != schedule_kickoff(rescheduled).iat[0]
    with pytest.raises(ValueError, match="Ambiguous ESPN event IDs"):
        edge_game_ids(pd.concat([game, rescheduled], ignore_index=True))


def test_fantasy_resolves_exact_then_fuzzy_and_uses_each_team_kickoff(capsys):
    schedule = pd.DataFrame(
        [
            (5, "2026-10-08", "20:15", "SEA", "SF"),
            (5, "2026-10-11", "09:30", "JAX", "BUF"),
            (6, "2026-10-18", "13:00", "JAX", "DEN"),
        ],
        columns=["week", "gameday", "gametime", "home_team", "away_team"],
    ).assign(season=2026)
    projections = pd.DataFrame(
        [
            (5, 1, "00-1", "Taylor Catcher", "SEA", "2026-10-08T20:14:59-04:00"),
            (5, 1, "00-1", "Taylor Catcher", "SEA", "2026-10-08T20:14:59-04:00"),
            (5, 1, "00-1", "Taylor Catcher", "SEA", "2026-10-09T12:00:00Z"),
            (5, 2, "00-2", "Jordan McKnight", "JAX", "2026-10-11T14:30:00+01:00"),
            (5, 3, "00-3", "Alex Example", "JAX", "2026-10-11T14:29:00+01:00"),
            (5, 4, "00-4", "Alex Example", "JAX", "2026-10-11T14:29:00+01:00"),
            (5, 6, "00-6", "Jordan Williamson", "JAX", "2026-10-11T14:29:00+01:00"),
            (5, 5, "00-5", "Riley Idle", "DEN", "2026-10-10T20:00:00Z"),
            (6, 1, "00-1", "Taylor Catcher", "JAX", "2026-10-17 20:00"),
        ],
        columns=["week", "espn_id", "player_id", "name", "team", "projection_observed_at"],
    ).assign(season=2026, position="WR", projected_points=8.0)
    projections.loc[projections.projection_observed_at.eq("2026-10-09T12:00:00Z"), "projected_points"] = 88
    ecr = pd.DataFrame(
        [
            (5, 1, "00-1", "Provider Alias", "SEA", "2026-10-07", 4),
            (5, 1, "00-1", "Provider Alias", "SEA", "2026-10-07", 4),
            (5, 1, "00-1", "Provider Alias", "SEA", "2026-10-08", 99),
            (5, 1, "00-1", "Provider Alias", "SEA", "2026-10-09", 99),
            (5, None, None, "Jordan Mcknigt", "JAX", "2026-10-10", 5),
            (5, None, None, "Alex Example", "JAX", "2026-10-10", 3),
            (5, None, None, "Jordan Williams", "JAX", "2026-10-10", 3),
            (6, 1, "00-1", "Taylor Catcher", "SEA", "2026-10-17", 88),
            (6, None, "00-1", "Provider Alias", "JAX", "2026-10-17", 7),
        ],
        columns=["week", "espn_id", "player_id", "mergename", "team", "scrape_date", "ecr"],
    ).assign(season=2026, pos="WR")
    watson = pd.DataFrame(
        [
            (5, 1, "00-1", "SF", "2026-10-08T20:00:00-04:00", 10),
            (5, 1, "00-1", "SF", "2026-10-09T00:15:00Z", 22),
            (5, 1, "00-1", "SF", "2026-10-08 19:30", 33),
            (5, 2, "00-2", "BUF", "2026-10-11T14:29:00+01:00", 12),
        ],
        columns=["week", "espn_id", "player_id", "opponent_name", "data_timestamp", "projection_score"],
    ).assign(season=2026)

    result = pregame_fantasy(projections, watson, ecr, schedule).set_index(["week", "espn_id"])
    assert result.index.is_unique
    assert set(result.index) == {(5, 1), (5, 2), (5, 3), (5, 4), (5, 6), (6, 1)}
    assert result.loc[(5, 1), "projected_points"] == 8
    assert result.loc[(5, 1), "projection_observed_at"] == pd.Timestamp("2026-10-09T00:14:59Z")
    assert result.loc[(5, 1), "ecr"] == 4
    assert result.loc[(5, 2), "kickoff"] == pd.Timestamp("2026-10-11T13:30:00Z")
    assert pd.isna(result.loc[(5, 2), "projected_points"])
    assert result["projection_score"].isna().all()
    assert result.loc[(5, 2), "ecr"] == 5
    assert result.loc[[(5, 3), (5, 4), (5, 6)], "ecr"].isna().all()
    assert result.loc[(6, 1), "ecr"] == 7
    assert pd.isna(result.loc[(6, 1), "projected_points"])

    logs = capsys.readouterr().out
    assert "Fantasy ECR ambiguous" in logs
    assert "identical_duplicates: 1" in logs
    assert "missing_team_kickoff: 1" in logs
