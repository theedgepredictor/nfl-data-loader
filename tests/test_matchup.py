import pandas as pd
import pytest

from nfl_data_loader.workflows.components.matchup import build_matchup


CUTOFF = "2026-09-27T17:00:00Z"


@pytest.fixture
def facts():
    schedule = pd.DataFrame(
        [
            ("2026_01_BUF_NYJ", 1, "2026-09-13", "NYJ", "BUF", 24, 20, 101),
            ("2026_02_NYJ_BUF", 2, "2026-09-20", "BUF", "NYJ", 20, 17, 102),
            ("2026_03_NYJ_BUF", 3, "2026-09-27", "BUF", "NYJ", None, None, 103),
        ],
        columns=["game_id", "week", "gameday", "home_team", "away_team", "home_score", "away_score", "espn"],
    ).assign(season=2026, game_type="REG", gametime="13:00")
    for column in ("final_available_at", "pbp_available_at", "player_stats_available_at"):
        schedule[column] = ["2026-09-13T22:00:00Z", "2026-09-20T22:00:00Z", None]

    plays = pd.DataFrame(
        [
            ("2026_01_BUF_NYJ", 1, 1, "NYJ", "BUF", "BUF", "NYJ", "pass", 1.0),
            ("2026_01_BUF_NYJ", 1, 2, "NYJ", "BUF", "NYJ", "BUF", "run", 5.0),
            ("2026_02_NYJ_BUF", 2, 1, "BUF", "NYJ", "BUF", "NYJ", "pass", 3.0),
        ],
        columns=["game_id", "week", "play_id", "home_team", "away_team", "posteam", "defteam", "play_type", "epa"],
    ).assign(season=2026, season_type="REG")
    plays["qb_dropback"] = plays.play_type.eq("pass").astype(int)
    player_stats = pd.DataFrame(
        [
            ("2026_01_BUF_NYJ", 1, "00-0000101", "BUF", "NYJ", 9, 1, 3),
            ("2026_01_BUF_NYJ", 1, "00-0000102", "BUF", "NYJ", 11, 2, 4),
            ("2026_02_NYJ_BUF", 2, "00-0000101", "NYJ", "BUF", 6, 2, 1),
            ("2026_02_NYJ_BUF", 2, "00-0000102", "BUF", "NYJ", 14, 5, 7),
        ],
        columns=["game_id", "week", "player_id", "team", "opponent_team", "attempts", "carries", "targets"],
    ).assign(season=2026, season_type="REG")
    return schedule, plays, player_stats


def snapshot(facts, **options):
    return build_matchup(*facts, season=2026, week=3, as_of=CUTOFF, **options)


def test_line_free_history_pairs_opponent_defense_and_uses_latest_player_team(facts):
    teams, players = snapshot(facts)
    assert set(teams.edge_game_id) == {"tep-nfl-espn-103"}
    assert len(teams) == 2
    assert set(teams.availability_mode) == {"captured"}
    buffalo = teams.set_index("team").loc["BUF"]
    assert buffalo.pass_epa_offense == 2
    assert buffalo.pass_plays_offense == buffalo.pass_games_offense == 2
    assert buffalo.opp_pass_epa_defense == 2
    assert buffalo.rush_epa_defense == 5
    assert buffalo.rush_plays_offense == 0
    assert pd.isna(buffalo.rush_epa_offense)

    workload = players.set_index("player_id")
    assert len(workload) == 2
    assert workload.loc["00-0000101", "team"] == "NYJ"
    assert workload.loc["00-0000101", ["history_games", "attempts", "carries", "targets"]].tolist() == [1, 6, 2, 1]
    assert workload.loc["00-0000102", ["history_games", "attempts", "carries", "targets"]].tolist() == [2, 25, 7, 11]


def test_final_and_feed_availability_must_each_precede_cutoff(facts):
    schedule, plays, player_stats = facts
    schedule.loc[0, "pbp_available_at"] = None
    schedule.loc[1, "final_available_at"] = CUTOFF
    schedule.loc[0, "player_stats_available_at"] = "2026-09-27T17:00:01Z"

    teams, players = snapshot(facts)
    assert teams.pass_epa_offense.isna().all()
    assert teams.pass_plays_offense.eq(0).all()
    assert players.empty

    plays.loc[plays.week.eq(2), "epa"] = 999
    player_stats.loc[player_stats.week.eq(2), ["attempts", "carries", "targets"]] = 999
    later_teams, later_players = snapshot(facts)
    pd.testing.assert_frame_equal(teams, later_teams)
    pd.testing.assert_frame_equal(players, later_players)

    teams, players = snapshot(facts, reconstructed=True)
    assert set(teams.availability_mode) == {"reconstructed"}
    assert teams.set_index("team").loc["BUF", "pass_epa_offense"] == 1
    assert players.empty


def test_reschedule_preserves_game_id_and_malformed_identity_fails(facts):
    schedule, plays, _ = facts
    first, _ = snapshot(facts)
    schedule.loc[2, "gameday"] = "2026-09-28"
    later, _ = snapshot(facts)
    assert set(first.edge_game_id) == set(later.edge_game_id)
    assert later.kickoff.min() > first.kickoff.max()

    plays.loc[0, "defteam"] = "LAR"
    with pytest.raises(ValueError):
        snapshot(facts)


def test_naive_source_or_cutoff_is_rejected(facts):
    with pytest.raises(ValueError):
        build_matchup(*facts, season=2026, week=3, as_of="2026-09-27 16:59")
    facts[0].loc[0, "pbp_available_at"] = "2026-09-13 22:00"
    with pytest.raises(ValueError):
        snapshot(facts)
    with pytest.raises(ValueError):
        snapshot(facts, reconstructed=True)


def test_conflicting_latest_teams_are_ambiguous(facts):
    facts[0].loc[1, "gameday"] = facts[0].loc[0, "gameday"]
    with pytest.raises(ValueError, match="ambiguous latest team"):
        snapshot(facts)
