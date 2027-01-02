from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nfl_data_loader.workflows.components.team_play_value import (
    FEATURES, KICK_WEIGHTS, PARTS, PLAY_FIELDS, build_team_play_value,
)


@pytest.fixture
def inputs():
    dates = dict(revision="a" * 40, available_at="2026-08-01T00:00:00Z")
    fit = dict(dates, training_cutoff="2012-01-01T00:00:00Z")
    settings = dict(dates, half=10, summer=.5, lam=250, lam_kick=12, baseline=fit,
                    weights=dict(fit, play=dict.fromkeys(FEATURES, 1), kick=dict.fromkeys(KICK_WEIGHTS, 1)))
    scores = dict(home_score=24, away_score=17)
    common = dict(season=2026, game_type="REG", gametime="13:00", home_team="SF", away_team="LA", location="Home")
    schedule = pd.DataFrame([
        dict(common, **scores, game_id="first", week=1, gameday="2026-09-06", espn=41,
             final_available_at="2026-09-06T21:00:00Z", pbp_available_at="2026-09-06T22:00:00Z"),
        dict(common, **scores, game_id="late", week=2, gameday="2026-09-13", espn=42,
             final_available_at="2026-09-13T21:00:00Z", pbp_available_at="2026-09-20T16:00:00Z"),
        dict(common, game_id="target", week=3, gameday="2026-09-20", espn=43),
    ])
    base = dict(dict.fromkeys(PLAY_FIELDS, np.nan), game_id="first", season=2026, week=1, home_team="SF",
                posteam="SF", defteam="LA", down=1, ydstogo=10, yardline_100=17, yards_gained=12, epa=1.0)
    plays = pd.DataFrame([
        dict(base, play_id=1, play_type="pass"),
        dict(base, play_id=2, play_type="run", posteam="LA", defteam="SF"),
        dict(base, play_id=3, play_type="punt"),
        dict(base, play_id=4, play_type="punt", epa=-1., posteam="LA", defteam="SF"),
        dict(base, play_id=1, play_type="pass", game_id="late", week=2, yards_gained=25),
    ])
    models = dict.fromkeys(PARTS, SimpleNamespace(predict=lambda x, **_: np.zeros(len(x))))
    args = dict(settings=settings, models=models, season=2026, week=3, as_of="2026-09-20T16:00:00Z")
    return schedule, plays, args


def test_only_eligible_history_contributes(inputs):
    schedule, plays, args = inputs
    rows = build_team_play_value(schedule, plays, **args).set_index("team")
    assert set(rows.index) == {"SF", "LAR"}
    assert rows.loc["SF", "plays_off_pass"] == 1
    assert rows.loc["SF", "games_off_pass"] == 1
    assert pd.isna(rows.loc["LAR", "pv_off_pass"])
    assert pd.notna(rows.loc["SF", "pv_off_pass"])
    assert rows.pv_total.notna().all()
    assert rows.rating_eligible_finals.eq(2).all()
    assert rows.rating_finals_without_dated_pbp.eq(1).all()
    assert rows.rating_dated_pbp_games_without_plays.eq(0).all()
    assert rows.last_play_value_available_at.eq(pd.Timestamp("2026-09-06T22:00:00Z")).all()
    plays.loc[plays.game_id.eq("late"), "yards_gained"] = -50
    pd.testing.assert_frame_equal(rows, build_team_play_value(schedule, plays, **args).set_index("team"))
    schedule.loc[0, "final_available_at"] = args["as_of"]
    missing = build_team_play_value(schedule, plays, **args)
    assert missing.pv_total.isna().all()
    assert missing.last_play_value_available_at.isna().all()


def test_unknown_pbp_and_reconstruction(inputs):
    schedule, plays, args = inputs
    schedule.loc[0, "pbp_available_at"] = None
    strict = build_team_play_value(schedule, plays, **args)
    assert strict.pv_off.isna().all()
    rebuilt = build_team_play_value(schedule, plays, reconstructed=True, **args)
    assert rebuilt.pv_off.notna().all()
    assert rebuilt.availability_mode.eq("reconstructed").all()
    assert rebuilt.last_play_value_available_at.eq(pd.Timestamp("2026-09-07T04:00:00Z")).all()


def test_calibration_and_kickoff_must_precede_cutoff(inputs):
    schedule, plays, args = inputs
    settings = deepcopy(args["settings"])
    settings["weights"]["available_at"] = args["as_of"]
    with pytest.raises(ValueError, match="captured availability"):
        build_team_play_value(schedule, plays, **dict(args, settings=settings))
    rebuilt = build_team_play_value(schedule, plays, **dict(args, settings=settings, reconstructed=True))
    assert rebuilt.availability_mode.eq("reconstructed").all()
    settings["weights"]["training_cutoff"] = args["as_of"]
    with pytest.raises(ValueError, match="training cutoff"):
        build_team_play_value(schedule, plays, **dict(args, settings=settings, reconstructed=True))
    with pytest.raises(ValueError, match="strictly precede"):
        build_team_play_value(schedule, plays, **dict(args, as_of="2026-09-20T17:00:00Z"))


def test_missing_kicks_leave_only_special_teams_and_total_null(inputs):
    schedule, plays, args = inputs
    rows = build_team_play_value(schedule, plays.loc[plays.play_type.ne("punt")], **args)
    assert rows.pv_off.notna().all()
    assert rows.pv_def.notna().all()
    assert rows.plays_st.eq(0).all()
    assert rows.pv_st.isna().all()
    assert rows.pv_total.isna().all()


def test_missing_declared_play_facts_reject_capture_and_show_replay_gap(inputs):
    schedule, plays, args = inputs
    absent = plays.loc[plays.game_id.ne("first")]
    with pytest.raises(ValueError, match="missing games declared available"):
        build_team_play_value(schedule, absent, **args)
    replay = build_team_play_value(schedule, absent, reconstructed=True, **args)
    assert replay.rating_eligible_finals.eq(2).all()
    assert replay.rating_finals_without_dated_pbp.eq(1).all()
    assert replay.rating_dated_pbp_games_without_plays.eq(1).all()
    assert replay.pv_total.isna().all()


def _legacy_fixture(schedule, plays):
    prior = dict(schedule.iloc[0], season=2025, game_id="prior", gameday="2025-09-07", espn=40,
                 final_available_at="2025-09-07T21:00:00Z", pbp_available_at="2025-09-07T22:00:00Z")
    schedule = pd.concat([schedule, pd.DataFrame([prior])], ignore_index=True)
    schedule.loc[schedule.game_id.eq("first"), "location"] = "Neutral"
    earlier = plays.loc[plays.game_id.eq("first")].assign(season=2025, game_id="prior")
    earlier.loc[earlier.play_id.eq(1), "yards_gained"] = 5
    earlier.loc[earlier.play_id.eq(3), "epa"] = 2
    return schedule, pd.concat([plays, earlier], ignore_index=True)


def test_team_ratings_match_legacy_values_with_neutral_and_prior_kicks(inputs):
    schedule, plays, args = inputs
    schedule, plays = _legacy_fixture(schedule, plays)
    rows = build_team_play_value(schedule, plays, **args).set_index("team")
    # Reference values from the model-store playvalue.forecast team calculation.
    expected = {
        "SF": [-1.7105038920550776e-05, 1.712822925868223e-05, .01107359310951064, np.nan,
               np.nan, .01109071014842511, -.06046829052015809, -.06050252378833732],
        "LAR": [1.7128229258680483e-05, -1.710503892054867e-05, np.nan, .011073593109510642,
                .011090710148425106, np.nan, -.06046829052015809, -.06043405725197886],
    }
    columns = ["pv_off", "pv_def", "pv_off_pass", "pv_def_pass", "pv_off_run", "pv_def_run", "pv_st", "pv_total"]
    for team, values in expected.items():
        np.testing.assert_allclose(rows.loc[team, columns].to_numpy(float), values, atol=1e-10, rtol=0)


def test_oldest_kick_reference_changes_rating_without_adding_samples(inputs):
    schedule, plays, args = inputs
    games, samples = [], []
    for year, value in ((2023, 4.), (2024, 2.)):
        game_id = f"kick-{year}"
        games.append(dict(schedule.iloc[0], season=year, game_id=game_id, gameday=f"{year}-09-10",
                          final_available_at=f"{year}-09-10T21:00:00Z", pbp_available_at=f"{year}-09-10T22:00:00Z"))
        samples.append(dict(plays.loc[plays.play_id.eq(3)].iloc[0], season=year, game_id=game_id, epa=value))
    schedule = pd.concat([schedule, pd.DataFrame(games)], ignore_index=True)
    plays = pd.concat([plays, pd.DataFrame(samples)], ignore_index=True)
    baseline = build_team_play_value(schedule, plays, **args).set_index("team")
    assert baseline.plays_st.eq(3).all()
    assert baseline.kick_reference_eligible_finals.eq(1).all()
    without_reference = build_team_play_value(
        schedule.loc[schedule.season.ne(2023)], plays.loc[plays.season.ne(2023)], **args
    ).set_index("team")
    assert without_reference.plays_st.eq(3).all()
    weight = .5 ** ((2 * 22 + 2) / 20) * .5 ** 2
    expected = (-2 * 20 / 21) * weight / (12 + weight + .5 ** (2 / 20)) * (1 - 2 / 32)
    np.testing.assert_allclose(baseline.pv_st - without_reference.pv_st, expected, rtol=0, atol=1e-12)
