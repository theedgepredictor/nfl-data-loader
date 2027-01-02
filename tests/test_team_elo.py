import math

import pandas as pd
import pytest

from nfl_data_loader.workflows.components.team_elo import build_team_elo


CUTOFF = "2026-09-13T16:00:00Z"
SEED = {
    "revision": "a" * 40, "available_at": "2026-06-01T00:00:00Z",
    "season": 2025, "ratings": {"SF": 1505, "LA": 1505},
}
SETTINGS = {
    "revision": "b" * 40, "available_at": "2026-06-01T00:00:00Z",
    "k": 25, "hfa": 75, "width": 800, "mean": 1505, "revert": 1 / 3,
}


def schedule(final_at):
    common = dict(season=2026, game_type="REG", gametime="13:00", home_team="SF", away_team="LA",
                  location="Neutral")
    return pd.DataFrame([
        dict(common, game_id="prior", week=1, gameday="2026-09-06", espn=41,
             home_score=24, away_score=17, final_available_at=final_at),
        dict(common, game_id="slate", week=2, gameday="2026-09-13", espn=42),
    ])


def build(final_at, **options):
    args = dict(seed=SEED, settings=SETTINGS, season=2026, week=2, as_of=CUTOFF)
    return build_team_elo(schedule(final_at), **{**args, **options}).set_index("team")


@pytest.mark.parametrize("late", [None, CUTOFF, "2026-09-13T16:00:01Z"])
def test_final_must_strictly_precede_cutoff(late):
    rows = build(late)
    assert rows.elo_pre.to_dict() == {"LAR": 1505, "SF": 1505}
    assert rows.elo_prob.eq(0.5).all()
    assert rows.eligible_finals.eq(0).all()
    assert rows.last_final_available_at.isna().all()


def test_reconstruction_and_missing_seed_coverage():
    rows = build(None, reconstructed=True)
    shift = 25 * math.log(8) / 2
    assert rows.elo_pre.to_dict() == {"LAR": 1505 - shift, "SF": 1505 + shift}
    assert rows.applied_finals.eq(1).all()
    assert rows.eligible_finals.eq(1).all()
    assert rows.last_final_available_at.eq(pd.Timestamp("2026-09-07T04:00:00Z")).all()
    assert rows.availability_mode.eq("reconstructed").all()
    missing = build(None, reconstructed=True, seed={**SEED, "ratings": {"SF": 1505}})
    assert missing.loc["SF", "elo_pre"] == 1505
    assert pd.isna(missing.loc["LAR", "elo_pre"])
    assert missing.elo_prob.isna().all()
    assert missing.eligible_finals.eq(1).all()
    assert missing.applied_finals.eq(0).all()


def test_rejects_kickoff_equality_and_late_settings():
    with pytest.raises(ValueError, match="strictly precede"):
        build(None, as_of="2026-09-13T17:00:00Z")
    with pytest.raises(ValueError, match="pinned revisions and availability"):
        build(None, settings={**SETTINGS, "available_at": CUTOFF})


def test_home_tie_uses_regressed_seed_and_home_field_advantage():
    games = schedule("2026-09-06T21:00:00Z")
    games["location"] = "Home"
    games.loc[0, "away_score"] = 24
    rows = build_team_elo(games, seed={**SEED, "ratings": {"SF": 1655, "LA": 1355}},
                          settings=SETTINGS, season=2026, week=2, as_of=CUTOFF).set_index("team")
    home_start, away_start = 1605, 1405
    expected_home = 1 / (10 ** (-275 / 800) + 1)
    shift = 25 * math.log(2) * 2.2 * (0.5 - expected_home)
    assert rows.loc["SF", "elo_pre"] == pytest.approx(home_start + shift)
    assert rows.loc["LAR", "elo_pre"] == pytest.approx(away_start - shift)
    assert rows.loc["SF", "elo_prob"] == pytest.approx(1 / (10 ** (-(275 + 2 * shift) / 800) + 1))
