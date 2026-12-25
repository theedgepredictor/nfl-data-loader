from urllib.error import HTTPError

import pandas as pd
import pytest

from nfl_data_loader.api.sources.players.adv.fantasy import projections, watson
from nfl_data_loader.workflows.components.players import fantasy

from conftest import SAMPLES, read_parquet

KEYS = ['player_id', 'espn_id', 'season', 'week']


@pytest.fixture
def ids(web, monkeypatch):
    espn = read_parquet(SAMPLES / 'watson_2025.parquet').player_id.astype(int)
    frame = pd.DataFrame({'espn_id': espn, 'gsis_id': [f'00-{i}' for i in espn]})
    monkeypatch.setattr(watson, 'get_player_ids', lambda: frame.copy())
    monkeypatch.setattr(projections, 'collect_players', lambda: frame.rename(columns={'gsis_id': 'player_id'}))
    no_ranks = pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                             {'player_id': str, 'espn_id': 'Int64', 'season': 'Int64', 'week': 'Int64', 'ecr': 'Float64'}.items()})
    monkeypatch.setattr(fantasy, 'get_fantasypros_ecr', lambda seasons: no_ranks)


def test_missing_season_is_an_empty_typed_table(ids):
    saved, missing = watson.get_player_watson_projections(2025), watson.get_player_watson_projections(2026)
    assert len(missing) == 0 and len(saved) == 4
    pd.testing.assert_series_equal(missing.dtypes, saved.dtypes)


def test_other_failures_raise(ids, web):
    web['nfl/watson/2026.parquet'] = 500
    with pytest.raises(HTTPError):
        watson.get_player_watson_projections(2026)


def test_merge_keeps_every_projection_and_survives_parquet(ids, tmp_path):
    alone_2025 = fantasy.PlayerFantasyComponent([2025]).df
    alone_2026 = fantasy.PlayerFantasyComponent([2026]).df
    both = fantasy.PlayerFantasyComponent([2025, 2026]).df
    watson_values = [c for c in watson.WATSON_SCHEMA if c not in KEYS]

    for df, seasons in ((alone_2026, [2026]), (both, [2025, 2026])):
        projected = sum(len(projections.get_player_fantasy_projections(s, group='ALL')) for s in seasons)
        assert len(df) == projected > 0
        assert df[df.season == 2026][watson_values].isna().all().all()

        df.to_parquet(tmp_path / 'f.parquet')
        saved = read_parquet(tmp_path / 'f.parquet')
        assert len(saved) == projected
        assert not saved.duplicated(KEYS).any()

    assert alone_2025.breakout_likelihood.notna().any()
    kept = both[both.season == 2025].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept[KEYS + watson_values], alone_2025[KEYS + watson_values], check_dtype=False)
