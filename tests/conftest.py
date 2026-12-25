"""Offline tests: every address the loader reads is answered from tests/samples."""
from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
import pytest

SAMPLES = Path(__file__).parent / 'samples'
read_parquet, read_csv = pd.read_parquet, pd.read_csv

NFLVERSE_SCHEDULES = 'https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv'
ROUTES = {
    'rosters/football/nfl/2024.parquet': 'espn_rosters_2024.parquet',
    'snap_counts/snap_counts_2024.parquet': 'snap_counts_2024.parquet',
    'nfl/watson/2025.parquet': 'watson_2025.parquet',
    'nfl/projections/2025.parquet': 'projections_2025.parquet',
    'nfl/projections/2026.parquet': 'projections_2026.parquet',
}


@pytest.fixture
def web(monkeypatch):
    """Returns a dict of overrides: address ending -> HTTP status to fail with."""
    failures = {}

    def fake_parquet(url, *args, **kwargs):
        if not str(url).startswith('http'):
            return read_parquet(url, *args, **kwargs)
        for ending, status in failures.items():
            if url.endswith(ending):
                raise HTTPError(url, status, 'failed', None, None)
        for ending, name in ROUTES.items():
            if url.endswith(ending):
                return read_parquet(SAMPLES / name)
        raise HTTPError(url, 404, 'Not Found', None, None)

    def fake_csv(url, *args, **kwargs):
        if str(url).startswith('http'):
            assert url == NFLVERSE_SCHEDULES, url
            return read_csv(SAMPLES / 'games.csv')
        return read_csv(url, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_parquet', fake_parquet)
    monkeypatch.setattr(pd, 'read_csv', fake_csv)
    return failures


@pytest.fixture
def players():
    return read_csv(SAMPLES / 'players.csv', dtype={'espn_id': str}).assign(last_season=2026)


@pytest.fixture
def rosters(players):
    """Weekly roster rows for the sample 2024 game, with the columns collect_roster returns."""
    snaps = read_parquet(SAMPLES / 'snap_counts_2024.parquet')
    df = players.merge(snaps[['pfr_player_id', 'team']], left_on='pfr_id', right_on='pfr_player_id')
    return df.drop(columns=['pfr_player_id', 'last_season']).assign(
        season=2024, week=1, depth_chart_position=df.position, jersey_number='1', status='ACT'
    )
