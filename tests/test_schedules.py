import pytest

from nfl_data_loader.api.sources.events.games.games import get_schedules

from conftest import SAMPLES, read_csv


def test_reads_nflverse_and_keeps_its_columns(web):
    df = get_schedules([2024, 2026])
    assert list(df.columns) == list(read_csv(SAMPLES / 'games.csv').columns)
    assert sorted(df.season) == [2024, 2026]
    assert df.game_id.tolist()[0] == '2024_1_KC_BAL'


def test_rejects_seasons_before_1999(web):
    with pytest.raises(ValueError):
        get_schedules([1998])
