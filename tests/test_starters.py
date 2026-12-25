from urllib.error import HTTPError

import pandas as pd
import pytest

from nfl_data_loader.api.sources.players.rosters import rosters as source
from nfl_data_loader.workflows.components.players import state

from conftest import SAMPLES, read_parquet

ESPN_ROSTERS = 'rosters/football/nfl/2024.parquet'
LINEBACKER = '4426901'  # 60% of defensive snaps, listed by ESPN as a starter
SPECIAL_TEAMS_ONLY = '3055899'  # the kicker
QUARTERBACKS = {'3139477', '3916387'}  # Mahomes, Jackson


@pytest.fixture
def ids(web, monkeypatch, players, rosters):
    monkeypatch.setattr(source, 'collect_players', lambda: players.copy())
    monkeypatch.setattr(source, 'collect_roster', lambda season: rosters.copy())


def check_shape(df):
    assert list(df.columns) == source.STARTER_COLUMNS
    assert df.starter.dtype == bool and df.did_not_play.dtype == bool
    assert df.espn_id.str.fullmatch(r'\d+').all()
    assert not df.duplicated(['espn_id', 'season', 'week', 'team']).any()


def test_saved_espn_season(ids):
    df = source.get_starters(2024)
    check_shape(df)
    assert df.set_index('espn_id').starter[LINEBACKER]


@pytest.mark.parametrize('how', ['missing', 'empty'])
def test_fallback_from_snaps(ids, web, monkeypatch, how):
    if how == 'missing':
        web[ESPN_ROSTERS] = 404
    else:  # the saved 2025 file exists but has no rows
        routed = pd.read_parquet
        monkeypatch.setattr(pd, 'read_parquet', lambda url: pd.DataFrame() if url.endswith(ESPN_ROSTERS) else routed(url))
    df = source.get_starters(2024)
    check_shape(df)
    starter = df.set_index('espn_id').starter
    assert starter[LINEBACKER] and starter[list(QUARTERBACKS)].all()
    assert not starter[SPECIAL_TEAMS_ONLY]
    assert not df.did_not_play.any()
    assert set(df.team) == {'BAL', 'KC'}


def test_other_failures_raise(ids, web):
    web[ESPN_ROSTERS] = 500
    with pytest.raises(HTTPError):
        source.get_starters(2024)


def test_fallback_without_a_roster_file(ids, web, monkeypatch):
    web[ESPN_ROSTERS] = 404
    monkeypatch.setattr(source, 'collect_roster', lambda season: pd.DataFrame())
    assert source.get_starters(2024).set_index('espn_id').starter[LINEBACKER]


def test_roster_stand_in_when_this_season_has_no_file(web, monkeypatch):
    year = source.find_year_for_season()
    base = {'pfr_id': 'A', 'birth_date': '2000-01-01', 'position': 'LB', 'latest_team': 'KC', 'status_abbr': 'A',
            'status': 'ACT', 'years_of_experience': 2, 'jersey_number': 5, 'name': 'A Player'}
    everyone = pd.DataFrame([{**base, 'player_id': f'00-{i}', 'espn_id': i, 'last_season': last, 'rookie_season': first}
                             for i, last, first in [('veteran', year - 1, year - 5), ('rookie', year, year),
                                                    ('retired', year - 2, year - 9)]])
    monkeypatch.setattr(source, 'collect_players', lambda: everyone)
    assert source.collect_roster(year).espn_id.tolist() == ['veteran', 'rookie']

    monkeypatch.setattr(source, 'collect_players', lambda: everyone[everyone.rookie_season != year])
    with pytest.raises(ValueError, match='rookies'):
        source.collect_roster(year)

    web[f'roster_weekly_{year}.parquet'] = 500
    with pytest.raises(HTTPError):
        source.collect_roster(year)


@pytest.mark.parametrize('stats_only', [False, True])
@pytest.mark.parametrize('espn_file_status', [None, 404])
def test_starter_flag_survives_state(ids, web, monkeypatch, players, rosters, espn_file_status, stats_only):
    if espn_file_status:
        web[ESPN_ROSTERS] = espn_file_status
    no_stats = pd.DataFrame(columns=['player_id', 'season', 'week', 'recent_team', 'high_pos_group',
                                     'position_group', 'position', 'status'])
    injury = pd.DataFrame([{'player_id': 'nobody', 'season': 2024, 'team': 'KC', 'week': 1,
                            'report_primary_injury': None, 'report_secondary_injury': None, 'report_status': None,
                            'practice_primary_injury': None, 'practice_secondary_injury': None,
                            'practice_status': None, 'date_modified': pd.Timestamp('2024-09-01', tz='UTC')}])
    depth = pd.DataFrame(columns=['player_id', 'season', 'week', 'team', 'depth_chart_position',
                                  'depth_chart_rank', 'depth_formation'])
    stats = no_stats
    weekly_rosters = rosters
    if stats_only:  # in the defensive stats but on no weekly roster
        row = rosters[rosters.espn_id == LINEBACKER]
        stats = row[['player_id', 'season', 'week', 'team', 'high_pos_group', 'position_group', 'position', 'status']]
        stats = stats.rename(columns={'team': 'recent_team'})
        weekly_rosters = rosters[rosters.espn_id != LINEBACKER]
    monkeypatch.setattr(state, 'collect_players', lambda: players.copy())
    monkeypatch.setattr(state, 'collect_roster', lambda season: weekly_rosters.copy())
    monkeypatch.setattr(state, 'collect_injuries', lambda season: injury.copy())
    monkeypatch.setattr(state, 'collect_depth_chart', lambda season: depth.copy())
    monkeypatch.setattr(state, 'collect_weekly_espn_player_stats', lambda *a, group='off', **k: (no_stats if group == 'off' else stats.rename(columns={'recent_team': 'team'})).copy())

    df = state.WeeklyPlayer([2024]).run_pipeline()

    snaps = read_parquet(SAMPLES / 'snap_counts_2024.parquet')
    linebacker = df[df.player_id == players.set_index('espn_id').player_id[LINEBACKER]].iloc[0]
    if not stats_only:  # stats rows carry no pfr_id, so no snaps
        assert linebacker.defense_snaps_played < linebacker.total_defensive_snaps  # not the 100% rule
    assert linebacker.starter
    assert df[df.espn_id == SPECIAL_TEAMS_ONLY].starter.tolist() == [False]
    assert len(df) <= len(snaps)


def test_injuries_with_and_without_report_dates():
    def injury(player_id, season, **extra):
        return {'player_id': player_id, 'season': season, 'team': 'KC', 'week': 1, 'report_primary_injury': 'Knee',
                'report_secondary_injury': None, 'report_status': 'Out', 'practice_primary_injury': None,
                'practice_secondary_injury': None, 'practice_status': None, **extra}

    dated = pd.DataFrame([injury('early', 2024, date_modified=pd.Timestamp('2024-09-01', tz='UTC')),
                          injury('late', 2024, date_modified=pd.Timestamp('2024-09-09', tz='UTC'))])
    undated = pd.DataFrame([injury('undated', 2025)])
    weeks = pd.DataFrame([(p, s, 'KC', 1, pd.Timestamp(f'{s}-09-05 20:00', tz='UTC'))
                          for p, s in [('early', 2024), ('late', 2024), ('undated', 2025), ('healthy', 2025)]],
                         columns=['player_id', 'season', 'team', 'week', 'game_datetime'])
    expected = {'early': True, 'late': False, 'undated': True, 'healthy': False}

    for injuries in (dated, undated, pd.concat([dated, undated])):
        component = object.__new__(state.WeeklyPlayer)
        component.db = {'injuries': injuries}
        flags = component.add_injuries(weeks.copy()).set_index('player_id').pre_kickoff_injury_designation
        assert flags.to_dict() == {p: v and p in set(injuries.player_id) for p, v in expected.items()}
