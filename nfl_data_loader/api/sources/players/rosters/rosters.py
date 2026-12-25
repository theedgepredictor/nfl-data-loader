from urllib.error import HTTPError

import numpy as np
import pandas as pd

from nfl_data_loader.api.sources.events.games.games import get_schedules
from nfl_data_loader.api.sources.players.general.players import collect_players
from nfl_data_loader.schemas.players.position import POSITION_MAPPER, HIGH_POSITION_MAPPER
from nfl_data_loader.utils.formatters.general import df_rename_fold
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl
from nfl_data_loader.utils.utils import find_year_for_season, read_parquet_or_none


def _fill_pre_2002_roster(year):
    r_data = pd.read_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{year}.parquet")
    r_data = r_data[[
        'gsis_id',
        'espn_id',
        'pfr_id',
        'full_name',
        'season',
        'team',
        'depth_chart_position',
        'position',
        'jersey_number',
        'status',
        'years_exp',
        'birth_date',
    ]]
    rosters = []
    for week in range(1, 18 + 4):
        snapshot = r_data.copy()
        snapshot['week'] = week
        snapshot['status_description_abbr'] = snapshot['status']
        rosters.append(snapshot)
    return pd.concat(rosters, axis=0).reset_index(drop=True)

def collect_roster(year):
    try:
        if year < 2002:
            player_nfld_df = _fill_pre_2002_roster(year)
        else:
            player_nfld_df = pd.read_parquet(f'https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{year}.parquet')
    except Exception as e:
        if year < find_year_for_season():
            return pd.DataFrame()
        # Stand in only for a file that is not published yet, so a network error still fails
        if not (isinstance(e, HTTPError) and e.code == 404):
            raise
        print(f'Cant get latest rosters for {year}...using latest player pull as week 1 data')
        players = collect_players()
        if not (players.rookie_season == year).any():
            raise ValueError(f'No roster file for {year} and the player list has no {year} rookies yet') from e
        players = players[players.last_season >= year - 1]  # the list holds every player ever
        player_nfld_df = players[['player_id', 'espn_id', 'pfr_id','birth_date','position', 'latest_team','status_abbr', 'status','years_of_experience','jersey_number','name']]
        player_nfld_df = player_nfld_df.rename(
            columns={
                'latest_team': 'team',
                'years_of_experience': 'years_exp',
                'status_abbr': 'status_description_abbr',
                'player_id': 'gsis_id',
                'name': 'full_name'
            })
        player_nfld_df['depth_chart_position'] = player_nfld_df['position']
        player_nfld_df['season'] = year
        player_nfld_df['week'] = 1

    player_nfld_df = team_id_repl(player_nfld_df)
    if player_nfld_df['week'].isnull().sum() > 0:
        player_nfld_df['week'] = 1
        player_nfld_df['week'] = player_nfld_df['week'].astype(int)
    player_nfld_df = player_nfld_df[[
        'season',
        'week',
        'team',
        'position',
        'depth_chart_position',
        'jersey_number',
        'birth_date',
        'status',
        'status_description_abbr',
        'gsis_id',
        'espn_id',
        'pfr_id',
        'full_name',
        # 'sportradar_id',
        # 'yahoo_id',
        # 'rotowire_id',
        # 'pff_id',
        # 'fantasy_data_id',
        # 'sleeper_id',
        'years_exp',
        # 'headshot_url',
        # 'ngs_position',
        # 'game_type',

        # 'football_name',
        # 'esb_id',
        # 'gsis_it_id',
        # 'smart_id',
    ]].rename(columns={'full_name': 'name', 'gsis_id': 'player_id'})
    player_nfld_df['jersey_number'] = player_nfld_df['jersey_number'].astype(str)
    player_nfld_df['jersey_number'] = player_nfld_df['jersey_number'].str.extract('(\d+)') # Only numeric jersey numbers
    player_nfld_df['jersey_number'] = player_nfld_df['jersey_number'].fillna(-1).astype(int) # Fill with -1 to avoid convert to float
    player_nfld_df['jersey_number'] = player_nfld_df['jersey_number'].astype(str) # Convert to string
    player_nfld_df['jersey_number'] = player_nfld_df['jersey_number'].replace("-1", np.nan) # Convert -1 to NaN

    player_nfld_df = player_nfld_df.loc[(
            (player_nfld_df.player_id.notnull()) & (player_nfld_df.birth_date.notnull()))].copy()
    player_nfld_df = player_nfld_df.drop(columns=['birth_date'])
    player_nfld_df = player_nfld_df.loc[player_nfld_df.player_id != ''].copy()
    player_nfld_df = player_nfld_df.rename(columns={'status_description_abbr': 'status_abbr'})
    player_nfld_df.status_abbr = player_nfld_df.status_abbr.fillna('N')
    player_nfld_df.status_abbr = player_nfld_df.status_abbr.apply(lambda x: x[0])
    player_nfld_df.status_abbr = player_nfld_df.status_abbr.replace(['W', 'E', 'I', 'N'], ['N', 'N', 'N', 'N'])
    player_nfld_df = player_nfld_df.reset_index().drop(columns='index')
    #player_nfld_df = player_nfld_df[player_nfld_df.week == 1].copy()
    player_nfld_df['position_group'] = player_nfld_df.position
    player_nfld_df.position_group = player_nfld_df.position_group.map(POSITION_MAPPER)
    player_nfld_df['high_pos_group'] = player_nfld_df.position_group
    player_nfld_df.high_pos_group = player_nfld_df.high_pos_group.map(HIGH_POSITION_MAPPER)
    return player_nfld_df

STARTER_COLUMNS = ['game_id', 'season', 'game_type', 'week', 'team', 'espn_id', 'starter', 'did_not_play']


def _team_games(season):
    return df_rename_fold(get_schedules([season], season_type=None), 'away_', 'home_')


def _starters_from_snaps(season):
    """
    Stand-in for seasons with no saved ESPN rosters: at least half of the unit's offensive or
    defensive snaps, plus the schedule's two quarterbacks. Rows for everyone else who played.
    """
    games = _team_games(season)
    keys = ['game_id', 'season', 'game_type', 'week', 'team']
    # Season rosters first, the all-time player list fills the ids they lack
    columns = ['player_id', 'pfr_id', 'espn_id']
    # reindex: collect_roster returns a table with no columns when a past season's file cannot be read
    ids = pd.concat([collect_roster(season).reindex(columns=columns), collect_players()[columns]], ignore_index=True)
    ids['espn_id'] = pd.to_numeric(ids['espn_id'], errors='coerce').astype('Int64')
    ids = ids[ids.espn_id.notnull()]

    # QB rows go first so the schedule's starter wins over a low snap share
    qbs = games[games.score.notnull() & games.qb_id.notnull()].merge(
        ids[ids.player_id.notnull()].drop_duplicates('player_id'), how='inner', left_on='qb_id', right_on='player_id'
    )
    qbs['starter'] = True
    frames = [qbs]

    snaps = read_parquet_or_none(f'https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{season}.parquet')
    if snaps is not None:
        # Join on season, week and team: get_schedules rewrites game_id
        snaps = team_id_repl(snaps)[['season', 'week', 'team', 'pfr_player_id', 'offense_pct', 'defense_pct']]
        snaps = snaps.merge(games[keys], how='inner', on=['season', 'week', 'team'])
        snaps = snaps.merge(ids[ids.pfr_id.notnull() & (ids.pfr_id != '')].drop_duplicates('pfr_id'),
                            how='inner', left_on='pfr_player_id', right_on='pfr_id')
        snaps['starter'] = (snaps.offense_pct >= 0.5) | (snaps.defense_pct >= 0.5)
        frames.append(snaps)

    df = pd.concat([frame[keys + ['espn_id', 'starter']] for frame in frames], ignore_index=True)
    df = df.drop_duplicates(['espn_id', 'season', 'week', 'team']).reset_index(drop=True)
    df['espn_id'] = df['espn_id'].astype(int).astype(str)  # to match nflverse
    df['starter'] = df['starter'].astype(bool)
    df['did_not_play'] = False
    return df[STARTER_COLUMNS]


def get_starters(season):
    df = read_parquet_or_none(f"https://github.com/theedgepredictor/event-data-pump/raw/main/rosters/football/nfl/{season}.parquet")
    if df is None or df.empty:
        return _starters_from_snaps(season)
    df = df.rename(columns={'player_id': 'espn_id', 'team_abbr': 'team'})
    df = team_id_repl(df)

    # Join to events for season and week
    events_df = _team_games(season)[
        ['game_id', 'season', 'game_type', 'week', 'team', 'espn']
    ].rename(columns={'espn': 'event_id'})

    df = events_df.merge(df, how='left', on=['event_id', 'team'])
    df = df[df.espn_id.notnull()].copy()
    df['starter'] = df.starter.astype(bool)
    df['did_not_play'] = df.did_not_play.astype(bool)
    df['espn_id'] = df['espn_id'].astype(int).astype(str) # to match nflverse
    return df[STARTER_COLUMNS]

def collect_depth_chart(season):
    try:
        data = pd.read_parquet(f'https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{season}.parquet')
        data = data.rename(columns={'club_code': 'team', 'depth_position': 'depth_chart_position', 'gsis_id': 'player_id'})
        data = team_id_repl(data)
        if 'week' not in data.columns:
            data = data.rename(columns={
                'pos_abb': 'depth_chart_position',
                'pos_rank':'depth_team',
                'pos_grp': 'formation'
            })
            data['season'] = season
            data['week'] = 1
            data['formation'] = data['formation'].map({
                "Base 4-3 D": "Defense",
                "Base 3-4 D": "Defense",
                "3WR 1TE": "Offense",
                "2WR 2TE": "Offense",
                "Special Teams": "Special Teams",
            })
            data = data.drop_duplicates(['player_id','formation'],keep='first')
        data = data[data.week.notnull()].copy()
        data.week = data.week.astype(int)
        data = data[[
            'player_id',
            'season',
            'team',
            'week',
            'depth_team',
            'formation',
            'depth_chart_position',
        ]]
        data['depth_team'] = data['depth_team'].astype(int)
        data = data.rename(columns={'depth_team':'depth_chart_rank','formation':'depth_formation'})
        return data
    except Exception as e:
        return pd.DataFrame()

def get_snap_counts(season):
    try:
        data = pd.read_parquet(f'https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{season}.parquet')
        data = team_id_repl(data)
        return data
    except Exception as e:
        return pd.DataFrame()

