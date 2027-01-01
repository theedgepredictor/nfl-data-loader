import pandas as pd

from nfl_data_loader.api.sources.players.adv.fantasy.projections import T_ESPN_TO_PLAYERID
from nfl_data_loader.api.sources.players.general.players import get_player_ids
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl
from nfl_data_loader.utils.utils import read_parquet_or_none

# Columns and types returned, also used for a season with no Watson file
WATSON_SCHEMA = {
    'player_id': str,
    'espn_id': 'Int64',
    'season': 'Int64',
    'week': 'Int64',
    'current_rank': 'Int64',
    'opponent_name': 'string',
    'opposition_rank': 'Float64',
    'is_on_injured_reserve': 'string',
    'is_suspended': 'string',
    'is_on_bye': 'string',
    'is_free_agent': 'string',
    'projection_model_type': 'string',
    'projection_score': 'Float64',
    'projection_distribution_name': 'string',
    'projection_low_score': 'Float64',
    'projection_high_score': 'Float64',
    'projection_simulation_projection': 'Float64',
    'breakout_likelihood': 'Float64',
    'bust_likelihood': 'Float64',
    'play_with_injury_likelihood': 'Float64',
    'play_without_injury_likelihood': 'Float64',
    'data_timestamp': 'string',
    'injury_status_date': 'string',
}



def get_player_watson_projections(season, *, keep_observations=False):
        df = read_parquet_or_none(f'https://github.com/theedgepredictor/fantasy-data-pump/raw/main/processed/football/nfl/watson/{season}.parquet')
        if df is None:
            return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in WATSON_SCHEMA.items()})
        df = team_id_repl(df)
        p_id = get_player_ids()
        p_id = p_id[p_id.espn_id.notnull()][['espn_id', 'gsis_id']]
        p_id.espn_id = p_id.espn_id.astype(int)
        p_id_dict = p_id.set_index('espn_id').to_dict()['gsis_id']
        df = df.rename(columns={'player_id': 'espn_id'})
        df['player_id'] = df['espn_id'].map({**T_ESPN_TO_PLAYERID, **p_id_dict})

        df = df[list(WATSON_SCHEMA)]
        return df if keep_observations else df.drop_duplicates(['player_id','espn_id','season','week'])
