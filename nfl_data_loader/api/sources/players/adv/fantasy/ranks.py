import pandas as pd
from nfl_data_loader.api.sources.events.games.games import get_schedules, get_detailed_weeks_for_season
from nfl_data_loader.api.sources.players.adv.fantasy.projections import T_MERGENAME_TO_PLAYERID, T_ESPN_TO_PLAYERID
from nfl_data_loader.api.sources.players.general.players import get_player_ids

from nfl_data_loader.utils.utils import find_year_for_season
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl


def get_fantasypros_ecr(seasons, *, include_unmapped=False, schedule=None):
    url = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_fpecr.parquet"
    df = pd.read_parquet(url)

    pages = [
        '/nfl/rankings/ppr-cheatsheets.php',  ### fantasy preseason cheatsheet
        '/nfl/rankings/ros-ppr-overall.php',  ### fantasy weekly rankings for the rest of the season
        '/nfl/rankings/idp-cheatsheets.php',  ### IDP preseason cheatsheet
        '/nfl/rankings/ros-idp-overall.php',  ### IDP weekly rankings for the rest of the season
    ]

    df = df[df.fp_page.isin(pages)].copy()
    df['scrape_date'] = pd.to_datetime(df['scrape_date'])
    df['season'] = None
    ## Get unique scrape dates
    date_season_map = {}
    for date in df['scrape_date'].dt.date.unique():
        date_season_map[date.strftime('%Y-%m-%d')] = find_year_for_season(date)

    df['scrape_date'] = df['scrape_date'].dt.strftime('%Y-%m-%d')
    df['season'] = df['scrape_date'].map(date_season_map)
    df = df[df['season'].isin(seasons)].copy()

    ## Determine week number for each scrape_date in the season (for weekly data)
    df['scrape_date'] = pd.to_datetime(df['scrape_date'])
    ## Remove entries in March, April, May as these are offseason and not relevant
    df = df[~df.scrape_date.dt.month.isin([3, 4, 5])].copy()

    df['week'] = None
    date_week_map = {}
    for season in seasons:

        if schedule is None:
            detailed_weeks_map = get_detailed_weeks_for_season(season)
        else:
            days = schedule[schedule.season.eq(season)].assign(day=lambda games: pd.to_datetime(games.gameday))
            first = days.groupby('week').day.min().sort_index()
            next_start = days.week.map(first.shift(-1))
            # Keep the next slate's rankings in its own window if a game was postponed into it.
            in_slate = days[next_start.isna() | days.day.lt(next_start)]
            end = in_slate.groupby('week').day.max().reindex(first.index).fillna(first).cummax()
            start = end.shift().add(pd.Timedelta(days=1)).fillna(first.min() - pd.Timedelta(days=7))
            detailed_weeks_map = pd.DataFrame({'start_date': start, 'end_date': end}).reset_index().to_dict('records')
        for date in df['scrape_date'][df.season == season].copy().dt.date.unique():
            date_week_map[date.strftime('%Y-%m-%d')] = 0  # Default to week 0 if no match found (these are preweek entries so this is treated as preseason)
            for week in detailed_weeks_map:
                if week['start_date'] <= pd.Timestamp(date) <= week['end_date']:
                    date_week_map[date.strftime('%Y-%m-%d')] = week['week']
                    break
    df['scrape_date'] = df['scrape_date'].dt.strftime('%Y-%m-%d')
    df['week'] = df['scrape_date'].map(date_week_map)
    ## Preseason cheatsheet consensus
    df.loc[((df.fp_page.str.contains('cheatsheets')) & (df.week != 1)), 'week'] = 0
    ## Remove week 0 entries for weekly rankings as these are last seasons final rankings and not relevant
    df = df[~((df.fp_page.str.contains('overall')) & (df.week == 0))].copy()
    ## Save only the latest week 0 for each season as the preseason ranking
    preseason_df = df[(df.fp_page.str.contains('cheatsheets')) & (df.week == 0)].copy()
    preseason_df = preseason_df.sort_values(by=['season', 'scrape_date'], ascending=[True, False]).groupby(['season', 'id']).first().reset_index()
    weekly_df = df[~((df.fp_page.str.contains('cheatsheets')) & (df.week == 0))].copy()
    df = pd.concat([preseason_df, weekly_df], ignore_index=True)

    ids = get_player_ids()

    fp_join = ids[ids.fantasypros_id.notnull()][['fantasypros_id', 'gsis_id', 'espn_id']].rename(columns={'gsis_id': 'player_id'}).copy()
    fp_join['fantasypros_id'] = fp_join['fantasypros_id'].astype(int).astype(str)
    # fp_join = fp_join[fp_join.player_id.notnull()].copy()

    df = df[df['id'].notnull()].copy()
    df['id'] = df['id'].astype(int).astype(str)
    if include_unmapped:
        fp_join = fp_join.drop_duplicates()
        ambiguous = fp_join.loc[fp_join.fantasypros_id.duplicated(keep=False), 'fantasypros_id'].unique()
        conflicts = df[df.id.isin(ambiguous)]
        for season, count in conflicts.groupby('season').size().items():
            print(f"    Fantasy ECR season={season} ambiguous_provider_id: {count}")
        df = df[~df.id.isin(ambiguous)]
        fp_join = fp_join[~fp_join.fantasypros_id.isin(ambiguous)]
    df = df.merge(fp_join, left_on='id', right_on='fantasypros_id', how='left').drop(columns=['fantasypros_id', 'id'])

    # Select and return relevant columns
    df = df[[
        'player_id',
        'espn_id',
        'mergename',
        'fp_page',
        'season',
        'week',
        'pos',
        'team',
        'ecr',
        'sd',
        'best',
        'worst',
        'player_owned_avg',
        'player_owned_espn',
        'player_owned_yahoo',
        'rank_delta',
        'scrape_date'
    ]].reset_index(drop=True).sort_values(by=['fp_page', 'season', 'ecr', 'week'], ascending=[False, False, True, True])
    team_df = df[df.pos == 'DST'].copy()
    team_df['player_id'] = team_df['mergename'].map(T_MERGENAME_TO_PLAYERID)
    team_df['espn_id'] = team_df['player_id'].map({v: k for k, v in T_ESPN_TO_PLAYERID.items()})
    player_df = df[df.pos != 'DST'].copy()
    df = pd.concat([player_df, team_df], ignore_index=True)
    if include_unmapped:
        df = team_id_repl(df)
        df['espn_id'] = df['espn_id'].astype('Int64')
    else:
        df = df[df.espn_id.notnull()].copy().drop(columns=['team', 'pos'])
        df['espn_id'] = df['espn_id'].astype(int)

    if df[df.season==df.season.max()].week.max() ==0:
        df.loc[df.season==df.season.max(),'week'] = 1
    return df
