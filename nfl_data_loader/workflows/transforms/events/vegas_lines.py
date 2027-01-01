from nfl_data_loader.workflows.transforms.events.history import TeamGameHistory
from nfl_data_loader.utils.formatters.general import df_rename_fold


def make_cover_feature(schedule, *, schedule_source=None):
    """
    Calculate the cover feature for both the team (home or away) and whether the game went under.

    Parameters:
        schedule (DataFrame): DataFrame containing the schedule, scores, spread, and total line.

    Returns:
        DataFrame: DataFrame with added columns for rolling average of team covering and under cover.
    """
    schedule = schedule.copy()
    home, away = schedule['actual_home_score'], schedule['actual_away_score']
    finished = home.notna() & away.notna()
    spread = schedule['spread_line']
    total = schedule['total_line']
    schedule['away_team_covered'] = (away + spread >= home).where(finished & spread.notna())
    schedule['home_team_covered'] = (home - spread >= away).where(finished & spread.notna())
    schedule['under_covered'] = (home + away <= total).where(finished & total.notna())

    folded_df = schedule.drop(columns=['actual_away_team_win', 'actual_away_spread', 'actual_point_total','actual_away_team_covered_spread','actual_under_covered'])
    folded_df['ishome'] = folded_df['home_team']
    # Fold the DataFrame to treat home and away teams equally
    folded_df = df_rename_fold(folded_df, 'home_', 'away_')

    # Sort by team, season, and week
    folded_df = folded_df.sort_values(by=['team', 'season', 'week']).reset_index(drop=True)
    folded_df = folded_df.drop_duplicates(['season', 'week', 'team'])
    folded_df['ishome'] = folded_df['ishome'] == folded_df['team']

    def prior_rate(values):
        # Pending games and missing lines do not consume a slot in the ten-game history.
        return values.dropna().rolling(10, min_periods=1).mean().reindex(values.index).ffill().shift(1)

    if schedule_source is None:
        teams = folded_df.groupby('team', sort=False)
        folded_df['rolling_team_cover'] = teams['team_covered'].transform(prior_rate)
        folded_df['rolling_under_cover'] = teams['under_covered'].transform(prior_rate)
    else:
        keys = ['team', 'season', 'week']
        rates = TeamGameHistory(schedule_source).aggregate(
            folded_df[[*keys, 'team_covered', 'under_covered']].rename(columns={
                'team_covered': 'rolling_team_cover', 'under_covered': 'rolling_under_cover',
            }),
            method="cover",
        )
        folded_df = folded_df.merge(rates, on=keys, validate='one_to_one')
    home_a = folded_df[folded_df.ishome == True][['season', 'week', 'team', 'rolling_team_cover', 'rolling_under_cover']].rename(columns={'team': 'home_team', 'rolling_team_cover': 'home_rolling_spread_cover', 'rolling_under_cover': 'home_rolling_under_cover'})
    away_a = folded_df[folded_df.ishome == False][['season', 'week', 'team', 'rolling_team_cover', 'rolling_under_cover']].rename(columns={'team': 'away_team', 'rolling_team_cover': 'away_rolling_spread_cover', 'rolling_under_cover': 'away_rolling_under_cover'})
    return away_a, home_a