def event_targets(schedule):
    s = schedule[
        [
            'season',
            'week',
            'home_team',
            'away_team',
            'home_score',
            'away_score',
            'spread_line',
            'total_line',
        ]
    ].drop_duplicates(subset=['season', 'week', 'home_team', 'away_team']).reset_index(drop=True) \
        .assign(
        actual_away_team_win=lambda x: (x.home_score < x.away_score),
        actual_away_spread=lambda x: (x.home_score - x.away_score),
        actual_point_total=lambda x: (x.home_score + x.away_score),
    )
    finished = s['home_score'].notna() & s['away_score'].notna()
    s['actual_away_team_win'] = s['actual_away_team_win'].astype('boolean').where(finished)
    s['actual_away_team_covered_spread'] = (
        (s['away_score'] + s['spread_line'] >= s['home_score']).astype('boolean')
        .where(finished & s['spread_line'].notna())
    )

    # Calculate if the game covered the under
    s['actual_under_covered'] = (
        (s['home_score'] + s['away_score'] <= s['total_line']).astype('boolean')
        .where(finished & s['total_line'].notna())
    )
    s[['home_score', 'away_score']] = s[['home_score', 'away_score']].where(finished, axis=0)
    return s.rename(columns={
        'home_score':'actual_home_score',
        'away_score':'actual_away_score',
    }).drop(columns=['spread_line','total_line'])
