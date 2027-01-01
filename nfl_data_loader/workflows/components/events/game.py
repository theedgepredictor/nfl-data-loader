import datetime
import pandas as pd

from nfl_data_loader.api.sources.events.elo.elo import get_qb_elo
from nfl_data_loader.api.sources.events.games.games import edge_game_ids, get_schedules
from nfl_data_loader.workflows.transforms.events.targets import event_targets
from nfl_data_loader.workflows.transforms.events.vegas_lines import make_cover_feature


class GameComponent:
    """
    Builds game-level feature stores, including rolling averages for EPA, points, Vegas lines, and Elo ratings.
    Used for event-based modeling and downstream analytics.
    """
    def __init__(self, load_seasons, season_type=None, *, schedule=None):
        """
        Initialize the GameComponent with seasons and season type.
        """
        self.load_seasons = load_seasons
        self.season_type = season_type
        self.schedule = schedule
        self.db = self.extract()
        self.df = self.run_pipeline()

    def extract(self):
        """
        Extracts all relevant game-level data for the given seasons.
        Returns a dictionary of DataFrames.
        """
        """
        Extracting play by play data, schedules, elo and weekly offensive and defensive player metrics (rolled up into total team metrics).
        Each of these data groups are extracted and loaded for the given seasons and filtered for the regular season
        :param load_seasons:
        :return:
        """
        print(f"    Loading schedule data {datetime.datetime.now()}")
        schedule = self.schedule if self.schedule is not None else get_schedules(self.load_seasons, self.season_type)
        elo = get_qb_elo(self.load_seasons, self.season_type, schedule=schedule)

        return {
            'games': schedule,
            'elo': elo,
        }

    def run_pipeline(self):
        """
        Main pipeline to process and merge game-level features.
        Returns a DataFrame of enriched game features.
        """
        df = self._game_pipeline()
        groups = [
            self._target_pipeline(),
            self._lines_pipeline()
        ]
        for group in groups:
            df = pd.merge(df, group, on=['home_team', 'away_team', 'season', 'week'], how='left')
        df = self._add_rolling_cover_pipeline(df.copy())
        df = self._add_elo_pipeline(df.copy())
        return df[[
            'edge_game_id',
            'home_team',
            'away_team',
            'season',
            'week',
            'home_rest',
            'away_rest',
            'actual_away_team_win',
            'actual_away_spread',
            'actual_point_total',
            'actual_away_team_covered_spread',
            'actual_under_covered',
            'actual_home_score',
            'actual_away_score',
            'spread_line',
            'total_line',
            'home_moneyline',
            'away_moneyline',
            'home_rolling_spread_cover',
            'away_rolling_spread_cover',
            'home_rolling_under_cover',
            'away_rolling_under_cover',
            'home_elo_pre',
            'home_elo_prob',
            'away_elo_pre',
            'away_elo_prob'
        ]]

    def _game_pipeline(self):
        """
        Internal pipeline for building game-level features (rolling stats, EPA, etc.).
        Returns a DataFrame of game features.
        """
        """

        :return:
        """

        games = self.db['games']
        df = games.assign(edge_game_id=edge_game_ids(games))[
            [
                'season',
                'week',
                'home_team',
                'away_team',
                'home_rest',
                'away_rest',
                'edge_game_id',
            ]
        ].copy().drop_duplicates(subset=['season', 'week', 'home_team', 'away_team']).reset_index(drop=True)
        df['game_id'] = df.apply(lambda x: f"{x['season']}_{x['week']}_{x['away_team']}_{x['home_team']}", axis=1)
        return df

    def _lines_pipeline(self):
        """
        Internal pipeline for processing Vegas lines and related features.
        Returns a DataFrame of Vegas line features.
        """
        df = self.db['games'][
            [
                'season',
                'week',
                'home_team',
                'away_team',
                'spread_line',
                'total_line',
                'away_moneyline',
                'home_moneyline',
            ]
        ].copy().drop_duplicates(subset=['season', 'week', 'home_team', 'away_team']).reset_index(drop=True)
        return df

    def _target_pipeline(self):
        """
        Internal pipeline for building target features for modeling.
        Returns a DataFrame of target features.
        """
        return event_targets(self.db['games'].copy())

    def _add_rolling_cover_pipeline(self, df):
        """
        Adds rolling cover features (e.g., rolling average Vegas cover) to the game DataFrame.
        """
        away_a, home_a = make_cover_feature(df, schedule_source=self.db['games'])
        df = df.merge(away_a, on=['season', 'week', 'away_team'], how='left').merge(home_a, on=['season', 'week', 'home_team'], how='left')
        return df

    def _add_elo_pipeline(self, df):
        """
        Adds Elo rating features to the game DataFrame.
        """
        df = df.merge(self.db['elo'], on=['season', 'week', 'away_team', 'home_team'], how='left')
        return df

