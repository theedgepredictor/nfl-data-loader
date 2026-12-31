import pandas as pd

from nfl_data_loader.workflows.transforms.general.averages import dynamic_window_ewma
from nfl_data_loader.workflows.transforms.general.general import make_avg_group_features


GAME_KEYS = ["season", "week", "home_team", "away_team"]
FINAL_SCORES = ["home_score", "away_score"]
SCORE_FEATURES = ["ewma_score_offense", "ewma_score_defense"]


def make_score_feature(schedule):
    """Build pregame score history from schedule finals, preserving week-one warmup."""
    finals = schedule.dropna(subset=FINAL_SCORES)
    keys = ["team", "season", "week"]
    date_columns = [name for name in ("gameday", "gametime") if name in finals]
    teams = pd.concat([
        finals[["season", "week", f"{side}_team", f"{side}_score", f"{opp}_score", *date_columns]]
        .rename(columns={f"{side}_team": "team", f"{side}_score": "offense", f"{opp}_score": "defense"})
        for side, opp in (("home", "away"), ("away", "home"))
    ], ignore_index=True).sort_values(["team", "season", *date_columns, "week"]).reset_index(drop=True)
    if teams.empty:
        return teams.reindex(columns=[*SCORE_FEATURES, *keys])

    for metric in ("offense", "defense"):
        feature = f"ewma_score_{metric}"
        for _, history in teams.groupby("team", sort=False):
            shifted = history.assign(epa_shifted=history[metric].shift())
            warmup = dynamic_window_ewma(shifted)
            for _, season in history.groupby("season", sort=False):
                score = dynamic_window_ewma(season.assign(epa_shifted=season[metric].shift()))
                first = score.index[0]
                if season.at[first, "week"] == 1:
                    score.at[first] = warmup.at[first]
                teams.loc[score.index, feature] = score

    return teams[[*SCORE_FEATURES, *keys]]


def make_qtr_score_group_features(plays, schedule):
    """Use game-wide quarter-end totals and reconcile them to a schedule final."""
    score = ["total_home_score", "total_away_score"]
    quarters = plays.dropna(subset=["qtr", *score]).sort_values("play_id")
    quarters = quarters.assign(qtr=quarters.qtr.clip(upper=5))
    quarters = quarters.groupby([*GAME_KEYS, "qtr"], as_index=False)[score].last()
    quarters = quarters.sort_values([*GAME_KEYS, "qtr"])
    periods = quarters.groupby(GAME_KEYS)["qtr"].transform("size")
    has_regulation = periods.ge(4) & quarters.groupby(GAME_KEYS)["qtr"].transform("max").eq(periods)
    quarters = quarters[has_regulation]
    ends = quarters.groupby(GAME_KEYS, as_index=False)[score].last()
    ends = ends.merge(schedule[[*GAME_KEYS, *FINAL_SCORES]].drop_duplicates(), on=GAME_KEYS)
    ends = ends.loc[ends[score[0]].eq(ends.home_score) & ends[score[1]].eq(ends.away_score), GAME_KEYS]
    quarters = quarters.merge(ends, on=GAME_KEYS, validate="many_to_one").sort_values([*GAME_KEYS, "qtr"])
    first = quarters.groupby(GAME_KEYS).cumcount().eq(0)
    points = quarters.groupby(GAME_KEYS)[score].diff().where(~first, quarters[score], axis=0)
    quarters[score] = points
    for team in ("home", "away"):
        opp = "away" if team == "home" else "home"
        rows = quarters[["season", "week", "qtr", f"{team}_team", f"{opp}_team"]].copy()
        rows = rows.rename(columns={f"{team}_team": "posteam", f"{opp}_team": "defteam"})
        rows["points"] = quarters[f"total_{team}_score"]
        rows["point_diff"] = rows.points - quarters[f"total_{opp}_score"]
        if team == "home":
            sides = rows
        else:
            sides = pd.concat([sides, rows], ignore_index=True)

    columns = pd.MultiIndex.from_product([["points", "point_diff"], [1, 2, 3, 4, 5]])
    index = ["season", "week", "posteam", "defteam"]
    table = sides.pivot(index=index, columns="qtr", values=["points", "point_diff"])
    table = table.reindex(columns=columns).fillna(0)
    table.columns = [f"q{quarter}_{metric}" for metric, quarter in table.columns]
    if table.empty:
        return pd.DataFrame(columns=["team", "season", "week", *[
            f"avg_{column}_{side}" for column in table for side in ("offense", "defense")
        ]])
    return make_avg_group_features(table.reset_index(), dict.fromkeys(table.columns, "mean"))
