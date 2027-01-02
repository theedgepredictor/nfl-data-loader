"""Build line-free, point-in-time matchup inputs from raw nflverse snapshots."""

import pandas as pd

from nfl_data_loader.api.sources.events.games.games import edge_game_ids, schedule_kickoff
from nfl_data_loader.utils.formatters.reformat_game_scores import score_clean
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl


IDENTITY = ["season", "week", "home_team", "away_team"]
TIMES = ["final_available_at", "pbp_available_at", "player_stats_available_at"]
WORKLOAD = ["attempts", "carries", "targets"]


def _utc(value):
    if pd.isna(value):
        return pd.NaT
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("availability and as_of timestamps must include a UTC offset")
    return stamp.tz_convert("UTC")


def _source_rows(source, games, season, fields, name):
    """Verify the provider key and any redundant identity fields against the schedule."""
    missing = set(["game_id", *fields]).difference(source.columns)
    if missing:
        raise ValueError(f"{name} is missing {sorted(missing)}")
    if "season" in source:
        source = source.loc[source.season.eq(season)]
    if "season_type" in source:
        source = source.loc[source.season_type.eq("REG")]
    identity = [column for column in IDENTITY if column in source]
    source = team_id_repl(source[["game_id", *fields, *identity]].copy())
    result = source.merge(games, on="game_id", how="left", suffixes=("_source", ""),
                          validate="many_to_one", indicator=True)
    if result["_merge"].ne("both").any():
        raise ValueError(f"{name} contains an unmatched nflverse game_id")
    for column in identity:
        if not result[column].eq(result[f"{column}_source"]).fillna(False).all():
            raise ValueError(f"{name} game_id conflicts with schedule {column}")
    return result


def _team_history(plays, sides):
    plays = plays.loc[plays.play_type.isin(["pass", "run"]) & plays.qb_dropback.isin([0, 1])].copy()
    plays["epa"] = pd.to_numeric(plays.epa)
    plays = plays.dropna(subset=["epa"])
    valid = (
        (plays.posteam.eq(plays.home_team) & plays.defteam.eq(plays.away_team))
        | (plays.posteam.eq(plays.away_team) & plays.defteam.eq(plays.home_team))
    )
    if not valid.fillna(False).all():
        raise ValueError("PBP teams conflict with exact schedule identity")
    if plays.play_id.isna().any() or plays.duplicated(["game_id", "play_id"]).any():
        raise ValueError("missing or duplicate PBP play identity")
    for role, column in (("offense", "posteam"), ("defense", "defteam")):
        for kind, dropback in (("pass", 1), ("rush", 0)):
            history = plays.loc[plays.qb_dropback.eq(dropback)].groupby(column)
            sides[f"{kind}_epa_{role}"] = sides.team.map(history.epa.mean())
            sides[f"{kind}_plays_{role}"] = sides.team.map(history.size()).fillna(0).astype("int64")
            sides[f"{kind}_games_{role}"] = sides.team.map(history.game_id.nunique()).fillna(0).astype("int64")
    defense = [f"{kind}_{stat}_defense" for kind in ("pass", "rush") for stat in ("epa", "plays", "games")]
    other_side = sides[["game_id", "team", *defense]].rename(
        columns={"team": "opponent", **{column: f"opp_{column}" for column in defense}}
    )
    sides = sides.merge(other_side, on=["game_id", "opponent"], validate="one_to_one")
    plays["available_at"] = plays[["final_available_at", "pbp_available_at"]].max(axis=1)
    observed = pd.concat([
        plays.groupby("posteam").available_at.max(), plays.groupby("defteam").available_at.max(),
    ]).groupby(level=0).max().to_dict()
    sides["last_pbp_available_at"] = pd.concat(
        [pd.to_datetime(sides[column].map(observed), utc=True) for column in ("team", "opponent")], axis=1
    ).max(axis=1)
    return sides


def _player_history(stats, sides):
    valid = (
        (stats.team.eq(stats.home_team) & stats.opponent_team.eq(stats.away_team))
        | (stats.team.eq(stats.away_team) & stats.opponent_team.eq(stats.home_team))
    )
    if not valid.fillna(False).all():
        raise ValueError("player stats teams conflict with exact schedule identity")
    if (stats.player_id.isna().any() or stats.player_id.astype("string").str.strip().eq("").any()
            or stats.duplicated(["game_id", "player_id"]).any()):
        raise ValueError("missing or duplicate player game identity")
    latest_time = stats.groupby("player_id").kickoff.transform("max")
    latest = stats.loc[stats.kickoff.eq(latest_time), ["player_id", "team"]].drop_duplicates()
    if latest.player_id.duplicated().any():
        raise ValueError("ambiguous latest team for player workload")
    stats = stats.merge(latest, on=["player_id", "team"], validate="many_to_one")
    stats["available_at"] = stats[["final_available_at", "player_stats_available_at"]].max(axis=1)
    for column in WORKLOAD:
        stats[column] = pd.to_numeric(stats[column]).astype("Int64")
        if stats[column].lt(0).any():
            raise ValueError(f"player workload {column} cannot be negative")
    history = stats.groupby(["player_id", "team"])
    totals = history[WORKLOAD].sum(min_count=1).where(history[WORKLOAD].count().eq(history.size(), axis=0))
    totals["history_games"] = history.size()
    totals["last_player_stats_available_at"] = history.available_at.max()
    return sides.drop(columns="is_home").merge(totals.reset_index(), on="team", how="inner")


def _schedule_slate(schedule, season, week, cutoff, reconstructed):
    required = {"game_type", "game_id", "espn", "gameday", "gametime", "home_score", "away_score", *IDENTITY}
    missing = required.difference(schedule.columns)
    if missing:
        raise ValueError(f"schedule is missing {sorted(missing)}")
    games = schedule.loc[schedule.season.eq(season) & schedule.game_type.eq("REG")].reset_index(drop=True)
    games = team_id_repl(games)
    if (games[["game_id", *IDENTITY]].isna().any().any() or games.game_id.duplicated().any()
            or games.duplicated(IDENTITY).any() or games.home_team.eq(games.away_team).any()):
        raise ValueError("missing or ambiguous schedule game identity")
    games["kickoff"] = schedule_kickoff(games)
    slate = games.loc[games.week.eq(week)].copy()
    if slate.empty or slate.kickoff.isna().any() or slate.kickoff.lt(cutoff).any():
        raise ValueError("target slate requires known kickoffs at or after as_of")
    slate["edge_game_id"] = edge_game_ids(slate)
    if slate.edge_game_id.isna().any():
        raise ValueError("target slate is missing a permanent Edge Predictor game ID")
    sides = pd.concat([
        slate.rename(columns={f"{side}_team": "team", f"{other}_team": "opponent"})
        [["edge_game_id", "game_id", "season", "week", "kickoff", "team", "opponent"]]
        .assign(is_home=side == "home")
        for side, other in (("home", "away"), ("away", "home"))
    ], ignore_index=True).sort_values(["kickoff", "game_id", "is_home"], ignore_index=True)
    sides["as_of"] = cutoff
    sides["availability_mode"] = "reconstructed" if reconstructed else "captured"
    return games, sides


def build_matchup(schedule, plays, player_stats, *, season, week, as_of, reconstructed=False):
    """Build season-to-date team and observed player inputs for one regular-season slate.

    Supply offset-aware per-game fact availability in the schedule. Missing
    times exclude their facts in captured mode. Reconstructed mode fills
    missing times with next Eastern midnight and labels the output.
    """
    cutoff = _utc(as_of)
    if pd.isna(cutoff):
        raise ValueError("as_of is required")
    games, sides = _schedule_slate(schedule, season, week, cutoff, reconstructed)
    games = score_clean(games)

    prior = games.loc[games.kickoff.lt(cutoff) & games.home_score.notna() & games.away_score.notna()].copy()
    proxy = None
    if reconstructed:
        next_day = pd.to_datetime(prior.gameday) + pd.Timedelta(days=1)
        proxy = next_day.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    for column in TIMES:
        if column not in games and not reconstructed:
            raise ValueError(f"captured availability requires schedule column {column}")
        values = prior[column].map(_utc) if column in prior else proxy
        prior[column] = pd.to_datetime(values, utc=True)
        if reconstructed:
            prior[column] = prior[column].fillna(proxy)

    metadata = games[["game_id", *IDENTITY, "kickoff"]].join(prior[TIMES])
    pbp = _source_rows(plays, metadata, season, ["play_id", "posteam", "defteam", "play_type", "qb_dropback", "epa"],
                       "PBP")
    stats = _source_rows(player_stats, metadata, season, ["player_id", "team", "opponent_team", *WORKLOAD],
                         "player stats")
    pbp = pbp.loc[pbp.final_available_at.lt(cutoff) & pbp.pbp_available_at.lt(cutoff)]
    stats = stats.loc[stats.final_available_at.lt(cutoff) & stats.player_stats_available_at.lt(cutoff)]
    return _team_history(pbp, sides), _player_history(stats, sides)
