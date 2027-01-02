"""Point-in-time team Elo using the established NFL Elo scoring rules."""

import math
import re

import pandas as pd

from nfl_data_loader.utils.formatters.reformat_team_name import repl
from nfl_data_loader.workflows.components.matchup import _schedule_slate, _utc


def _dated_input(info, cutoff):
    revision = info.get("revision", "")
    available = _utc(info.get("available_at"))
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or pd.isna(available) or available >= cutoff:
        raise ValueError("Elo seed and settings require pinned revisions and availability before as_of")
    return available


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Elo inputs must be finite numbers")
    return float(value)


def _expectations(home, away, neutral, hfa, width):
    diff = home - away + (0 if neutral else hfa)
    return diff, 1 / (math.pow(10, -diff / width) + 1), 1 / (math.pow(10, diff / width) + 1)


def _eligible_finals(games, cutoff, reconstructed):
    if "final_available_at" not in games and not reconstructed:
        raise ValueError("captured Elo requires schedule column final_available_at")
    finals = games.loc[games.kickoff.lt(cutoff) & games.home_score.notna() & games.away_score.notna()].copy()
    available = pd.to_datetime(finals.get("final_available_at", pd.Series(index=finals.index, dtype=object))
                               .map(_utc), utc=True)
    if reconstructed:
        next_day = pd.to_datetime(finals.gameday) + pd.Timedelta(days=1)
        available = available.fillna(next_day.dt.tz_localize("America/New_York").dt.tz_convert("UTC"))
    finals = finals.assign(final_available_at=available)
    finals = finals.loc[finals.final_available_at.lt(cutoff)]
    if finals.final_available_at.le(finals.kickoff).any():
        raise ValueError("a final must be available after its kickoff")
    scores = finals[["home_score", "away_score"]].apply(pd.to_numeric)
    if not (scores.ge(0) & scores.mod(1).eq(0)).all().all():
        raise ValueError("eligible Elo finals require nonnegative whole-number scores")
    finals[scores.columns] = scores
    return finals.sort_values(["kickoff", "game_id"])


def build_team_elo(schedule, *, seed, settings, season, week, as_of, reconstructed=False):
    """Build both scheduled sides with preseason seed, eligible finals, and coverage."""
    cutoff = _utc(as_of)
    if pd.isna(cutoff):
        raise ValueError("as_of is required")
    games, sides = _schedule_slate(schedule, season, week, cutoff, reconstructed)
    if sides.kickoff.le(cutoff).any():
        raise ValueError("Elo cutoff must strictly precede slate kickoffs")
    seed_time = _dated_input(seed, min(cutoff, games.kickoff.min()))
    _dated_input(settings, cutoff)
    if seed["season"] != season - 1:
        raise ValueError("Elo requires a prior-season closing seed")

    k, hfa, width, mean, revert = (
        _number(settings[name]) for name in ("k", "hfa", "width", "mean", "revert")
    )
    if width <= 0 or k <= 0 or not 0 <= revert <= 1:
        raise ValueError("Elo settings require positive width and k, and revert between 0 and 1")

    ratings = {}
    for team, rating in seed["ratings"].items():
        team = repl.get(team, team)
        if not re.fullmatch(r"[A-Z]{2,3}", team) or team in ratings:
            raise ValueError("Elo seed teams must be unique normalized team codes")
        rating = _number(rating)
        ratings[team] = rating - (rating - mean) * revert

    finals = _eligible_finals(games, cutoff, reconstructed)
    relevant = games.loc[games.week.eq(week) | games.game_id.isin(finals.game_id)]
    if "location" not in relevant or not relevant.location.isin(["Home", "Neutral"]).all():
        raise ValueError("Elo requires Home or Neutral location for eligible finals and slate games")
    eligible = pd.concat([finals.home_team, finals.away_team]).value_counts()
    applied = dict.fromkeys(ratings, 0)
    last_final = {}

    for game in finals.itertuples(index=False):
        home, away = game.home_team, game.away_team
        if home not in ratings or away not in ratings:
            continue
        diff, home_prob, _ = _expectations(ratings[home], ratings[away], game.location == "Neutral", hfa, width)
        margin = game.home_score - game.away_score
        result = 1 if margin > 0 else 0 if margin < 0 else 0.5
        denominator = 1 if margin == 0 else math.copysign(1, margin) * diff * 0.001 + 2.2
        if denominator == 0:
            raise ValueError("Elo margin multiplier is undefined")
        multiplier = math.log(max(abs(margin), 1) + 1) * (2.2 / denominator)
        shift = (k * multiplier) * (result - home_prob)
        ratings[home] += shift
        ratings[away] -= shift
        available = max(game.final_available_at, last_final.get(home, seed_time), last_final.get(away, seed_time))
        last_final[home] = last_final[away] = available
        applied[home] += 1
        applied[away] += 1

    probabilities = {}
    for game in games.loc[games.week.eq(week)].itertuples(index=False):
        home, away = game.home_team, game.away_team
        if home in ratings and away in ratings:
            _, home_prob, away_prob = _expectations(ratings[home], ratings[away], game.location == "Neutral", hfa, width)
            probabilities[game.game_id, home] = home_prob
            probabilities[game.game_id, away] = away_prob
    sides["elo_pre"] = sides.team.map(ratings).astype("float64")
    sides["elo_prob"] = [probabilities.get(key, math.nan) for key in zip(sides.game_id, sides.team)]
    sides["eligible_finals"] = sides.team.map(eligible).fillna(0).astype("int64")
    sides["applied_finals"] = sides.team.map(applied).fillna(0).astype("int64")
    sides["last_final_available_at"] = pd.to_datetime(sides.team.map(last_final), utc=True)
    return sides
