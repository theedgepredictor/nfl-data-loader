"""Publishable team Play Value using the model store's established team calculation."""

import math
import re

import numpy as np
import pandas as pd

from nfl_data_loader.api.sources.events.games.games import schedule_kickoff
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl
from nfl_data_loader.workflows.components.matchup import _schedule_slate, _utc
from nfl_data_loader.workflows.components.team_elo import _eligible_finals


TEAMS = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
         "LAR", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"]
AT = {t: i for i, t in enumerate(TEAMS)}
PARTS = ["success", "big", "loss", "interception", "fumble", "fumble_lost", "red_success", "red_big", "touchdown"]
SITUATION = ["down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining", "score_differential"]
KICKS = ["field_goal", "extra_point", "kickoff", "punt"]
FEATURES = [f"{kind}_{part}" for kind in ("pass", "run") for part in PARTS]
KICK_WEIGHTS = [f"{role}_{kind}" for role in ("k", "r") for kind in KICKS]
PLAY_FIELDS = [
    "game_id", "play_id", "posteam", "defteam", "play_type", *SITUATION, "yards_gained", "interception",
    "fumble", "fumble_lost", "qb_dropback", "qb_kneel", "qb_spike", "two_point_attempt", "touchdown",
    "penalty_type", "penalty_yards", "epa", "kick_distance",
]
KEY = ["season", "week", "game_id", "posteam", "defteam", "home_team"]


def _scrimmage(p):
    """Runs, passes and sacks. Pass interference by the defense counts as a completed pass for its yards and a first down."""
    dpi = (p.play_type == "no_play") & (p.penalty_type == "Defensive Pass Interference") & p.penalty_yards.notna()
    eligible = ((p.play_type.isin(["pass", "run"]) | dpi) & p.down.notna() & p.ydstogo.gt(0)
                & p.qb_kneel.ne(1) & p.qb_spike.ne(1) & p.two_point_attempt.ne(1))
    s = p.loc[eligible].copy()
    if np.isinf(s[["yards_gained", "penalty_yards"]].to_numpy(float)).any():
        raise ValueError("Play Value scrimmage yardage must be finite when present")
    d = s["free_first"] = dpi.loc[s.index]
    s.loc[d, "yards_gained"], s.loc[d, "qb_dropback"] = s.penalty_yards[d], 1
    s["is_pass"] = ((s.qb_dropback == 1) | (s.play_type == "pass")).astype("int8")
    return _score(s)


def _score(s):
    """The published idea: 45% of the yards needed on first down, 60% on second, all of them on third and fourth is one point."""
    g, need = s.yards_gained.fillna(0).to_numpy(float), s.ydstogo.to_numpy(float)
    part = np.select([s.down == 1, s.down == 2], [.45, .6], 1.) * need
    made = s.free_first.to_numpy(bool)
    # falling short on third or fourth down earns less than its share of the yards: 8 of 10 is worth 0.54
    s["success"] = np.where(made | (g >= part), 1, np.clip(g / part, 0, 1) * np.where(s.down >= 3, .675, 1))
    # bonus on top of the one point: up to 2 at 10 yards, 3 at 20, 4 at 40, only when the yards make a first down
    s["big"] = np.where(made | (g >= need), np.interp(g, [3, 10, 20, 40], [0, 2, 3, 4]), 0)
    s["loss"] = np.clip(-g / 3, 0, 1)
    for c in ("interception", "fumble", "fumble_lost", "touchdown"):
        s[c] = s[c].fillna(0).astype(float)
    s.loc[(s.interception == 1) | (s.fumble_lost == 1), "touchdown"] = 0  # the other side's touchdown
    red = s.yardline_100 <= 20
    s["red_success"], s["red_big"] = s.success * red, s.big * red
    return s


def _sides(g):
    """Row numbers of the offense and defense, and which side is at home."""
    return g.posteam.map(AT).to_numpy(), g.defteam.map(AT).to_numpy(), np.select([g.home_team == "", g.posteam == g.home_team], [0, .5], -.5)


def _split(who, y, n, lam):
    o, d, home = who
    # each row has four entries: the offense, the defense, the league average and home field, so sum those instead of a wide matrix
    at = np.stack([o, 32 + d, np.full(len(o), 64), np.full(len(o), 65)], 1)
    x = np.stack([np.ones(len(o))] * 3 + [home], 1)
    A = np.bincount((at[:, :, None] * 66 + at[:, None, :]).ravel(), ((x[:, :, None] * x[:, None, :]) * n[:, None, None]).ravel(), 66 * 66).reshape(66, 66)
    B = np.stack([np.bincount(at.ravel(), (x * (n * c)[:, None]).ravel(), 66) for c in y.T], 1)
    b = np.linalg.solve(A + np.diag([lam] * 64 + [1e-6, 1e-3]), B)
    return b[:32], b[32:64], b[64:]


def _parameters(settings, cutoff, reconstructed):
    for source in (settings, settings["weights"], settings["baseline"]):
        available = _utc(source["available_at"])
        if (not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", source["revision"]) or pd.isna(available)
                or (available >= cutoff and not reconstructed)):
            raise ValueError("Play Value settings require pinned revisions and captured availability before as_of")
    for fit in (settings["weights"], settings["baseline"]):
        trained = _utc(fit["training_cutoff"])
        if pd.isna(trained) or trained >= min(cutoff, _utc(fit["available_at"])):
            raise ValueError("Play Value calibration requires a training cutoff before availability and as_of")

    half, summer, lam, lam_kick = (settings[k] for k in ("half", "summer", "lam", "lam_kick"))
    play = [settings["weights"]["play"][c] for c in FEATURES]
    kick = [settings["weights"]["kick"][c] for c in KICK_WEIGHTS]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in [half, summer, lam, lam_kick, *play, *kick]):
        raise ValueError("Play Value parameters must be finite numbers")
    if not (half > 0 and 0 < summer <= 1 and lam > 0 and lam_kick > 0):
        raise ValueError("Play Value decay and regularization must be positive")
    return half, summer, lam, lam_kick, np.array(play), np.array(kick)


def _history(schedule, plays, season, week, cutoff, reconstructed):
    # Include prior playoffs and one extra season for the oldest kick reference.
    games = team_id_repl(schedule.loc[
        schedule.season.between(season - 3, season) & (schedule.season.lt(season) | schedule.week.lt(week))
    ].reset_index(drop=True))
    games["kickoff"] = schedule_kickoff(games)
    if games.game_id.isna().any() or games.game_id.duplicated().any():
        raise ValueError("missing or ambiguous Play Value history game identity")
    finals = _eligible_finals(games, cutoff, reconstructed)
    if "pbp_available_at" not in games and not reconstructed:
        raise ValueError("captured Play Value requires schedule column pbp_available_at")
    available = pd.to_datetime(finals.get(
        "pbp_available_at", pd.Series(index=finals.index, dtype=object)
    ).map(_utc), utc=True)
    if reconstructed:
        proxy = (pd.to_datetime(finals.gameday) + pd.Timedelta(days=1)).dt.tz_localize("America/New_York")
        available = available.fillna(proxy.dt.tz_convert("UTC"))
    eligible = finals.assign(pbp_available_at=available).loc[available.lt(cutoff)].copy()
    if eligible.pbp_available_at.le(eligible.kickoff).any():
        raise ValueError("play facts must be available after kickoff")
    eligible["available_at"] = eligible[["final_available_at", "pbp_available_at"]].max(axis=1)

    missing = set(PLAY_FIELDS + ["season", "week", "home_team"]).difference(plays.columns)
    if missing:
        raise ValueError(f"Play Value PBP is missing {sorted(missing)}")
    plays = plays.loc[plays.game_id.isin(eligible.game_id) & plays.posteam.notna() & plays.defteam.notna(),
                      PLAY_FIELDS + ["season", "week", "home_team"]]
    plays = team_id_repl(plays).merge(
        eligible[["game_id", "season", "week", "home_team", "away_team", "location", "available_at"]],
        on="game_id", validate="many_to_one", suffixes=("_source", ""),
    )
    for column in ("season", "week", "home_team"):
        if not plays[column].eq(plays[f"{column}_source"]).fillna(False).all():
            raise ValueError(f"Play Value PBP conflicts with schedule {column}")
    valid = ((plays.posteam.eq(plays.home_team) & plays.defteam.eq(plays.away_team))
             | (plays.posteam.eq(plays.away_team) & plays.defteam.eq(plays.home_team)))
    if not (valid & plays.posteam.isin(AT) & plays.defteam.isin(AT)
            & plays.location.isin(["Home", "Neutral"])).all():
        raise ValueError("Play Value PBP teams or location conflict with the schedule")
    if plays.play_id.isna().any() or plays.duplicated(["game_id", "play_id"]).any():
        raise ValueError("missing or duplicate Play Value play identity")
    if not reconstructed and not eligible.game_id.isin(plays.game_id).all():
        raise ValueError("Play Value PBP is missing games declared available before as_of")
    plays.loc[plays.location.eq("Neutral"), "home_team"] = ""
    return plays.sort_values(["season", "game_id", "play_id"]), finals, eligible


def _scrimmage_games(plays, models, weights):
    scored = _scrimmage(plays)
    if scored.empty:
        return scored.assign(is_pass=pd.Series(dtype=int)), pd.DataFrame()
    situation = scored[SITUATION].astype("float32")
    for part in PARTS:
        scored[part] = (scored[part] - models[part].predict(situation, num_threads=2)).astype("float32")
    if not np.isfinite(scored[PARTS].to_numpy()).all():
        raise ValueError("Play Value scored parts must be finite")
    games = scored.groupby(KEY).size().rename("n").to_frame()
    for kind, is_pass in (("pass", 1), ("run", 0)):
        groups = scored.loc[scored.is_pass.eq(is_pass)].groupby(KEY)
        games[f"n_{kind}"] = groups.size()
        games[[f"{kind}_{c}" for c in PARTS]] = groups[PARTS].sum()
    games = games.fillna(0).reset_index()
    games["run_interception"] = 0.0
    weighted = games[FEATURES].to_numpy() * weights
    games["v"], games["v_pass"], games["v_run"] = (
        weighted.sum(1), weighted[:, :len(PARTS)].sum(1), weighted[:, len(PARTS):].sum(1)
    )
    return scored, games


def _kick_games(plays, season, weights):
    kicks = plays.loc[plays.play_type.isin(KICKS) & plays.epa.notna()].copy()
    spot = np.where(kicks.play_type.eq("field_goal"), kicks.kick_distance.fillna(kicks.yardline_100 + 18),
                    kicks.yardline_100.fillna(35))
    if np.isinf(spot).any() or not np.isfinite(kicks.epa.to_numpy(float)).all():
        raise ValueError("Play Value kick spots and EPA must be finite when present")
    kicks["bin"] = spot // np.where(kicks.play_type.eq("field_goal"), 4, 10)
    kicks = kicks.dropna(subset=["bin"])
    if kicks.empty:
        return kicks.iloc[:0], pd.DataFrame(), pd.NaT

    key = ["play_type", "bin"]
    adjusted, references = [], []
    for year, current in kicks.loc[kicks.season.ge(season - 2)].groupby("season"):
        by_week = current.groupby([*key, "week"]).epa.agg(["sum", "size"])
        cumulative = by_week.sort_index().groupby(level=key).cumsum().reset_index()
        previous = kicks.loc[kicks.season.eq(year - 1)]
        previous = previous.merge(current[key].drop_duplicates(), on=key, validate="many_to_one")
        references.append(previous.available_at.max())
        prior = previous.groupby(key).epa.mean().rename("old")
        cumulative = cumulative.merge(prior.reset_index(), on=key, how="left")
        old = cumulative.old.fillna(cumulative["sum"] / cumulative["size"])
        cumulative["usual"] = (cumulative["sum"] + 20 * old) / (cumulative["size"] + 20)
        current = current.merge(cumulative[[*key, "week", "usual"]], on=[*key, "week"], validate="many_to_one")
        adjusted.append(current.assign(gain=current.epa - current.usual))
    if not adjusted:
        return kicks.iloc[:0], pd.DataFrame(), pd.NaT
    adjusted = pd.concat(adjusted, ignore_index=True)
    sums = adjusted.pivot_table(index=KEY, columns="play_type", values="gain", aggfunc="sum")
    sums = sums.reindex(columns=KICKS).fillna(0).reset_index()
    own = sums.assign(team=sums.posteam, st=sums[KICKS].to_numpy() @ weights[:4])
    opp = sums.assign(team=sums.defteam, st=sums[KICKS].to_numpy() @ weights[4:])
    games = pd.concat([own, opp]).groupby(["season", "week", "game_id", "team"], as_index=False).st.sum()
    return adjusted, games, pd.Series(references, dtype="datetime64[ns, UTC]").max()


def _decay(games, season, week, half, summer):
    years = season - games.season.to_numpy()
    weeks = years * 22 + week - games.week.to_numpy()
    return .5 ** (weeks / half) * summer ** years


def build_team_play_value(schedule, plays, *, settings, models, season, week, as_of, reconstructed=False):
    """Rate all scheduled team sides from the same eligible history and pregame cutoff."""
    cutoff = _utc(as_of)
    if pd.isna(cutoff):
        raise ValueError("as_of is required")
    _, sides = _schedule_slate(schedule, season, week, cutoff, reconstructed)
    if sides.kickoff.le(cutoff).any():
        raise ValueError("Play Value cutoff must strictly precede slate kickoffs")
    half, summer, lam, lam_kick, play_weights, kick_weights = _parameters(settings, cutoff, reconstructed)

    history, finals, dated_plays = _history(schedule, plays, season, week, cutoff, reconstructed)
    for label, eligible in (("rating", finals.loc[finals.season.ge(season - 2)]),
                            ("kick_reference", finals.loc[finals.season.eq(season - 3)])):
        has_date = eligible.game_id.isin(dated_plays.game_id)
        has_plays = eligible.game_id.isin(history.game_id)
        for name, games_in_sample in (
            ("eligible_finals", eligible),
            ("finals_without_dated_pbp", eligible.loc[~has_date]),
            ("dated_pbp_games_without_plays", eligible.loc[has_date & ~has_plays]),
        ):
            counts = pd.concat([games_in_sample.home_team, games_in_sample.away_team]).value_counts()
            sides[f"{label}_{name}"] = sides.team.map(counts).fillna(0).astype("int64")
    scored, games = _scrimmage_games(history.loc[history.season.ge(season - 2)], models, play_weights)
    kicks, kick_games, kick_reference_at = _kick_games(history, season, kick_weights)

    for suffix, sample in (("", scored), ("_pass", scored.loc[scored.is_pass.eq(1)]),
                           ("_run", scored.loc[scored.is_pass.eq(0)])):
        for role, team_col in (("off", "posteam"), ("def", "defteam")):
            grouped = sample.groupby(team_col)
            sides[f"plays_{role}{suffix}"] = sides.team.map(grouped.size()).fillna(0).astype("int64")
            sides[f"games_{role}{suffix}"] = sides.team.map(grouped.game_id.nunique()).fillna(0).astype("int64")
            sides[f"pv_{role}{suffix}"] = np.nan

    if not games.empty:
        who = _sides(games)
        decay = _decay(games, season, week, half, summer)
        for suffix in ("", "_pass", "_run"):
            count = games[f"n{suffix}"].to_numpy(float).clip(1)
            value = games[f"v{suffix}"].to_numpy(float)[:, None] / count[:, None]
            off, defense, _ = _split(who, value, count * decay, lam)
            for role, rating in (("off", off), ("def", defense)):
                centered = pd.Series(rating[:, 0] - rating.mean(), index=TEAMS)
                sides[f"pv_{role}{suffix}"] = sides.team.map(centered).where(sides[f"plays_{role}{suffix}"].gt(0))

    team_kicks = pd.concat([kicks.assign(team=kicks.posteam), kicks.assign(team=kicks.defteam)]).groupby("team")
    sides["plays_st"] = sides.team.map(team_kicks.size()).fillna(0).astype("int64")
    sides["games_st"] = sides.team.map(team_kicks.game_id.nunique()).fillna(0).astype("int64")
    sides["pv_st"] = np.nan
    if not kick_games.empty:
        indexed = kick_games.team.map(AT).to_numpy()
        decay = _decay(kick_games, season, week, 2 * half, summer)
        st = np.bincount(indexed, kick_games.st * decay, len(TEAMS)) / (
            np.bincount(indexed, decay, len(TEAMS)) + lam_kick
        )
        sides["pv_st"] = sides.team.map(pd.Series(st - st.mean(), index=TEAMS)).where(sides.plays_st.gt(0))
    sides["pv_total"] = sides.pv_off - sides.pv_def + sides.pv_st

    # Ratings share fitted league effects and centering, including the kick reference.
    last_scrimmage = pd.Series(scored.available_at.max(), index=sides.index, dtype="datetime64[ns, UTC]")
    last_kick = pd.Series([kicks.available_at.max(), kick_reference_at], dtype="datetime64[ns, UTC]").max()
    last_special_teams = pd.Series(last_kick, index=sides.index, dtype="datetime64[ns, UTC]")
    sides["last_play_value_available_at"] = pd.concat([
        last_scrimmage.where(sides[["pv_off", "pv_def"]].notna().any(axis=1)),
        last_special_teams.where(sides.pv_st.notna()),
    ], axis=1).max(axis=1)
    return sides
