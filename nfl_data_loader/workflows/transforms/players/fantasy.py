import pandas as pd
from rapidfuzz import fuzz, process

from nfl_data_loader.api.sources.events.games.games import schedule_kickoff
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl


KEYS = ["season", "week", "espn_id"]
TEAM_KEYS = ["season", "week", "team"]
PROJECTION_METADATA = {*KEYS, "player_id", "name", "position", "team"}


def observed_at(values):
    # A timestamp without an offset has no reliable instant.
    values = values.astype("string")
    has_offset = values.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False)
    return pd.to_datetime(values.where(has_offset), format="mixed", utc=True, errors="coerce")


def report(source, reason, rows):
    for season, count in rows.groupby("season").size().items():
        print(f"    Fantasy {source} season={season} {reason}: {count}")


def unique_observations(rows, keys, source):
    distinct = rows.drop_duplicates()
    report(source, "identical_duplicates", rows.loc[rows.duplicated()])
    conflicts = distinct.duplicated(keys, keep=False)
    report(source, "conflicting_rows", distinct[conflicts])
    return distinct[~conflicts].copy()


def match_ecr(ecr, players):
    ecr = team_id_repl(ecr.copy())
    ecr["pos"] = ecr["pos"].replace({"DST": "D/ST"})
    by_gsis = players[[*TEAM_KEYS, "player_id", "espn_id"]].dropna(subset=["player_id"]).drop_duplicates()
    by_gsis = by_gsis[~by_gsis.duplicated([*TEAM_KEYS, "player_id"], keep=False)]
    ecr = ecr.merge(by_gsis.rename(columns={"espn_id": "mapped_espn_id"}),
                    on=[*TEAM_KEYS, "player_id"], how="left", validate="many_to_one")
    conflict = ecr.espn_id.notna() & ecr.mapped_espn_id.notna() & ecr.espn_id.ne(ecr.mapped_espn_id)
    report("ECR", "conflicting_provider_ids", ecr[conflict])
    ecr = ecr[~conflict].copy()
    ecr["espn_id"] = ecr.espn_id.fillna(ecr.pop("mapped_espn_id"))

    pools = players.groupby([*TEAM_KEYS, "position"], dropna=True)
    for row in ecr[ecr.espn_id.isna() & ecr.player_id.isna()].itertuples():
        key = (row.season, row.week, row.team, row.pos)
        if key not in pools.groups or not isinstance(row.mergename, str):
            continue
        pool = pools.get_group(key)
        names = pool["name"].fillna("").str.casefold().str.replace(r"[^\w\s]", "", regex=True)
        name = pd.Series([row.mergename]).str.casefold().str.replace(r"[^\w\s]", "", regex=True).iat[0]
        exact = names[names.eq(name)]
        if len(exact) == 1:
            ecr.at[row.Index, "espn_id"] = pool.at[exact.index[0], "espn_id"]
            continue
        if exact.empty and name:
            # Madden's team-constrained fallback uses token-sort similarity on names.
            matches = process.extract(name, names.to_dict(), scorer=fuzz.token_sort_ratio, score_cutoff=87, limit=2)
            if len(matches) == 1:
                ecr.at[row.Index, "espn_id"] = pool.at[matches[0][2], "espn_id"]
                continue
            if len(matches) > 1:
                print(f"    Fantasy ECR ambiguous {key} {row.mergename!r}: {matches}")
        elif len(exact) > 1:
            print(f"    Fantasy ECR ambiguous {key} {row.mergename!r}: {exact.tolist()}")
    report("ECR", "unmapped", ecr[ecr.espn_id.isna()])
    return ecr[ecr.espn_id.notna()]


def pregame_fantasy(projections, watson, ecr, schedule):
    """Join eligible observations to a unique player-week and its team kickoff."""
    schedule = schedule.assign(kickoff=schedule_kickoff(schedule))
    sides = pd.concat([
        schedule[["season", "week", f"{side}_team", "kickoff"]].rename(columns={f"{side}_team": "team"})
        for side in ("home", "away")
    ], ignore_index=True)
    sides = unique_observations(sides, TEAM_KEYS, "schedule")

    report("ESPN", "missing_provider_id", projections[projections.espn_id.isna()])
    players = unique_observations(projections.dropna(subset=["espn_id"]), KEYS, "ESPN")
    report("ESPN", "missing_gsis", players[players.player_id.isna()])
    players = players.merge(sides, on=TEAM_KEYS, how="left", validate="many_to_one")
    report("ESPN", "missing_team_kickoff", players[players.kickoff.isna()])
    players = players[players.kickoff.notna()].copy()
    timestamp = players.pop("projection_observed_at") if "projection_observed_at" in players else None
    observed = observed_at(pd.Series(timestamp, index=players.index))
    eligible = observed.lt(players.kickoff)
    report("ESPN", "untimed_or_late_projection", players[~eligible])
    projection_values = list(players.columns.difference([*PROJECTION_METADATA, "kickoff"]))
    players[projection_values] = players[projection_values].where(eligible, axis=0)

    ecr = match_ecr(ecr, players)
    ecr = ecr.merge(players[[*KEYS, "team", "kickoff"]], on=[*KEYS, "team"], how="left", validate="many_to_one")
    # A date-only observation could have been captured any time that day in Eastern time.
    day = pd.to_datetime(ecr.scrape_date, format="%Y-%m-%d", errors="coerce")
    ecr["_observed"] = (day + pd.Timedelta(days=1)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    ecr_ok = ecr._observed.le(ecr.kickoff)
    report("ECR", "missing_kickoff_or_ambiguous_or_late_date", ecr[~ecr_ok])
    ecr = unique_observations(ecr[ecr_ok], [*KEYS, "_observed"], "ECR")
    ecr = ecr.sort_values("_observed").drop_duplicates(KEYS, keep="last")
    ecr = ecr.drop(columns=["player_id", "pos", "team", "kickoff", "_observed"])

    watson = watson.drop(columns="player_id").merge(
        players[[*KEYS, "kickoff"]], on=KEYS, how="left", validate="many_to_one"
    )
    watson["_observed"] = observed_at(watson.data_timestamp)
    watson_ok = watson._observed.lt(watson.kickoff)
    report("Watson", "untimed_or_late_projection", watson[~watson_ok])
    watson = unique_observations(watson[watson_ok], [*KEYS, "_observed"], "Watson")
    watson = watson.sort_values("_observed").drop_duplicates(KEYS, keep="last").drop(columns=["kickoff", "_observed"])

    result = players.drop(columns="kickoff").merge(watson, on=KEYS, how="left", validate="one_to_one")
    result = result.merge(ecr, on=KEYS, how="left", validate="one_to_one")
    report("ESPN", "published_player_rows", result)
    report("ESPN", "usable_projections", result[result.projected_points.notna()])
    report("ECR", "usable_rankings", result[result.ecr.notna()])
    report("Watson", "usable_projections", result[result.projection_score.notna()])
    return result
