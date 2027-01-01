import pandas as pd
from rapidfuzz import fuzz, process

from nfl_data_loader.api.sources.events.games.games import schedule_kickoff
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl
from nfl_data_loader.utils.utils import clean_player_names


KEYS = ["season", "week", "espn_id"]
TEAM_KEYS = ["season", "week", "team"]
PROJECTION_METADATA = {*KEYS, "player_id", "name", "position", "team"}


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
    ecr["espn_id"] = pd.to_numeric(ecr.espn_id, errors="coerce").astype("Int64")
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
        names = clean_player_names(pool["name"].fillna(""), lowercase=True)
        name = clean_player_names(pd.Series([row.mergename]), lowercase=True).iat[0]
        exact = names[names.eq(name)]
        if len(exact) == 1:
            ecr.at[row.Index, "espn_id"] = pool.at[exact.index[0], "espn_id"]
            continue
        if exact.empty and name:
            # Madden's team-constrained fallback uses token-sort similarity on names.
            matches = process.extract(name, names.to_dict(), scorer=fuzz.token_sort_ratio, score_cutoff=87, limit=2)
            if len(matches) == 1 and matches[0][1] >= 95:
                ecr.at[row.Index, "espn_id"] = pool.at[matches[0][2], "espn_id"]
                continue
            if matches:
                candidates = [(candidate, score, pool.at[index, "espn_id"]) for candidate, score, index in matches]
                print(f"    Fantasy ECR ambiguous {key} {row.mergename!r}: {candidates}")
        elif len(exact) > 1:
            candidate_ids = pool.loc[exact.index, "espn_id"].tolist()
            print(f"    Fantasy ECR ambiguous {key} {row.mergename!r}: ESPN IDs {candidate_ids}")
    report("ECR", "unmapped", ecr[ecr.espn_id.isna()])
    resolved = ecr[ecr.espn_id.notna()].merge(
        players[[*KEYS, "team", "player_id"]].rename(columns={"player_id": "espn_gsis"}),
        on=[*KEYS, "team"], how="left", validate="many_to_one"
    )
    conflicting = resolved.player_id.notna() & resolved.espn_gsis.notna() & resolved.player_id.ne(resolved.espn_gsis)
    report("ECR", "conflicting_gsis_id", resolved[conflicting])
    return resolved[~conflicting].drop(columns="espn_gsis")


def provider_timestamp(values):
    """Do not infer a timezone for a provider's naive timestamp."""
    has_offset = values.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False)
    return pd.to_datetime(values.where(has_offset), format="mixed", utc=True, errors="coerce")


def pregame_fantasy(projections, watson, ecr, schedule):
    """Join eligible observations to a unique player-week and its team kickoff."""
    if projections.empty:
        raise ValueError("No ESPN fantasy projection rows returned")
    schedule = schedule.assign(kickoff=schedule_kickoff(schedule))
    sides = pd.concat([
        schedule[["season", "week", f"{side}_team", "kickoff"]].rename(columns={f"{side}_team": "team"})
        for side in ("home", "away")
    ], ignore_index=True)
    sides = unique_observations(sides, TEAM_KEYS, "schedule")

    report("ESPN", "missing_provider_id", projections[projections.espn_id.isna()])
    candidates = projections.dropna(subset=["espn_id"]).merge(sides, on=TEAM_KEYS, how="left", validate="many_to_one")
    report("ESPN", "missing_team_kickoff", candidates[candidates.kickoff.isna()])
    candidates = candidates[candidates.kickoff.notna()].copy()
    timestamp = candidates.get("projection_observed_at", pd.Series(pd.NA, index=candidates.index))
    candidates["projection_observed_at"] = provider_timestamp(timestamp)
    eligible = candidates.projection_observed_at.lt(candidates.kickoff)
    report("ESPN", "untimed_or_late_projection", candidates[~eligible])
    timed = unique_observations(candidates[eligible], [*KEYS, "projection_observed_at"], "ESPN")
    timed = timed.sort_values("projection_observed_at").drop_duplicates(KEYS, keep="last")
    metadata = [col for col in candidates if col in PROJECTION_METADATA or col == "kickoff"]
    identities = unique_observations(candidates[~eligible][metadata], KEYS, "ESPN identity")
    identities = identities.merge(timed[KEYS], on=KEYS, how="left", indicator=True)
    identities = identities[identities.pop("_merge").eq("left_only")]
    players = pd.concat([timed, identities.reindex(columns=timed.columns)], ignore_index=True)
    report("ESPN", "missing_gsis", players[players.player_id.isna()])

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

    # The legacy Watson timestamp describes metadata only. The pump selects the
    # projection and classifiers independently, so their availability is unknown.
    report("Watson", "missing_payload_timestamps", watson)
    result = players.merge(watson.drop(columns="player_id").iloc[:0], on=KEYS, how="left", validate="one_to_one")
    result = result.merge(ecr, on=KEYS, how="left", validate="one_to_one")
    known_gsis = result.player_id.notna()
    conflicts = result.duplicated(["season", "week", "player_id"], keep=False) & known_gsis
    report("ESPN", "conflicting_gsis_id", result[conflicts])
    result = result[~conflicts].copy()
    report("ESPN", "published_player_rows", result)
    report("ESPN", "usable_projections", result[result.projected_points.notna()])
    report("ECR", "usable_rankings", result[result.ecr.notna()])
    report("Watson", "usable_projections", result[result.projection_score.notna()])
    return result
