"""Schedule-aligned team histories shared by the event transforms."""

import pandas as pd

from nfl_data_loader.api.sources.events.games.games import schedule_kickoff


KEYS = ["team", "season", "week"]


class TeamGameHistory:
    def __init__(self, schedule):
        kickoff = schedule_kickoff(schedule)
        # shortcut: use next Eastern midnight for undated finals, until the feed supplies final timestamps.
        next_day = pd.to_datetime(schedule.gameday, errors="coerce") + pd.Timedelta(days=1)
        available = next_day.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        if "final_available_at" in schedule:
            observed = schedule.final_available_at
            has_offset = observed.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False)
            final_time = pd.to_datetime(observed.where(has_offset), format="mixed", utc=True, errors="coerce")
            available = final_time.where(observed.notna(), available)
        available = available.where(available.gt(kickoff))
        finished = schedule[["home_score", "away_score"]].notna().all(axis=1)
        schedule = schedule.assign(kickoff=kickoff, available=available.where(finished))
        sides = pd.concat([
            schedule[["season", "week", f"{side}_team", "kickoff", "available"]]
            .rename(columns={f"{side}_team": "team"})
            for side in ("home", "away")
        ], ignore_index=True)
        if sides.duplicated(KEYS).any():
            raise ValueError("Ambiguous schedule for team, season and week")
        sides = sides.sort_values("kickoff").set_index(KEYS)
        self.prior = {}
        for _, games in sides.groupby(level="team", sort=False):
            for key, row in games.iterrows():
                eligible = games.kickoff.lt(row.kickoff) & games.available.lt(row.kickoff)
                self.prior[key] = games.index[eligible]

    def aggregate(self, values, *, method="mean"):
        values = values.set_index(KEYS)
        rows = []
        for key, prior in self.prior.items():
            _, season, week = key
            if method in ("mean", "score"):
                if week != 1:
                    prior = prior[prior.get_level_values("season") == season]
                elif method == "mean":
                    prior = prior[-(18 if season >= 2021 else 17):]
            # Do not publish a stale average while the latest game's statistics are missing.
            if prior.empty or prior[-1] not in values.index:
                rows.append([float("nan")] * len(values.columns))
                continue
            eligible = values.loc[prior[prior.isin(values.index)]]
            if method in ("score", "ewma"):
                rows.append(eligible.ewm(span=max(10, week)).mean().iloc[-1].tolist())
            elif method == "cover":
                rows.append([eligible[col].dropna().tail(10).mean() for col in eligible])
            else:
                rows.append(eligible.mean().tolist())
        index = pd.MultiIndex.from_tuples(list(self.prior), names=KEYS)
        return pd.DataFrame(rows, index=index, columns=values.columns).reset_index()

    def average_sides(self, offense, defense, *, method="mean"):
        sides = []
        for side, stats, team in (("offense", offense, "posteam"), ("defense", defense, "defteam")):
            values = stats.rename(columns={team: "team"})
            features = self.aggregate(values, method=method)
            sides.append(features.rename(columns={col: f"{col}_{side}" for col in features if col not in KEYS}))
        return sides[0].merge(sides[1], on=KEYS, validate="one_to_one")
