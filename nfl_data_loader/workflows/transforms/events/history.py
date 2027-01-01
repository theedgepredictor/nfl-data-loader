import numpy as np
import pandas as pd

from nfl_data_loader.api.sources.events.games.games import schedule_kickoff


TEAM_KEYS = ["team", "season", "week"]


class TeamHistory:
    """Resolve prior eligible games once for all team aggregates on the schedule spine."""

    def __init__(self, schedule):
        schedule = schedule.copy()
        dated = {"gameday", "gametime"}.issubset(schedule)
        if dated:
            schedule["kickoff"] = schedule_kickoff(schedule)
            # shortcut: use next Eastern midnight for undated finals until the feed supplies final timestamps.
            next_day = pd.to_datetime(schedule["gameday"]) + pd.Timedelta(days=1)
            available = next_day.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
            if "final_available_at" in schedule:
                available = pd.to_datetime(schedule["final_available_at"], format="mixed",
                                           utc=True, errors="coerce").fillna(available)
            schedule["available"] = available
        schedule["finished"] = schedule[["home_score", "away_score"]].notna().all(axis=1)
        columns = ["season", "week", "finished", * (["kickoff", "available"] if dated else [])]
        sides = pd.concat([
            schedule[[*columns, f"{side}_team"]].rename(columns={f"{side}_team": "team"})
            for side in ("home", "away")
        ], ignore_index=True).sort_values(["team", *(["kickoff"] if dated else []), "season", "week"])
        self.index = pd.MultiIndex.from_frame(sides[TEAM_KEYS])
        if not self.index.is_unique:
            raise ValueError("More than one scheduled game for a team in the same week")
        self.prior = {}
        for _, team in sides.groupby("team", sort=False):
            finals = team[team.finished]
            for row in team.itertuples():
                if dated:
                    eligible = finals[finals.kickoff.lt(row.kickoff) & finals.available.lt(row.kickoff)]
                else:
                    eligible = finals[finals.season.lt(row.season) |
                                      (finals.season.eq(row.season) & finals.week.lt(row.week))]
                self.prior[row.team, row.season, row.week] = pd.MultiIndex.from_frame(eligible[TEAM_KEYS])

    def evaluate(self, values, *, mode="mean"):
        """Evaluate weekly averages or the existing dynamic-span EPA and score EWMAs."""
        values = values.set_index(TEAM_KEYS).apply(pd.to_numeric, errors="coerce")
        result = []
        for key, eligible in self.prior.items():
            _, season, week = key
            if week != 1 and mode in {"mean", "score"}:
                eligible = eligible[eligible.get_level_values("season") == season]
            history = values.reindex(eligible)
            if mode == "mean":
                if week == 1:
                    history = history.tail(18 if season >= 2021 else 17)
                result.append(history.mean().to_numpy())
            elif history.empty:
                result.append(np.full(len(values.columns), np.nan))
            else:
                result.append(history.ewm(span=max(10, week), ignore_na=True).mean().iloc[-1].to_numpy())
        return pd.DataFrame(result, index=self.index, columns=values.columns).reset_index()
