import pandas as pd

from nfl_data_loader.api.sources.players.adv.fantasy import ranks


def test_pregame_ranking_windows_keep_week_one_and_ignore_late_reschedule(monkeypatch):
    shared = dict(
        fp_page="/nfl/rankings/ros-ppr-overall.php", id=2, mergename="Example Player",
        pos="WR", team="KC", ecr=7, sd=1, best=5, worst=9, player_owned_avg=1,
        player_owned_espn=1, player_owned_yahoo=1, rank_delta=0,
    )
    source = pd.DataFrame([
        dict(shared, scrape_date="2026-09-09"),
        dict(shared, scrape_date="2026-09-16"),
    ])
    ids = pd.DataFrame({"fantasypros_id": [2], "gsis_id": ["00-0000002"], "espn_id": [3]})
    schedule = pd.DataFrame({
        "season": [2026, 2026, 2026, 2026],
        "week": [1, 1, 2, 3],
        "gameday": ["2026-09-10", "2026-09-27", "2026-09-17", "2026-09-24"],
    })
    monkeypatch.setattr(ranks.pd, "read_parquet", lambda _: source)
    monkeypatch.setattr(ranks, "get_player_ids", lambda: ids)
    rows = ranks.get_fantasypros_ecr([2026], include_unmapped=True, schedule=schedule)
    assert rows.set_index("scrape_date").week.to_dict() == {"2026-09-09": 1, "2026-09-16": 2}
