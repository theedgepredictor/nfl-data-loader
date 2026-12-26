# nfl-data-loader

Python package (published to PyPI) that reads and merges public NFL data into pandas DataFrames.

## Where things live

- `nfl_data_loader/api/sources/`: one reader per source; `api/feature_stores/`: nfl-feature-store readers
- `nfl_data_loader/workflows/components/`: merged tables; `workflows/transforms/`: their steps
- `nfl_data_loader/schemas/`: column lists and mappings; `utils/`: season helpers, formatters
- `tests/`: tests, with sample files in `tests/samples/`
- `pyproject.toml`: dependencies and version

## Run and test

```bash
pip install -e ".[test]"
pytest tests
```

Publishing: a GitHub release triggers `.github/workflows/publish.yml`; `python release.py` publishes from a machine. Do either only when asked.

## Data rules

- No data is stored or generated in the repo apart from `tests/samples/`.
- Tests run offline: `tests/conftest.py` serves web reads from `tests/samples`. A test that reads a new address needs a sample and a route there.

## Conventions

- Readers return a DataFrame and usually take a season or list of seasons. `get_player_ids()` and `collect_combine()` take no arguments.
- Pass team columns through `team_id_repl` so team codes match across sources.
- Players are keyed by `player_id` (usually the GSIS id). Fantasy defenses use synthetic ids such as `00-ARI16022`. `espn_id` and `pfr_id` join to other sources.
- For optional files use `read_parquet_or_none`: only a 404 counts as missing, other errors raise.
- `game_id` differs by producer: `get_schedules` builds `season_week_home_away`; the feature store reader builds `season_week_away_home`. Join on season, week and team instead.
- Most components build `.df` in their constructor. Call `run_pipeline()` on `WeeklyPlayer` and `PlayerRatingComponent`, and `build_collections()` on `WeeklyBoxscoreComponent`.

## Domain docs

Single-context. Read GLOSSARY.md before naming things and use its words; read docs/adr/ if present.
