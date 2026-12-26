# nfl-data-loader

A Python package that reads NFL data from public files and returns it as pandas DataFrames, with components that merge and transform those sources into game, team and player tables.

## Data sources

Data is read over HTTPS when a function is called. The package stores none of it.

| Source | What is read | Module (under `nfl_data_loader/api`) |
|---|---|---|
| [nflverse](https://github.com/nflverse/nflverse-data) | schedules, play-by-play, play stats, weekly player stats, rosters, depth charts, snap counts, injuries, players, combine, Next Gen Stats, QBR | `sources/` |
| [dynastyprocess](https://github.com/dynastyprocess/data) | player id map, FantasyPros consensus rankings (ECR) | `sources/players/` |
| [greerreNFL/nfeloqb](https://github.com/greerreNFL/nfeloqb) | QB Elo, missing draft data | `sources/events/elo`, `sources/players/general` |
| [elo-rating](https://github.com/theedgepredictor/elo-rating) | team Elo | `sources/events/elo` |
| [event-data-pump](https://github.com/theedgepredictor/event-data-pump) | ESPN game rosters and starters | `sources/players/rosters` |
| [fantasy-data-pump](https://github.com/theedgepredictor/fantasy-data-pump) | fantasy projections, Watson projections | `sources/players/adv/fantasy` |
| [nfl-madden-data](https://github.com/theedgepredictor/nfl-madden-data) | Madden rating dataset, approximate value | `sources/players/adv/madden`, `sources/players/adv/av` |
| [nfl-feature-store](https://github.com/theedgepredictor/nfl-feature-store) | event, player and fantasy feature stores | `feature_stores/` |

Schedules start in 1999. Each other source covers whatever seasons it publishes.

## Layout

```
nfl_data_loader/
  api/sources/          one reader per source
  api/feature_stores/   readers for nfl-feature-store
  workflows/components/ GameComponent, TeamComponent, WeeklyPlayer, PlayerFantasyComponent, ...
  workflows/transforms/ the steps the components apply
  schemas/              column lists, position and team mappings, Madden attributes and archetypes
  utils/                season and week helpers, formatters
tests/                  offline tests and their sample files
```

## Install

```bash
pip install nfl-data-loader
```

Python 3.8 or later is declared; CI tests on 3.11. No environment variables are needed.

## Usage

```python
from nfl_data_loader.api.sources.events.games.games import get_schedules
from nfl_data_loader.api.sources.players.rosters.rosters import collect_roster
from nfl_data_loader.workflows.components.events.game import GameComponent

schedule = get_schedules([2024])          # regular season; season_type=None for all games
rosters = collect_roster(2024)            # one row per player per week
games = GameComponent([2023, 2024]).df    # results, lines, rest and QB Elo per game
```

- A "season" is the year it starts. `find_year_for_season()` returns the previous year from January through April.
- Team codes are normalised to one set (for example `OAK` to `LV`, `LA` to `LAR`).
- Some readers return an empty DataFrame when a file cannot be read; others raise. Check the reader you use.

## Develop and test

```bash
pip install -e ".[test]"
pytest tests
```

The tests answer every web address from `tests/samples`, so they need no network.

## Publishing

`.github/workflows/publish.yml` publishes to [PyPI](https://pypi.org/p/nfl-data-loader) when a GitHub release is created, or when run by hand. `.github/workflows/run_tests.yml` runs the tests on pull requests.

To publish from a machine with PyPI credentials configured, `python release.py` bumps the patch version in `pyproject.toml`, rebuilds `dist/` and uploads it. It needs `toml`, `build` and `twine`.
