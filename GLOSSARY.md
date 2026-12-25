# NFL Data Loading

Brings public NFL data from several providers together under shared keys for games, teams and players.

## Language

### Games

**Season**:
An NFL year, named for the calendar year in which it starts.

**Week**:
A numbered round of games within a **Season**.

**Spread line**:
The sportsbook's expected point margin for a game.
_Avoid_: Spread

**Total line**:
The sportsbook's expected combined score of a game.
_Avoid_: Over/under

**Elo**:
A rating of a team or quarterback's strength going into a game, updated by results.

### Players

**Player ID**:
The league's GSIS identifier, the primary key for a player.
_Avoid_: gsis_id

**Position group**:
A family of related positions, such as quarterback or offensive line.

**High position group**:
The unit a **Position group** belongs to: offense, defense or special teams.

**Starter**:
A player who began the game, or is taken to have from a large share of his unit's snaps.

**Snap count**:
The number of plays a player was on the field for.

**Depth chart**:
A team's ranking of its players at each position.

**Declared inactive**:
A player ruled out of a game before kickoff.

**Playerverse status**:
What a player's week amounted to: played, injured, rostered, retired or free agent.

### Ratings and projections

**Madden rating**:
A player's skill score from the Madden video game for a **Season**.

**Approximate value**:
Pro Football Reference's single number for a player's contribution over a **Season**.
_Avoid_: AV score

**Projection**:
An expected fantasy point total and stat line for a player in a week.

**ECR**:
FantasyPros' expert consensus ranking of players.

**Boom / bust likelihood**:
The estimated chance a player far exceeds, or falls far short of, his **Projection**.

**Feature store**:
Precomputed per-game model inputs, published by a separate repository.
