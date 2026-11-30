# Hockey (Boat Crew 2)

NHL fantasy projections for Boat Crew 2 (Yahoo league 114445, points scoring, daily lineups), shown at
`docs/hockey/` (the 🏒 Hockey side of the site's Football / Hockey switch).

Kept separate from football: its own model (`hockey/model/`), data (`hockey/data/base/`, NHL 2021-22 to 2025-26),
scripts (`hockey/automation/`), last good run (`hockey/state/last_good/`) and site files (`docs/hockey/`). It runs
in its own job with its own Python packages and never reads or writes the football model or site.

**Updates:** the `hockey` job in `.github/workflows/update.yml` runs right after football's job in every update
(every 30 minutes), even if football's failed. It pulls NHL.com stats (`nhl_pull.py`) and the league from Yahoo's
API (`yahoo_sync.py`, using FantasyOracle's existing Yahoo sign-in, read only, in the same queue so the two never
refresh it at once). If nothing changed it stops. Otherwise `update.sh` reruns the model and publishes only if every
check in `hockey/model/validate.py` passes (complete pages, all 8 rosters, the full 1,344-game schedule, season totals
only going up, every rostered player matched, no abnormal jump from the last published run). A failed check publishes
nothing, keeps the last good hockey data up, and turns only the hockey job red. "Run workflow" on Update projections
forces both sports.

**Model:** unchanged from the Claude dashboard version (on Nov 30, 2026 it reproduced that dashboard's numbers
exactly). Hand-set games-played rates are in `hockey/model/dress_overrides.tsv` (remove a line once the player's own
rate, printed as `override: name old -> new` in the hockey job's log, has caught up).
