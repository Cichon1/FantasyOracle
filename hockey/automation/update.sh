#!/bin/bash
# Hockey update (Boat Crew 2): pull NHL.com + the Yahoo league, and if anything changed, rerun the hockey model and
# (only if every safety check passes) write the new files into docs/hockey/data. Run from the repo root.
# FORCE=true reruns even when nothing changed. Any failed step or check exits non-zero: nothing is published and the
# hockey page keeps its last good data. Touches only hockey/, docs/hockey/ and (if Yahoo rotates it) the shared
# Yahoo token, never the football model or site.
set -euo pipefail
ROOT="$(pwd)"
H="$ROOT/hockey"
WORK="${RUNNER_TEMP:-/tmp}/hockey_work"   # scratch, outside the repo
W=/home/claude/nhl            # the hockey model code reads and writes its files here (fixed paths in the code)
OUT="${GITHUB_OUTPUT:-/dev/null}"
mkdir -p "$WORK"

if [ ! -f automation/state/yahoo_token.enc ]; then
  echo "FantasyOracle's Yahoo sign-in isn't set up, so hockey isn't updated. The hockey page keeps its current data."
  echo "changed=false" >> "$OUT"
  exit 0
fi

echo "== NHL.com stats"
python hockey/automation/nhl_pull.py "$WORK/nhl.txt"
echo "== Yahoo league (Boat Crew 2)"
python hockey/automation/yahoo_sync.py pull "$WORK/yahoo.json"
{ cat "$WORK/nhl.txt"; printf '\n##YAHOO\n'; cat "$WORK/yahoo.json"; printf '\n'; } > "$WORK/bundle.txt"

if [ "${FORCE:-false}" != "true" ] && cmp -s "$WORK/bundle.txt" "$H/state/last_good/bundle.txt"; then
  echo "Nothing new from NHL.com or Yahoo since the last hockey update."
  echo "changed=false" >> "$OUT"
  exit 0
fi

echo "== hockey model"
rm -rf "$W"; mkdir -p "$W"/data "$W"/out "$W"/bt
cp "$H"/model/*.py "$W"/
cp "$H"/model/params.json "$H"/model/params_goalie.json "$W"/
cp "$H"/model/range_model.json "$W"/out/
cp "$H"/model/goalie_avail_params.json "$W"/bt/
cp "$H"/model/dress_overrides.tsv "$W"/data/
cp "$H"/data/base/nhl_early_season.csv "$W"/data/
cd "$W"
echo "-- bundle checks"
python validate.py bundle "$WORK/bundle.txt" "$H/state/last_good/bundle.txt"
python merge_update.py "$H/data/base/" "$WORK/bundle.txt"
DAY="$(TZ=America/Chicago date +%F)"
python build.py "$DAY" > out/build.log
grep -E "override|team from|matched owners" out/build.log || true
python dashdata.py > out/dashdata.log
python runsim.py "$DAY" 200 > out/runsim.log
echo "-- output checks"
python validate.py outputs "$H/state/last_good/projections_dash.csv"
cd "$ROOT"
python hockey/automation/publish.py "$W/out" "$WORK/bundle.txt"
echo "changed=true" >> "$OUT"
