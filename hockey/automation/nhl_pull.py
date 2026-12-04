"""NHL.com stats -> the ##SK ##G ##N ##B ##SCHED ##GL sections of a bundle (same format as before).

Python version of the in-browser pull (pull_nhl.js) for GitHub Actions: same endpoints, same fields, same paging.
The stats endpoints return at most 100 rows per request whatever `limit` says, so every report is paged and the row
count is checked against the total the API reports.

  python automation/nhl_pull.py OUT.txt
"""
import json
import sys
import time
import urllib.parse
import urllib.request

CUR, LAST = 20262027, 20252026
B = "https://api.nhle.com/stats/rest/en/"
UA = {"User-Agent": "Mozilla/5.0 (HockeyOracle; +https://github.com/Cichon1/HockeyOracle)", "Accept": "application/json"}


def get(url):
    err = None
    for i in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:  # network blips are common; retry with backoff
            err = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed after retries: {url}: {err}")


def report(path, season, is_game, sort_prop):
    sort = urllib.parse.quote(json.dumps([{"property": sort_prop, "direction": "ASC"}, {"property": "playerId", "direction": "ASC"}], separators=(",", ":")))
    exp = urllib.parse.quote(f"gameTypeId=2 and seasonId<={season} and seasonId>={season}")
    rows, start, total = [], 0, None
    while total is None or start < total:
        j = get(f"{B}{path}?isAggregate=false&isGame={'true' if is_game else 'false'}&sort={sort}&start={start}&limit=100&cayenneExp={exp}")
        total = j["total"]
        rows += j["data"]
        if not j["data"]:
            break
        start += 100
    if len(rows) != total:
        raise RuntimeError(f"{path} {season}: got {len(rows)} of {total}")
    print(f"{path} {season} isGame={is_game}: {len(rows)}", flush=True)
    return rows


def s(v):
    """A cell as the browser version wrote it: missing -> 0, whole floats without .0."""
    if v is None:
        return "0"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def tm(v):
    return "|".join(str("" if v is None else v).split(","))


def q(v):
    v = str(v)
    return '"' + v.replace('"', '""') + '"' if ('"' in v or "," in v) else v


def main(out):
    summ = report("skater/summary", CUR, False, "playerId")
    rt = {r["playerId"]: r for r in report("skater/realtime", CUR, False, "playerId")}
    ti = {r["playerId"]: r for r in report("skater/timeonice", CUR, False, "playerId")}
    fo = {r["playerId"]: r for r in report("skater/faceoffwins", CUR, False, "playerId")}
    SK = ["id,s,tm,pos,gp,g,a,ppg,ppp,shp,gwg,pm,pim,sog,toi,hit,blk,ev,pp,sh,fow,fol"]
    for r in summ:
        a, t, f = rt.get(r["playerId"], {}), ti.get(r["playerId"], {}), fo.get(r["playerId"], {})
        SK.append(",".join([str(r["playerId"]), str(CUR), tm(r.get("teamAbbrevs")), str(r.get("positionCode")), s(r.get("gamesPlayed")),
                            s(r.get("goals")), s(r.get("assists")), s(r.get("ppGoals")), s(r.get("ppPoints")), s(r.get("shPoints")),
                            s(r.get("gameWinningGoals")), s(r.get("plusMinus")), s(r.get("penaltyMinutes")), s(r.get("shots")),
                            s(r.get("timeOnIcePerGame")), s(a.get("hits")), s(a.get("blockedShots")), s(t.get("evTimeOnIcePerGame")),
                            s(t.get("ppTimeOnIcePerGame")), s(t.get("shTimeOnIcePerGame")), s(f.get("totalFaceoffWins")), s(f.get("totalFaceoffLosses"))]))
    G = ["id,s,tm,gp,gs,w,l,otl,sa,sv,ga,so,toi"]
    for r in report("goalie/summary", CUR, False, "playerId"):
        G.append(",".join([str(r["playerId"]), str(CUR), tm(r.get("teamAbbrevs")), s(r.get("gamesPlayed")), s(r.get("gamesStarted")), s(r.get("wins")),
                           s(r.get("losses")), s(r.get("otLosses")), s(r.get("shotsAgainst")), s(r.get("saves")), s(r.get("goalsAgainst")),
                           s(r.get("shutouts")), s(r.get("timeOnIce"))]))
    N, BD = ["id,name"], ["id,birth"]
    for r in report("skater/bios", CUR, False, "playerId"):
        N.append(f"{r['playerId']},{q(r['skaterFullName'])}"); BD.append(f"{r['playerId']},{r['birthDate']}")
    for r in report("goalie/bios", CUR, False, "playerId"):
        N.append(f"{r['playerId']},{q(r['goalieFullName'])}"); BD.append(f"{r['playerId']},{r['birthDate']}")
    # Schedule. NHL.com's stats game list (stats/rest/en/game) began answering every request with 400 "Invalid filter"
    # on Dec 2, 2026, so the schedule comes from api-web.nhle.com: each club's season schedule, merged by game id.
    # Same rows as before (checked game by game against the last good bundle); its game states map onto the old ids
    # (FUT 1, PRE 2, LIVE 3, CRIT 4, FINAL 6, OFF 7), so "played" is still state 6 or 7.
    W = "https://api-web.nhle.com/v1/"
    ST = {"FUT": 1, "PRE": 2, "LIVE": 3, "CRIT": 4, "FINAL": 6, "OFF": 7}
    clubs = sorted({s["teamAbbrev"]["default"] for s in get(W + "standings/now")["standings"]})
    if len(clubs) != 32:
        raise RuntimeError(f"expected 32 NHL teams from standings, got {len(clubs)}")
    games = {}
    for c in clubs:
        for r in get(f"{W}club-schedule-season/{c}/{CUR}")["games"]:
            if r["gameType"] not in (1, 2):
                continue
            st = r["gameState"]
            if st not in ST:
                raise RuntimeError(f"unknown game state {st!r} for game {r['id']}")
            games[r["id"]] = f"{r['id']},{r['gameDate']},{r['homeTeam']['abbrev']},{r['awayTeam']['abbrev']},{ST[st]}"
    SC = ["id,date,home,away,state"] + [games[k] for k in sorted(games)]
    print("games:", len(games), flush=True)
    GL = ["gameId,date,tm,id,gs"]
    for season in (LAST, CUR):
        for r in report("goalie/summary", season, True, "gameId"):
            GL.append(f"{r['gameId']},{r['gameDate']},{r['teamAbbrev']},{r['playerId']},{s(r.get('gamesStarted'))}")
    text = "\n".join(["##SK", *SK, "##G", *G, "##N", *N, "##B", *BD, "##SCHED", *SC, "##GL", *GL])
    open(out, "w", encoding="utf-8").write(text)
    print(json.dumps({"SK": len(SK) - 1, "G": len(G) - 1, "N": len(N) - 1, "SCHED": len(SC) - 1, "GL": len(GL) - 1}))


if __name__ == "__main__":
    main(sys.argv[1])
