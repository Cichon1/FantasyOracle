"""Safety gate for the automatic NHL refresh. Nothing is uploaded to the dashboard unless every check passes.

  python3 validate.py bundle  <new_bundle.txt> [<previous_good_bundle.txt>]
  python3 validate.py outputs <live_projections_dash.csv>     (run in /home/claude/nhl after build/dashdata/runsim)

Exit code 0 = safe to publish; 1 = stop, keep the dashboard as it is. Prints one line per check.
Checks are about broken or partial pulls (missing pages, changed site layouts, unit changes, sign-in loss), not
about the model: they never change a projection, they only decide whether today's run is published.
"""
import sys, io, json, re
import numpy as np, pandas as pd

fails = []
def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)

def parts(path):
    t = open(path, encoding="utf-8").read()
    P = {}
    for ch in t.split("##")[1:]:
        k, b = ch.split("\n", 1)
        P[k.strip()] = b
    return P

HEAD = dict(SK="id,s,tm,pos,gp,g,a,ppg,ppp,shp,gwg,pm,pim,sog,toi,hit,blk,ev,pp,sh,fow,fol",
            G="id,s,tm,gp,gs,w,l,otl,sa,sv,ga,so,toi", N="id,name", B="id,birth",
            SCHED="id,date,home,away,state", GL="gameId,date,tm,id,gs")


def bundle(path, prev=None):
    P = parts(path)
    for k in list(HEAD) + ["YAHOO"]:
        check(k in P, f"section ##{k} present")
    if fails:
        return
    D = {}
    for k, h in HEAD.items():
        check(P[k].split("\n", 1)[0].strip() == h, f"##{k} header unchanged")
        D[k] = pd.read_csv(io.StringIO(P[k]))
    sk, g = D["SK"], D["G"]
    check(len(sk) >= 600 and sk.id.is_unique, f"skaters: {len(sk)} rows, unique ids")
    check(len(g) >= 55 and g.id.is_unique, f"goalies: {len(g)} rows")
    check((sk.s == 20262027).all() and (g.s == 20262027).all(), "current season only in SK/G")
    check(set(sk.id) | set(g.id) <= set(D["N"].id) and set(D["N"].id) == set(D["B"].id), "every player has a name and birthdate")
    check(sk.toi.between(60, 2100).mean() > 0.98 and 700 < sk.toi.mean() < 1150, f"ice time in seconds per game (mean {sk.toi.mean():.0f})")
    check(((sk.ev + sk.pp + sk.sh - sk.toi).abs() < 30).mean() > 0.97, "EV+PP+SH adds up to total ice time")
    check(sk.gp.sum() > 0 and (sk.g <= sk.sog).all() and (sk.ppp <= sk.g + sk.a).all(), "skater stats internally consistent")
    sc = D["SCHED"]; reg = sc[sc.id.astype(str).str[4:6] == "02"]
    check(len(reg) == 1344 and reg.home.notna().all() and reg.away.notna().all(), f"regular-season schedule complete ({len(reg)} of 1344 games, 84 per team, all teams named)")
    check(reg.state.isin([6, 7]).sum() > 0, f"{reg.state.isin([6, 7]).sum()} games final")
    gl = D["GL"]
    check(len(gl) > 2500 and (gl.gameId // 1000000).isin([2025, 2026]).all(), f"goalie game logs: {len(gl)} rows, last + this season")
    y = json.loads(P["YAHOO"].strip())
    ros = pd.read_csv(io.StringIO(y["ros"]), sep="\t", dtype=str).fillna("")
    check(list(ros.columns) == ["team", "slot", "name", "nhl_tm", "ypos", "status"], "Yahoo roster columns unchanged")
    per = ros.team.value_counts()
    check(len(per) == 8 and per.between(12, 25).all(), f"8 Yahoo teams with 12-25 players each ({per.sort_index().to_dict()})")
    starters = ros[ros.slot.isin(["C", "LW", "RW", "D", "G"])].slot.value_counts().to_dict()
    check(starters == {"C": 16, "LW": 16, "RW": 16, "D": 32, "G": 16} or sum(starters.values()) >= 90, f"lineup slots read ({starters})")
    check((ros.name != "").all() and (ros.nhl_tm != "").mean() > 0.95 and (ros.ypos != "").mean() > 0.95, "roster rows have name, NHL team, positions")
    fa = pd.read_csv(io.StringIO(y["fa"]), sep="\t", dtype=str).fillna("")
    check(len(fa) >= 200, f"free agents: {len(fa)} (expect 250)")
    inj = pd.read_csv(io.StringIO(y["inj"]), sep="\t", dtype=str).fillna("")
    check(len(inj) >= 20 and list(inj.columns) == ["name", "nhl_tm", "status", "injury"], f"injury list: {len(inj)} rows")
    st = [s for s in y["st"] if re.match(r"(\d+) (.+?) (\d+-\d+-\d+) [.\d]+ ([\d.]+)", s)]
    check(len(st) == 8, f"standings: {len(st)} of 8 teams parse")
    if prev:
        Q = parts(prev)
        a = pd.read_csv(io.StringIO(Q["SK"])).set_index("id"); b = sk.set_index("id"); c = a.index.intersection(b.index)
        check(len(sk) >= 0.97 * len(a), f"skater count not shrinking ({len(a)} -> {len(sk)})")
        for col in ["gp", "g", "a", "sog", "blk"]:
            dr = int((b.loc[c, col] < a.loc[c, col]).sum())
            check(dr <= 3, f"season totals only go up: {col} dropped for {dr} players")
        check(len(gl) >= len(pd.read_csv(io.StringIO(Q["GL"]))), "goalie game logs not shrinking")


def outputs(live):
    d = pd.read_csv("out/projections_dash.csv")
    T = pd.read_csv("out/team_strength.csv"); PP = pd.read_csv("out/team_positions.csv")
    sc = pd.read_csv("out/schedule.csv"); info = pd.read_csv("out/build_info.csv")
    check(len(d) >= 900 and d.nhl_id.is_unique, f"projections: {len(d)} players, unique ids")
    key = ["player", "nhl_team", "proj_fp_pg", "ros_fp", "value", "rank", "games_left", "dress_rate"]
    check(d[key].notna().all().all(), "no blanks in key projection columns")
    check(abs(d.value.max() - 100) < 0.01 and (d.value >= 0).all(), "value scale 0-100")
    check(d.proj_fp_pg.between(-2, 25).all(), f"points per game in a sane range ({d.proj_fp_pg.min():.1f} to {d.proj_fp_pg.max():.1f})")
    rost = d[d.fantasy_team != "Free agent"]
    y = pd.read_csv("data/yahoo_rosters.tsv", sep="\t", dtype=str)
    check(len(rost) == len(y.drop_duplicates("name")), f"every Yahoo-rostered player matched ({len(rost)} of {len(y)})")
    check(len(T) == 8 and T[["lineup_ros_fp", "lineup_week_fp", "standing"]].notna().all().all(), "team strength: 8 teams simulated")
    check(len(PP) == 40 and PP.gain.notna().all(), "positional need: 8 teams x 5 positions")
    check(len(sc) > 0 and len(info) == 1, "schedule and build details written")
    if live:
        L = pd.read_csv(live)
        m = d.merge(L, on="nhl_id", suffixes=("", "_old"))
        check(len(m) >= 0.9 * len(L), f"{len(m)} of {len(L)} players carried over from the live dashboard")
        ch = (m.proj_fp_pg - m.proj_fp_pg_old).abs()
        check(ch.median() < 0.4 and (ch > 2.5).mean() < 0.02, f"projection drift vs live is normal (median {ch.median():.2f}, {int((ch > 2.5).sum())} players moved > 2.5 pts/game)")
        t = m[m.rank_old <= 100]
        check(np.corrcoef(t.value, t.value_old)[0, 1] > 0.85, "top-100 values still line up with the live dashboard")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "bundle":
        bundle(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        outputs(sys.argv[2] if len(sys.argv) > 2 else None)
    print("RESULT:", "OK" if not fails else f"STOP ({len(fails)} failed)")
    sys.exit(1 if fails else 0)
