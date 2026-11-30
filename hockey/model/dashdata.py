import json, pandas as pd, numpy as np
d = pd.read_csv("out/projections.csv")
meta = json.load(open("out/meta.json"))
assert d.nhl_id.is_unique
SL = dict(C=2, LW=2, RW=2, D=4, G=2)
rows = []
import re as _re
_st = json.load(open("/home/claude/nhl/data/yahoo_standings.json"))
_rows = []
for line in _st:
    m = _re.match(r"(\d+) (.+?) (\d+-\d+-\d+) [.\d]+ ([\d.]+)", line)
    if m:
        _rows.append((int(m.group(1)), m.group(2), m.group(3), float(m.group(4))))
stand = pd.DataFrame(_rows, columns=["standing", "team", "record", "points_for"])
for tm, g in d[d.fantasy_team != "Free agent"].groupby("fantasy_team"):
    rows.append(dict(team=tm, lineup_ros_fp=round(g.ros_fp.sum(), 1), lineup_week_fp=round(g.week_fp.sum(), 1),
                     injured=int(g.status.fillna("").isin(["IR", "IR-LT", "IR-NR", "O", "NA"]).sum()), players=len(g)))
T = pd.DataFrame(rows).merge(stand, on="team")
T["ros_rank"] = T.lineup_ros_fp.rank(ascending=False).astype(int)
T = T.sort_values("lineup_ros_fp", ascending=False)
T.to_csv("out/team_strength.csv", index=False)
print(T.to_string())
info = pd.DataFrame([dict(item="current", week=meta["week"], start=meta["start"], end=meta["end"], built=meta["built"],
                          repl_C=meta["repl"]["C"], repl_LW=meta["repl"]["LW"], repl_RW=meta["repl"]["RW"], repl_D=meta["repl"]["D"], repl_G=meta["repl"]["G"])])
info.to_csv("out/build_info.csv", index=False)
keep = ["nhl_id", "player", "nhl_team", "positions", "pos", "fantasy_team", "slot", "status", "injury", "kind", "age", "gp", "season_fp_pg",
        "proj_fp_pg", "proj_toi", "proj_pp_toi", "g_pg", "a_pg", "ppp_pg", "sog_pg", "blk_pg", "pm_pg", "w_per_start", "sv_pct", "sa_per_start",
        "dress_rate", "team_games_week", "games_week", "week_fp", "week_low", "week_high", "team_games_next", "next_week_fp", "team_games_left",
        "games_left", "miss_games", "ros_fp", "ros_low", "ros_high", "repl_fp_pg", "ros_value", "value", "market_value", "value_gap", "value_label", "value_pts", "value_games", "value_healthy", "rank", "pos_rank", "dress_note"]
for pos in ["C", "LW", "RW", "D", "G"]:
    el = d.positions.fillna("").str.split(",").map(lambda x: pos in x)
    d["rank_" + pos] = d.value_pts.where(el).rank(ascending=False, method="first")
keep += ["rank_C", "rank_LW", "rank_RW", "rank_D", "rank_G"]
d = d[keep]
d["age"] = d.age.round(1)
d.to_csv("out/projections_dash.csv", index=False)
import os; print(os.path.getsize("out/projections_dash.csv"))
