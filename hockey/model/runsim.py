import sys, time, json
import pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/nhl")
import sim
TODAY = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp("2026-11-02")
meta = json.load(open("out/meta.json"))
d = pd.read_csv("out/projections_dash.csv")
sc = pd.read_csv("data/nhl_schedule.csv"); sc = sc[sc.id.astype(str).str[4:6] == "02"].copy()
sc["date"] = pd.to_datetime(sc.date)
sc = sc[(~sc.state.isin([6, 7])) & (sc.date >= TODAY)]
S = pd.concat([sc[["date"]].assign(team=sc.home), sc[["date"]].assign(team=sc.away)])
days = sorted(S.date.unique())
wk = [x for x in days if pd.Timestamp(meta["start"]) <= x <= pd.Timestamp(meta["end"])]
S.assign(date=S.date.dt.strftime("%Y-%m-%d")).sort_values(["date", "team"]).to_csv("out/schedule.csv", index=False)
d["positions"] = d.positions.fillna(d.pos)
d["counted_fp"] = np.nan; d["start_share"] = np.nan
rows = []; posrows = []
t0 = time.time()
for tm, g in d[d.fantasy_team != "Free agent"].groupby("fantasy_team"):
    r = sim.simulate(g, S, days, n_sims=int(sys.argv[2]) if len(sys.argv) > 2 else 200, week_days=wk)
    d.loc[g.index, "counted_fp"] = r["counted"].round(1)
    d.loc[g.index, "start_share"] = r["start_share"].round(3)
    for p_, v_ in r["pos_pts"].items():
        posrows.append(dict(team=tm, pos=p_, pts=round(v_, 1)))
    rows.append(dict(team=tm, sim_ros=round(r["total"], 1), sim_sd=round(r["total_sd"], 1), sim_week=round(r["week"], 1)))
print("sim seconds", round(time.time() - t0, 1))
T = pd.read_csv("out/team_strength.csv").drop(columns=["lineup_ros_fp", "lineup_week_fp", "ros_rank"], errors="ignore")
R = pd.DataFrame(rows)
T = T.merge(R, on="team")
T["all_players_ros"] = T.team.map(d.groupby("fantasy_team").ros_fp.sum()).round(1)
T = T.rename(columns={"sim_ros": "lineup_ros_fp", "sim_week": "lineup_week_fp"})
T["ros_rank"] = T.lineup_ros_fp.rank(ascending=False).astype(int)
T = T.sort_values("lineup_ros_fp", ascending=False)
T.to_csv("out/team_strength.csv", index=False)
d.to_csv("out/projections_dash.csv", index=False)
print(T.to_string())
# positional need: rest-of-season lineup points a team would gain by adding one solid player eligible ONLY at that position
# (dresses 95%; a goalie starts 62%), averaged over four NHL schedules.
# Big gain = a hole at that position; small gain = already covered (the player would mostly sit).
# reference = the last starter in an 8-team league at that position (16th C/LW/RW/G, 32nd D by projected points per game),
# so every position is compared at the same level of player
_el = lambda p: d.positions.fillna("").str.split(",").map(lambda x: p in x)
_act = d[(d.status.fillna("") == "") & (d.games_left > 10)]
REF = {p: float(_act[_el(p).loc[_act.index]].proj_fp_pg.nlargest(n).iloc[-1]) for p, n in [("C", 16), ("LW", 16), ("RW", 16), ("D", 32), ("G", 16)]}
REF_RATE = {"C": .95, "LW": .95, "RW": .95, "D": .95, "G": .62}
print("reference pts/game:", {k: round(v, 2) for k, v in REF.items()})
REF_TEAMS = ["TOR", "NSH", "SEA", "CAR"]
NS = 100
need = []
for tm, g in d[d.fantasy_team != "Free agent"].groupby("fantasy_team"):
    base = sim.simulate(g, S, days, n_sims=NS)["total"]
    for pos in REF:
        gains = []
        for k, nt in enumerate(REF_TEAMS):
            ref = pd.DataFrame([dict(nhl_id=9000000 + k, positions=pos, proj_fp_pg=REF[pos], dress_rate=REF_RATE[pos], miss_games=0, nhl_team=nt)])
            gains.append(sim.simulate(pd.concat([g, ref], ignore_index=True), S, days, n_sims=NS)["total"] - base)
        need.append(dict(team=tm, pos=pos, gain=round(float(np.mean(gains)), 1)))
PP = pd.DataFrame(need)
PP["need_rank"] = PP.groupby("pos").gain.rank(ascending=False, method="min").astype(int)  # 1 = biggest hole in the league
PP["team_rank"] = PP.groupby("team").gain.rank(ascending=False, method="min").astype(int)  # 1 = this team's weakest position
PP["league_avg"] = PP.groupby("pos").gain.transform("mean").round(1)
PP["ref_pg"] = PP.pos.map(REF).round(2)
PP.sort_values(["team", "pos"]).to_csv("out/team_positions.csv", index=False)
print(PP.pivot(index="team", columns="pos", values="gain").to_string())
