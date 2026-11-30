"""Build this week's NHL projections for Boat Crew 2 (Yahoo, points league)."""
import sys, json, re, unicodedata, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/nhl")
import model as M
import goalies as GM

OUT = "/home/claude/nhl/out/"
TODAY = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp("2026-10-22")
SEASON = 2026
SK_SCORE = dict(g=6, a=4, pm=2, ppp=2, sog=0.9, blk=1)
G_SCORE = dict(w=5, ga=-3, sv=0.6, so=5)
SLOTS = dict(C=2, LW=2, RW=2, D=4, G=2)
N_TEAMS = 8
BENCH = 5

# ---------- Yahoo fantasy weeks ----------
def yahoo_weeks():
    w = [(1, pd.Timestamp("2026-09-29"), pd.Timestamp("2026-10-04"))]
    start = pd.Timestamp("2026-10-05")
    for n in range(2, 28):
        length = 14 if n == 19 else (6 if n == 27 else 7)
        w.append((n, start, start + pd.Timedelta(days=length - 1)))
        start = start + pd.Timedelta(days=length)
    return pd.DataFrame(w, columns=["week", "start", "end"])

WEEKS = yahoo_weeks()
cur_week = WEEKS[(WEEKS.start <= TODAY) & (WEEKS.end >= TODAY)].iloc[0]

# ---------- NHL data ----------
S, NAMES = M.load()
NAME = NAMES.set_index("id").name.to_dict()
sched = pd.read_csv(M.D + "nhl_schedule.csv")
sched = sched[sched.id.astype(str).str[4:6] == "02"].copy()
sched["date"] = pd.to_datetime(sched.date)
played = sched[sched.state.isin([6, 7])]
remaining = sched[(~sched.state.isin([6, 7])) & (sched.date >= TODAY)]
long = pd.concat([remaining.assign(tm=remaining.home), remaining.assign(tm=remaining.away)])
long = long.merge(WEEKS, how="cross")
long = long[(long.date >= long.start) & (long.date <= long.end)]
games_left = long.groupby("tm").size()
games_week = long[long.week == cur_week.week].groupby("tm").size()
games_next = long[long.week == cur_week.week + 1].groupby("tm").size()
team_gp = pd.concat([played.home, played.away]).value_counts()

# ---------- skater projections ----------
p = json.load(open("/home/claude/nhl/params.json"))
cur = S[S.season == SEASON].copy()
proj = M.project(S, SEASON, p, current=cur)
latest = S.sort_values("season").drop_duplicates("id", keep="last").set_index("id")
proj["name"] = proj.id.map(NAME)
proj["tm"] = proj.id.map(latest.tm).astype(str).str.split("|").str[-1]
proj["nhl_pos"] = proj.id.map(latest.pos)
proj["last_season"] = proj.id.map(latest.season)
proj = proj[proj.last_season >= SEASON - 1]
curi = cur.set_index("id")
proj["gp_cur"] = proj.id.map(curi.gp).fillna(0)
hist = S[(S.season < SEASON) & (S.season >= SEASON - 2)].groupby("id").agg(gp=("gp", "sum"), n=("season", "nunique"))
prior_av = (hist.gp / (82 * hist.n)).clip(0, 1)
proj["av_prior"] = proj.id.map(prior_av).fillna(0.6).clip(0.3, 0.97)
tgp = proj.tm.map(team_gp).fillna(team_gp.mean())
proj["avail"] = ((proj.gp_cur + 15 * proj.av_prior) / (tgp + 15)).clip(0.05, 0.97)
proj["fp_pg"] = sum(proj[k] * v for k, v in SK_SCORE.items())
proj["fp_season_pg"] = proj.id.map(
    sum(curi[k] * v for k, v in SK_SCORE.items()) / curi.gp.clip(lower=1))
proj["kind"] = "S"
_last = S[S.season == SEASON - 1].set_index("id")
proj["last_pg"] = proj.id.map(sum(_last[k] * v for k, v in SK_SCORE.items()) / _last.gp.clip(lower=1)).where(proj.id.map(_last.gp) >= 20)

# ---------- goalie projections ----------
gp_ = json.load(open("/home/claude/nhl/params_goalie.json"))
gp_["team_w_share"] = 0.6; gp_["w_team_cur"] = 1.0
gcur = GM.G[GM.G.season == SEASON].copy()
team_of = GM.G.sort_values("season").drop_duplicates("id", keep="last").set_index("id").tm.astype(str).str.split("|").str[-1].to_dict()
gproj = GM.project2(SEASON, gp_, current=gcur, team_of=team_of)
glast = GM.G.sort_values("season").drop_duplicates("id", keep="last").set_index("id")
gproj = gproj[gproj.id.map(glast.season) >= SEASON - 1].copy()
gproj["name"] = gproj.id.map(NAME); gproj["tm"] = gproj.id.map(team_of); gproj["nhl_pos"] = "G"
gci = gcur.set_index("id")
gproj["gp_cur"] = gproj.id.map(gci.gp).fillna(0)
gs_cur = gproj.id.map(gci.gs).fillna(0)
# share of his team's starts (tested walk-forward 2022-26 in bt/avail_goalie.py; params in bt/goalie_avail_params.json):
# this season's starts with his current team, his last 10 team games counted twice, and last season's share of the team
# games played while he was with the team (not /82, which made mid-season call-ups look like backups), shrunk toward 15%.
GA = json.load(open("/home/claude/nhl/bt/goalie_avail_params.json"))
GL = pd.read_csv(M.D + "goalie_gamelogs.csv"); GL["season"] = GL.gameId // 1000000
_tg = GL[GL.gs == 1][["season", "gameId", "tm"]].drop_duplicates().sort_values(["season", "tm", "gameId"])
_tg["k"] = _tg.groupby(["season", "tm"]).cumcount() + 1
GL = GL.merge(_tg, on=["season", "gameId", "tm"], how="left")
_ten = {}
for pid, x in GL[GL.season == SEASON - 1].groupby("id"):
    _ten[pid] = (x.gs.sum(), sum(y.k.max() - y.k.min() + 1 for _, y in x.groupby("tm")))
_cur = GL[GL.season == SEASON]; _K = _tg[_tg.season == SEASON].groupby("tm").k.max()
def _gshare(r):
    K = _K.get(r.tm, 0); x = _cur[(_cur.id == r.id) & (_cur.tm == r.tm)]
    p_gs, p_ten = _ten.get(r.id, (0, 0))
    prior = (p_gs + GA["k_ten"] * GA["base"]) / (p_ten + GA["k_ten"])
    rec = x[x.k > K - 10].gs.sum() / 10 if K else 0
    return (x.gs.sum() + GA["w_rec"] * rec * 10 + GA["k_prior"] * prior) / (K + GA["w_rec"] * 10 + GA["k_prior"])
gproj["avail"] = gproj.apply(_gshare, axis=1).clip(0.02, 0.85)
gproj["fp_pg"] = gproj.fp_start
gproj["fp_season_pg"] = gproj.id.map(sum(gci[k] * v for k, v in G_SCORE.items()) / gci.gs.clip(lower=1))
gproj["kind"] = "G"
_gl = GM.G[GM.G.season == SEASON - 1].groupby("id")[["w", "ga", "sv", "so", "gs"]].sum()
gproj["last_pg"] = gproj.id.map(sum(_gl[k] * v for k, v in G_SCORE.items()) / _gl.gs.clip(lower=1)).where(gproj.id.map(_gl.gs) >= 10)

# ---------- Yahoo league ----------
Y = pd.read_csv("/home/claude/nhl/data/yahoo_rosters.tsv", sep="\t", dtype=str).fillna("")
Y["yid"] = Y.name
TEAMS = {"1": "Dawson’s Big Belly’s", "2": "I know puck", "3": "Skabooby", "4": "Mansfield JV Bronze",
         "5": "Sued by a Make-A-Wish lawyer", "6": "charlie kirk’s microphone", "7": "Bonnie Blues Bench Warmers",
         "8": "Kuch smoochers"}
Y["owner"] = Y.team.map(TEAMS).fillna("Free agent")
YAHOO_TM = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "WAS": "WSH", "MON": "MTL", "CLS": "CBJ", "NAS": "NSH", "UTAH": "UTA", "ARI": "UTA"}
Y["nhl_tm"] = Y.nhl_tm.replace(YAHOO_TM)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return re.sub(r"\s+", " ", s).strip()


INJ = pd.read_csv("/home/claude/nhl/data/yahoo_injuries.tsv", sep="\t", dtype=str).fillna("")

allp = pd.concat([proj, gproj], ignore_index=True)
allp["key"] = allp.name.map(norm)
Y["key"] = Y.name.map(norm)
Y = Y.drop_duplicates("yid")
allp = allp.merge(Y[["key", "nhl_tm", "owner", "slot", "ypos", "status", "yid"]], left_on=["key", "tm"], right_on=["key", "nhl_tm"], how="left")
miss = allp.owner.isna()
byname = Y.drop_duplicates("key").set_index("key")
for c in ["owner", "slot", "ypos", "status", "yid"]:
    allp.loc[miss, c] = allp.loc[miss, "key"].map(byname[c])
allp["owner"] = allp.owner.fillna("Free agent")
allp["status"] = allp.status.fillna("")
INJ["key"] = INJ.name.map(norm)
ik = INJ.drop_duplicates("key").set_index("key")
allp.loc[allp.status == "", "status"] = allp.loc[allp.status == "", "key"].map(ik.status).fillna("")
allp["injury"] = allp.key.map(ik.injury).fillna("")
FAP = pd.read_csv("/home/claude/nhl/data/yahoo_fa_positions.tsv", sep="\t", dtype=str).fillna("")
FAP["key"] = FAP.name.map(norm)
fap = FAP.drop_duplicates("key").set_index("key").ypos
isfa = allp.owner == "Free agent"
allp.loc[isfa, "ypos"] = allp.loc[isfa, "key"].map(fap).fillna(allp.loc[isfa, "ypos"])
# traded players who haven't played for their new team yet: NHL.com still lists the old team, Yahoo has the new one
_yt = pd.concat([Y[["key", "nhl_tm"]], FAP.assign(nhl_tm=FAP.nhl_tm.replace(YAHOO_TM))[["key", "nhl_tm"]]]).drop_duplicates("key").set_index("key").nhl_tm
_new = allp.key.map(_yt)
_moved = _new.notna() & (_new != "") & (_new != allp.tm) & allp.key.isin(Y.key[Y.owner != "Free agent"].tolist() + FAP.key.tolist())
if _moved.any(): print("team from Yahoo:", allp.loc[_moved, ["name", "tm"]].assign(yahoo=_new[_moved]).to_string(index=False))
allp.loc[_moved, "tm"] = _new[_moved]
posmap = {"C": "C", "L": "LW", "R": "RW", "D": "D", "G": "G"}
allp["ypos"] = allp.ypos.where(allp.ypos.fillna("") != "", allp.nhl_pos.map(posmap))
allp["pos1"] = allp.ypos.str.split(",").str[0]

# ---------- manual games-played overrides ----------
# The dress rate counts every game a player missed this season against him. When the reason is known and over
# (sat out before a trade, back from an early injury), data/dress_overrides.tsv sets his rate by hand; the reason
# shows on the dashboard. Remove a line once his season-to-date rate has caught up.
import os
allp["dress_note"] = ""
if os.path.exists(M.D + "dress_overrides.tsv"):
    OV = pd.read_csv(M.D + "dress_overrides.tsv", sep="\t", dtype=str).fillna("")
    OV["key"] = OV.name.map(norm)
    for _, o in OV.iterrows():
        m = allp.key == o.key
        if m.any():
            print("override:", o["name"], round(float(allp.loc[m, "avail"].iloc[0]), 2), "->", o.dress_rate)
            allp.loc[m, "avail"] = float(o.dress_rate)
            allp.loc[m, "dress_note"] = f"Games-played rate set by hand to {float(o.dress_rate):.0%}: " + o.reason

# ---------- games and injuries ----------
MISS = {"DTD": 1, "O": 4, "IR": 10, "IR-NR": 10, "IR-LT": 25, "NA": 999, "SUSP": 3}
allp["miss"] = allp.status.map(MISS).fillna(0)
allp["team_left"] = allp.tm.map(games_left).fillna(0)
allp["team_week"] = allp.tm.map(games_week).fillna(0)
allp["team_next"] = allp.tm.map(games_next).fillna(0)
allp["gp_left"] = ((allp.team_left - allp.miss).clip(lower=0) * allp.avail).round(1)
allp["gp_week"] = ((allp.team_week - allp.miss).clip(lower=0) * allp.avail).round(2)
allp["gp_next"] = ((allp.team_next - (allp.miss - allp.team_week).clip(lower=0)).clip(lower=0) * allp.avail).round(2)
allp["ros_fp"] = allp.fp_pg * allp.gp_left
allp["week_fp"] = allp.fp_pg * allp.gp_week
allp["next_fp"] = allp.fp_pg * allp.gp_next

# ---------- uncertainty ----------
acc = json.load(open("/home/claude/nhl/out/range_model.json"))
sd_rate = np.where(allp.kind == "S", acc["sk_a"] + acc["sk_b"] * allp.fp_pg.clip(lower=0), acc["g_sd"])
sd_ros = np.sqrt((sd_rate * allp.gp_left) ** 2 + acc["game_sd_s"] ** 2 * allp.gp_left * np.where(allp.kind == "S", 1, (acc["game_sd_g"] / acc["game_sd_s"]) ** 2))
allp["ros_low"] = (allp.ros_fp - 1.2816 * sd_ros).clip(lower=0)
allp["ros_high"] = allp.ros_fp + 1.2816 * sd_ros
game_sd = np.where(allp.kind == "S", acc["game_sd_s"], acc["game_sd_g"])
sd_w = np.sqrt((sd_rate * allp.gp_week) ** 2 + game_sd ** 2 * allp.gp_week)
allp["week_low"] = (allp.week_fp - 1.2816 * sd_w)
allp["week_high"] = allp.week_fp + 1.2816 * sd_w

# ---------- games used for VALUE ----------
LIGHT = 0.25
regular = (allp.kind == "S") & (allp.toi >= 14)
healthy_rate = np.where(regular, np.maximum(allp.avail, 0.95), allp.avail)
value_rate = healthy_rate - LIGHT * np.clip(healthy_rate - allp.avail, 0, None)
allp["value_games"] = ((allp.team_left - LIGHT * allp.miss).clip(lower=0) * value_rate).round(1)
allp["healthy_games"] = (allp.team_left * healthy_rate).round(1)
def sd_for(games):
    return np.sqrt((sd_rate * games) ** 2 + acc["game_sd_s"] ** 2 * games * np.where(allp.kind == "S", 1, (acc["game_sd_g"] / acc["game_sd_s"]) ** 2)).clip(1)

# ---------- value score ----------
from scipy.stats import norm as _norm
elig = lambda pos: allp.ypos.fillna("").str.split(",").map(lambda x: pos in x)
fa_pool = allp[(allp.owner == "Free agent") & (allp.status == "") & (allp.gp_left > 0)]
repl = {pos: fa_pool[elig(pos).loc[fa_pool.index]].ros_fp.nlargest(3).mean() for pos in SLOTS}
sd = ((allp.ros_high - allp.ros_low) / (2 * 1.2816)).clip(lower=1)
def above(mu, sd=None):
    sd = sd_for(allp.value_games) if sd is None else sd
    best = pd.Series(0.0, index=allp.index)
    for pos in SLOTS:
        z = (mu - repl[pos]) / sd
        ev = (mu - repl[pos]) * _norm.cdf(z) + sd * _norm.pdf(z)
        best = best.where(~elig(pos) | (best >= ev), ev)
    return best
allp["repl_pg"] = allp.ypos.fillna("").str.split(",").map(lambda xs: min([repl[x] for x in xs if x in repl] or [np.nan]))
allp["value_pts"] = above(allp.fp_pg * allp.value_games).round(1)
_healthy_pts = above(allp.fp_pg * allp.healthy_games, sd_for(allp.healthy_games))
w = allp.gp_cur / (allp.gp_cur + 20)
blend = np.where(allp.last_pg.notna(), w * allp.fp_season_pg.fillna(allp.fp_pg) + (1 - w) * allp.last_pg, allp.fp_season_pg)
allp["market_pg_raw"] = np.where(allp.gp_cur >= 5, blend, allp.fp_pg)
allp["market_pg"] = np.nan
for kind, g in allp.groupby("kind"):
    model_sorted = np.sort(g.fp_pg.values)[::-1]
    r = g.market_pg_raw.rank(ascending=False, method="first").astype(int).values - 1
    allp.loc[g.index, "market_pg"] = model_sorted[r]
mk_raw = above(pd.Series(allp.market_pg_raw.values * allp.value_games.values, index=allp.index))
top = allp.value_pts.max()
allp["value"] = (100 * allp.value_pts / top).round(1)
allp["value_healthy"] = (100 * _healthy_pts / top).round(1)
val_sorted = np.sort(allp.value.values)[::-1]
allp["market_value"] = val_sorted[mk_raw.rank(ascending=False, method="first").astype(int).values - 1]
allp.loc[allp.gp_cur < 5, "market_value"] = allp.loc[allp.gp_cur < 5, "value"]
gap = allp.fp_pg - allp.market_pg
allp["value_gap"] = (allp.value - allp.market_value).round(1)
allp["value_label"] = np.where(allp.gp_cur < 5, "No read yet", np.where(gap >= 0.75, "Undervalued", np.where(gap <= -0.75, "Overvalued", "At value")))
allp["ros_vor"] = allp.value
allp["rank"] = allp.value_pts.rank(ascending=False, method="first").astype(int)
allp["pos_rank"] = allp.groupby("pos1").value_pts.rank(ascending=False, method="first").astype(int)

cols = dict(id="nhl_id", name="player", tm="nhl_team", ypos="positions", pos1="pos", owner="fantasy_team", slot="slot",
            status="status", injury="injury", kind="kind", age="age", gp_cur="gp", fp_season_pg="season_fp_pg",
            fp_pg="proj_fp_pg", toi="proj_toi", pp="proj_pp_toi", g="g_pg", a="a_pg", ppp="ppp_pg", sog="sog_pg", blk="blk_pg",
            pm="pm_pg", w="w_per_start", sv_pct="sv_pct", sa="sa_per_start", avail="dress_rate", team_week="team_games_week",
            gp_week="games_week", miss="miss_games", week_fp="week_fp", week_low="week_low", week_high="week_high", team_next="team_games_next",
            next_fp="next_week_fp", team_left="team_games_left", gp_left="games_left", ros_fp="ros_fp", ros_low="ros_low",
            ros_high="ros_high", repl_pg="repl_fp_pg", vor_pg="vor_pg", ros_vor="ros_value", value="value", market_value="market_value", value_gap="value_gap", value_label="value_label", value_pts="value_pts", value_games="value_games", value_healthy="value_healthy", rank="rank", pos_rank="pos_rank", dress_note="dress_note")
outdf = allp[[c for c in cols if c in allp]].rename(columns=cols).sort_values("rank")
for c in outdf.columns:
    if outdf[c].dtype.kind == "f":
        outdf[c] = outdf[c].round(3 if c in ("sv_pct",) else 2)
outdf.to_csv(OUT + "projections.csv", index=False)
json.dump(dict(week=int(cur_week.week), start=str(cur_week.start.date()), end=str(cur_week.end.date()), built=str(TODAY.date()),
               repl={k: round(float(v), 3) for k, v in repl.items()}), open(OUT + "meta.json", "w"), indent=1)
print(cur_week.to_dict(), repl)
print(outdf.head(25)[["player", "nhl_team", "pos", "fantasy_team", "status", "proj_fp_pg", "games_left", "ros_fp", "ros_value", "week_fp"]].to_string())
print("matched owners:", (outdf.fantasy_team != "Free agent").sum(), "of", (Y.owner != "Free agent").sum())
