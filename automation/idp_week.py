"""IDP projections for Ezekiel 25.17 (Dec 1, 2026): docs/data/idp_v5.csv.

Every defensive player on an NFL roster, this week and each week left in the fantasy season (through Week 17),
in Ezekiel's IDP scoring (tackle solo 1, assist 1, sack 3, INT 5, forced fumble 2, fumble recovery 2, TD 6,
safety 2, pass defended 1, blocked kick 2, TFL 1, 0.1 per turnover return yard).

  python automation/idp_week.py --data model/data --season 2026 --week 13 --out docs/data

Model: model/idp_frame.py features + model/idp/*.txt LightGBM models (model/idp_train.py). Projection = points if he
plays; Exp = projection x chance he plays (injury report, practice, reserve lists, missed last game). Low / High =
10th / 90th percentile of actual points for players with that projection (walk-forward residuals 2020-2026).

The file is also the store: weeks already played keep the projection they had before kickoff (Weeks 1-12 of 2026
were backfilled from the walk-forward test: models trained on 2014-2025 only), with actual points filled in.
"""
import argparse
import datetime as dt
import json
import os
from math import erf, sqrt
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
import idp_frame as F  # noqa: E402
import idp_train as T  # noqa: E402

LAST_WEEK = 17          # Ezekiel's season: playoffs Weeks 15-17
PLAYOFFS = (15, 16, 17)
B = "https://github.com/nflverse/nflverse-data/releases/download"
YPOS = {"DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "EDGE": "DL", "LB": "LB", "ILB": "LB", "MLB": "LB",
        "OLB": "LB", "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB", "SAF": "DB"}


def ensure_history(data, season):
    """The IDP model reads snaps / injuries / rosters from 2012 and play-by-play from 2014; the main download starts
    at 2018. Fetch the missing older seasons (once per run, ~100 MB)."""
    jobs = []
    for y in range(2012, season + 1):
        for sub, name, rel in (("snaps", f"snaps_{y}", f"snap_counts/snap_counts_{y}"),
                               ("inj", f"inj_{y}", f"injuries/injuries_{y}"),
                               ("roster", f"roster_weekly_{y}", f"weekly_rosters/roster_weekly_{y}")):
            p = os.path.join(data, sub, name + ".parquet")
            if not os.path.exists(p):
                jobs.append((p, f"{B}/{rel}.parquet"))
        if y >= 2014:
            p = os.path.join(data, "pbp", f"pbp_{y}.parquet")
            if not os.path.exists(p):
                jobs.append((p, f"{B}/pbp/play_by_play_{y}.parquet"))
        p = os.path.join(data, f"week_{y}.parquet")
        if not os.path.exists(p):
            jobs.append((p, f"{B}/stats_player/stats_player_week_{y}.parquet"))
    for p, url in jobs:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-all-errors", "-o", p, url])
    return len(jobs)


def play_chance(f):
    """Chance he plays, from 2018-2026 regulars (dpct_l > 40%): no report 98% (79% if he missed the team's last
    game), Questionable 70% (full practice 83, limited 70, DNP 49), Doubtful 1%, Out / reserve list 0."""
    rs = f.report_status.fillna("")
    pr = f.practice_status.fillna("")
    q = np.select([pr.str.contains("Full"), pr.str.contains("Limited"), pr.str.contains("Did Not")], [0.83, 0.70, 0.49], 0.62)
    missed = (f.gidx_prev < f.team_gidx_prev).fillna(False)
    p = np.select([f.on_reserve > 0, rs == "Out", rs == "Doubtful", rs == "Questionable"], [0.0, 0.0, 0.01, q],
                  np.where(missed, 0.79, 0.98))
    return pd.Series(p, index=f.index)


def later_chance(now, weeks_ahead, on_reserve):
    """Chance he plays k weeks from now: healthy players lose ~1% a week; ruled-out players come back over ~3 weeks;
    reserve lists (IR: at least 4 games) about a third by Week 17."""
    if on_reserve:
        return min(0.35, 0.08 * max(0, weeks_ahead - 2))
    base = 0.98 * (0.99 ** weeks_ahead)
    return base - (base - now) * (0.45 ** weeks_ahead)


def future_neutral(up, f, S, W):
    """Weeks after this one: the player's state as of now with injuries resolved. Without this, every later week
    would look like a comeback game (weeks since his last game 2, 3, 4...; every regular teammate "returning").
    Weeks without betting lines get each team's average implied points this season."""
    later = up.week > W
    now = up[up.week == W].set_index("player_id")
    for c in ("weeks_since",):
        up.loc[later, c] = up.loc[later, "player_id"].map(now[c]).fillna(1.0).clip(upper=1.0).values
    for c in ("vac_tkl", "vac_pct", "vac_tkl_g", "vac_pct_g", "ret_tkl", "ret_pct", "ret_tkl_g", "ret_pct_g",
              "returning", "inj_q", "inj_d", "prac_dnp", "prac_lim"):
        up.loc[later, c] = 0.0
    seen = f[(f.season == S) & (f.week < W)].drop_duplicates(["team", "week"])
    avg = seen.groupby("team").implied.mean()
    lg = float(seen.implied.mean())
    miss = later & up.total_line.isna()     # empty once every line is posted: astype(float) keeps the empty maps numeric
    ti = up.loc[miss, "team"].map(avg).astype(float).fillna(lg)
    oi = up.loc[miss, "opp"].map(avg).astype(float).fillna(lg)
    up.loc[miss, "implied"], up.loc[miss, "opp_implied"] = ti.values, oi.values
    up.loc[miss, "total_line"] = (ti + oi).values
    up.loc[miss, "team_spread"] = (ti - oi).values
    return up


def ranges(path):
    r = pd.read_csv(path)
    return {g: x.sort_values("proj") for g, x in r.groupby("pgroup")}


def lohi(rg, pg, v):
    x = rg.get(pg)
    if x is None or not np.isfinite(v):
        return np.nan, np.nan
    return float(np.interp(v, x.proj, x.q10)), float(np.interp(v, x.proj, x.q90))


def nk(x):
    import unicodedata
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    for t in (".", "'", "’", "-"):
        x = x.replace(t, "")
    return " ".join(w for w in x.split() if w not in ("jr", "sr", "ii", "iii", "iv", "v"))


def match_yahoo(cur, rosters):
    """Ezekiel's IDP roster rows -> our players: Yahoo id from nflverse's roster table first, then name + NFL team,
    then a unique name. Returns {player_id: roster row}."""
    r = rosters[(rosters.league_id.astype(str) == "727092") & (rosters.kind == "IDP")].copy()
    r["yid"] = r.yahoo_id.map(lambda v: str(int(float(v))) if pd.notna(v) and str(v) != "" else "")
    by_y = dict(zip(cur.yahoo_id, cur.player_id))
    cur = cur.assign(nk=cur.player.map(nk))
    by_nt = {(n, t): p for n, t, p in zip(cur.nk, cur.team, cur.player_id)}
    cnt = cur.nk.value_counts()
    by_n = {n: p for n, p in zip(cur.nk, cur.player_id) if cnt[n] == 1}
    out = {}
    for _, x in r.iterrows():
        pid = by_y.get(x.yid) if x.yid else None
        pid = pid or by_nt.get((nk(x.player), x.nfl)) or by_n.get(nk(x.player))
        if pid:
            out[pid] = x
    return out


YAHOO_OUT = {"O", "IR", "IR-R", "PUP-R", "PUP-P", "NA", "SUSP", "NFI-R"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "model", "data"))
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data"))
    ap.add_argument("--models", default=os.path.join(ROOT, "model", "idp"))
    a = ap.parse_args()
    S, W = a.season, a.week
    n = ensure_history(a.data, S)
    weeks = list(range(W, LAST_WEEK + 1))
    f = F.build(a.data, years=range(2012, S + 1), upcoming=(S, weeks))
    ms, meta = T.load(a.models)
    up = future_neutral(f[f.upcoming].copy(), f, S, W)
    up = T.predict(up, ms, meta)
    rg = ranges(os.path.join(a.models, "ranges.csv"))

    # Ezekiel rosters: Yahoo ids, position eligibility and Yahoo injury status
    rosters = pd.read_csv(os.path.join(a.out, "league_rosters_v5.csv"))
    up["yahoo_id"] = up.yahoo_id.map(lambda v: str(int(float(v))) if pd.notna(v) and str(v) != "" else "")
    up = up.rename(columns={"name": "player"})
    first = up.sort_values("week").drop_duplicates("player_id")     # this week's row, or his next game if on bye
    ym = match_yahoo(first, rosters)

    # chance to play: this week from the report (Yahoo's status when the NFL report isn't out: O / IR -> 0),
    # later weeks from later_chance
    cur = first
    now = play_chance(cur)
    yst = cur.player_id.map(lambda p: str(ym[p].status) if p in ym and pd.notna(ym[p].status) else "")
    no_report = cur.report_status.isna()
    now = np.where(no_report & yst.isin(YAHOO_OUT), 0.0, now)
    now_by = dict(zip(cur.player_id, now))
    res_by = dict(zip(cur.player_id, (cur.on_reserve > 0) | yst.isin({"IR", "IR-R", "PUP-R", "PUP-P", "NFI-R", "SUSP"})))
    up["p_play"] = [now_by.get(p, 0.98) if w == W else
                    later_chance(now_by.get(p, 0.98), w - W, bool(res_by.get(p, False)))
                    for p, w in zip(up.player_id, up.week)]
    up["exp"] = up.proj * up.p_play          # (replaces the model's years-of-experience feature, already used)

    # rest of season per player (weeks with a game; byes count 0)
    ros = up.groupby("player_id").agg(ros_pts=("exp", "sum"), ros_games=("p_play", "sum")).reset_index()
    po = up[up.week.isin(PLAYOFFS)].groupby("player_id").exp.sum().rename("playoff_pts").reset_index()
    by = up.sort_values("week").groupby("player_id").apply(
        lambda x: ";".join(f"{w}:{v:.1f}" for w, v in zip(x.week, x.exp)), include_groups=False).rename("ros_by_week")
    left = LAST_WEEK - W + 1
    ros["ros_ppw"] = ros.ros_pts / left
    ros = ros.merge(po, on="player_id", how="left").merge(by.reset_index(), on="player_id", how="left")
    # Dec 9: the same fields the site's skill-player rest-of-season rows carry, so the trade analyzer, power rankings,
    # Rest of season and Playoffs pages treat defenders like everyone else (pts_when_playing, play_now, play_curve,
    # bye_week, games_left, ros_low / ros_high), plus the playoff weeks' opponents and matchup ratio
    def extra(x):
        x = x.sort_values("week")
        g = x[x.proj > 0]
        pw = float((g.proj * g.p_play).sum() / g.p_play.sum()) if g.p_play.sum() > 0 else float(g.proj.mean() if len(g) else 0)
        allw = set(range(W, LAST_WEEK + 1))
        bye = sorted(allw - set(x.week))
        # weekly spread from the 10th-90th range at each projection; weeks are positively correlated (role, health),
        # so the season total spreads ~35% more than independent weeks would
        sw = [(lambda lh: (lh[1] - lh[0]) / 2.5631)(lohi(rg, pg, v)) for pg, v in zip(g.pgroup, g.proj)]
        sd = float(np.sqrt(np.nansum((g.p_play.values * np.array(sw)) ** 2))) * 1.35
        d = {"pts_when_playing": pw, "games_left": len(g), "bye_week": bye[0] if bye else "",
             "play_now": float(x.p_play.iloc[0]) if int(x.week.iloc[0]) == W else 0.0,
             "play_curve": ";".join(f"{v:.3f}" for v in g[g.week > W].p_play),
             "play_rate": float(g.p_play.mean()) if len(g) else 0.0,
             "ros_low": max(0.0, x.exp.sum() - 1.2816 * sd), "ros_high": x.exp.sum() + 1.2816 * sd}
        mean_p = float(g.proj.mean()) if len(g) else 0.0
        for w in PLAYOFFS:
            r = x[x.week == w]
            if len(r):
                d[f"opp_w{w}"] = r.opp.iloc[0]
                d[f"home_w{w}"] = int(r.is_home.iloc[0])
                d[f"proj_w{w}"] = float(r.proj.iloc[0])
                d[f"exp_w{w}"] = float(r.exp.iloc[0])
                d[f"ratio_w{w}"] = float(r.proj.iloc[0]) / mean_p if mean_p > 0 else 1.0
            else:
                d[f"opp_w{w}"], d[f"home_w{w}"], d[f"proj_w{w}"], d[f"exp_w{w}"], d[f"ratio_w{w}"] = "BYE", "", 0.0, 0.0, ""
        return pd.Series(d)
    ex = up.groupby("player_id").apply(extra, include_groups=False).reset_index()
    ros = ros.merge(ex, on="player_id", how="left")

    # this week's rows (players on bye: a Bye row with zero points this week and their rest of season)
    first = up.sort_values("week").drop_duplicates("player_id")   # again: now with p_play / exp
    cur = first.merge(ros, on="player_id", how="left")
    bye = cur.week != W
    cur.loc[bye, ["proj", "exp", "p_play"] + [c for c in cur.columns if c.startswith("c_")]] = 0.0
    cur.loc[bye, "opp"] = "BYE"
    cur.loc[bye, "is_home"] = np.nan
    cur["week"] = W
    mt = cur.player_id.map(lambda p: ym.get(p))
    cur["yahoo_id"] = [m_.yid if m_ is not None else y for m_, y in zip(mt, cur.yahoo_id)]
    cur["pos"] = [str(m_.pos_list).replace(",", "/") if m_ is not None else YPOS.get(p, g)
                  for m_, p, g in zip(mt, cur.pos_raw, cur.pgroup)]
    ys = [str(m_.status) if m_ is not None and pd.notna(m_.status) else "" for m_ in mt]
    cur["injury"] = np.where(bye, "Bye", np.where(cur.on_reserve > 0, "Reserve list",
                             np.where(cur.report_status.notna(), cur.report_status.fillna(""),
                                      [("Yahoo: " + y) if y else "Not listed" for y in ys])))
    lo, hi = zip(*[lohi(rg, g, v) for g, v in zip(cur.pgroup, cur.proj)])
    cur["low"], cur["high"] = lo, hi
    # chance to finish as a weekly starter: top 24 at his group (12 teams x 2 slots)
    thr = {g: (x.exp.nlargest(24).iloc[-1] if len(x) >= 24 else 0.0) for g, x in cur.groupby("pgroup")}
    sd = (cur.high - cur.low) / 2.56
    cur["start_pct"] = [100 * pp * (0.5 * (1 - erf((thr.get(g, 0) - m) / (s * sqrt(2))))) if s > 0 else np.nan
                        for pp, g, m, s in zip(cur.p_play, cur.pgroup, cur.proj, sd)]

    # store: earlier weeks (kept projections + actuals), plus this week's rows; games already started keep the
    # projection they had at kickoff
    store_p = os.path.join(a.out, "idp_v5.csv")
    old = pd.read_csv(store_p, dtype={"yahoo_id": str}) if os.path.exists(store_p) else pd.DataFrame()
    g = pd.read_parquet(os.path.join(a.data, "games.parquet"))
    g = g[(g.season == S) & (g.week == W) & (g.game_type == "REG")]
    ko = pd.to_datetime(g.gameday + " " + g.gametime).dt.tz_localize("America/New_York")
    started = set(g.home_team[ko <= pd.Timestamp.now(tz="America/New_York")]) | \
        set(g.away_team[ko <= pd.Timestamp.now(tz="America/New_York")])
    keep_cols = ["season", "week", "player_id", "yahoo_id", "player", "pos", "pgroup", "team", "opp", "home", "injury",
                 "p_play", "proj", "exp", "low", "high", "start_pct", "tkl", "sack", "tfl", "pd", "int", "ff", "fr",
                 "ros_pts", "ros_ppw", "ros_games", "playoff_pts", "ros_by_week", "pts_when_playing", "games_left",
                 "bye_week", "play_now", "play_curve", "play_rate", "ros_low", "ros_high"] + \
                [f"{c}_w{w}" for w in PLAYOFFS for c in ("opp", "home", "proj", "exp", "ratio")]
    cur = cur.rename(columns={"is_home": "home"})
    for c in ["tkl", "sack", "tfl", "pd", "int", "ff", "fr"]:
        cur[c] = cur["c_" + c]
    cur = cur[keep_cols]
    if len(old):
        prev = old[(old.season == S) & (old.week == W)]
        locked = prev[prev.team.isin(started)]
        cur = pd.concat([cur[~cur.team.isin(set(locked.team))], locked], ignore_index=True)
        past = old[(old.season == S) & (old.week < W)]
    else:
        past = pd.DataFrame(columns=keep_cols)
    out = pd.concat([past, cur], ignore_index=True)

    # actual points for finished games
    fin = f[(f.season == S) & ~f.upcoming & (f.played == 1)][["player_id", "week", "pts", "tkl", "sack", "tfl", "pd",
                                                                 "int", "ff", "fr", "dpct"]]
    fin = fin.rename(columns={c: "act_" + c for c in fin.columns if c not in ("player_id", "week")})
    out = out.drop(columns=[c for c in out.columns if c.startswith("act_")]).merge(fin, on=["player_id", "week"], how="left")
    # weeks already played: players who played but weren't projected (newly active) get no row; inactive -> 0
    out.loc[(out.week < W) & out.act_pts.isna(), "act_pts"] = 0.0
    keep = (out.week < W) | (out.exp >= 0.5) | (out.ros_pts >= 2) | out.player_id.isin(ym.keys())
    out = out[keep]
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].round(3 if c in ("p_play", "sack", "int", "ff", "fr") else 2)
    out.sort_values(["week", "exp"], ascending=[True, False]).to_csv(store_p, index=False)

    cat_p = os.path.join(a.out, "datasets.json")
    if os.path.exists(cat_p):
        cat = json.load(open(cat_p))
        cat["datasets"]["idp"] = {
            "file": "idp_v5.csv", "title": f"IDP projections, Week {W} (Ezekiel 25.17 scoring)",
            "description": "Defensive players: projected Ezekiel IDP points if he plays, chance to play, expected points, "
                           "10th-90th percentile range, projected stat line, rest of season through Week 17 and the "
                           "playoff weeks; earlier weeks keep their pre-kickoff projection with actual points.",
            "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        json.dump(cat, open(cat_p, "w"), indent=1)
    print(f"idp: week {W}, {int((out.week == W).sum())} players this week, {len(out)} rows; downloaded {n} older files")


if __name__ == "__main__":
    main()
