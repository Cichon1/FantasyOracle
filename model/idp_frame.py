"""IDP feature frame for the Ezekiel 25.17 model (Dec 1, 2026). Used by idp_train.py and automation/idp_week.py.

One row per defensive player-game (regular season) with the actual stat line, Ezekiel IDP points and features
built only from what was known before kickoff. The same code builds the training history and the rows for the
week being projected (upcoming=(season, week)): every feature is taken "as of" the player's / team's / stadium's
last finished game, so a future week gets exactly what a past week got.

Feature groups
  player     per-game and per-snap rates of every scored stat (recent EWMA hl 3, long EWMA hl 12, career, this
             season), snap share (last game, recent, long, season), games, weeks since last game, team change, bio
  opponent   offensive plays, dropbacks, rushes, sacks taken, tackle-producing plays, turnovers (EWMA hl 4 / 16)
  own team   plays the defense faced (EWMA)
  Vegas      spread, total, implied points for both teams, home
  stat crew  how generously the home stadium's scorers credit tackles and assists (shrunk running average)
  injuries   own report / practice status; regular teammates ruled Out / Doubtful (vacated tackles and snaps),
             regular teammates coming back (missed last game, not ruled out now)
"""
import os

import numpy as np
import pandas as pd

SCORE = dict(tkl=1.0, sack=3.0, int=5.0, ff=2.0, fr=2.0, td=6.0, sfty=2.0, pd=1.0, blk=2.0, tfl=1.0, ret_yds=0.1)
DEFPOS = {"DE", "DT", "NT", "DL", "LB", "ILB", "OLB", "MLB", "CB", "S", "FS", "SS", "DB", "SAF", "EDGE"}
PG = {"DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "EDGE": "DL", "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB"}
RATE = ["tkl", "solo", "sack", "tfl", "qbh", "pd", "int", "ff", "fr", "td", "pts", "blk", "ret_yds"]
STATS = list(SCORE) + ["qbh", "solo"]
ROSTER_OK = {"ACT", "RES", "INA", "PUP", "NFI", "SUS"}


def _load(path, years, columns=None):
    out = []
    for y in years:
        p = path.format(y=y)
        if os.path.exists(p):
            x = pd.read_parquet(p, columns=columns)
            if "season" in x.columns:
                x = x[x.season.notna()]
            out.append(x)
    return pd.concat(out, ignore_index=True)


def _i(df, cols=("season", "week")):
    for c in cols:
        df[c] = df[c].astype(int)
    return df


def _asof(left, right, by, cols, suffix=""):
    """For each row of left, the values of right's most recent row strictly before it (by gidx)."""
    r = right[[by, "gidx"] + cols].rename(columns={c: c + suffix for c in cols}).rename(columns={"gidx": "gidx_prev" + suffix})
    r = r.sort_values("gidx_prev" + suffix)
    left = left.sort_values("gidx")
    return pd.merge_asof(left, r, left_on="gidx", right_on="gidx_prev" + suffix, by=by, allow_exact_matches=False,
                         direction="backward")


def build(data, years=range(2012, 2027), pbp_years=None, upcoming=None, inj_override=None):
    """data: folder with week_<y>, snaps/, inj/, roster/, pbp/, games.parquet, players.parquet.
    upcoming: (season, week) to add rows for every defensive player on the latest roster of that season.
    inj_override: optional DataFrame (player_id, season, week, report_status, practice_status) for the upcoming week
    (the live injury feed), replacing nflverse rows for that week."""
    pbp_years = pbp_years or range(max(2014, min(years)), max(years) + 1)
    st = _load(os.path.join(data, "week_{y}.parquet"), years)
    st = _i(st[st.season_type == "REG"].copy())
    st["tkl"] = st.def_tackles_solo + st.def_tackles_with_assist + st.def_tackle_assists   # official combined
    st["solo"] = st.def_tackles_solo
    st["sack"], st["int"], st["ff"] = st.def_sacks, st.def_interceptions, st.def_fumbles_forced
    st["fr"], st["td"], st["sfty"], st["pd"] = st.fumble_recovery_opp, st.def_tds, st.def_safeties, st.def_pass_defended
    st["blk"] = st.def_punt_blocks + st.def_pat_blocks + st.def_fg_blocks
    st["tfl"], st["qbh"] = st.def_tackles_for_loss, st.def_qb_hits
    st["ret_yds"] = st.def_interception_yards.fillna(0) + st.fumble_recovery_yards_opp.fillna(0)
    for c in STATS:
        st[c] = st[c].fillna(0).astype(float)
    st["pts"] = sum(SCORE[k] * st[k] for k in SCORE)
    st = st[["player_id", "player_display_name", "position", "position_group", "season", "week", "team"] + STATS + ["pts"]]

    sn = _load(os.path.join(data, "snaps", "snaps_{y}.parquet"), years)
    sn = _i(sn[sn.game_type == "REG"].copy())
    pl = pd.read_parquet(os.path.join(data, "players.parquet"))
    ro = _load(os.path.join(data, "roster", "roster_weekly_{y}.parquet"), years)
    ro = ro[ro.week.notna()]
    ro = _i(ro)
    pfr = pd.concat([pl[["pfr_id", "gsis_id"]], ro[["pfr_id", "gsis_id"]]]).dropna().drop_duplicates("pfr_id")
    sn = sn.merge(pfr, left_on="pfr_player_id", right_on="pfr_id", how="left").dropna(subset=["gsis_id"])
    sn = sn.rename(columns={"gsis_id": "player_id", "position": "snap_pos", "team": "snap_team"})
    sn = sn[["player_id", "season", "week", "snap_team", "snap_pos", "defense_snaps", "defense_pct", "st_snaps",
             "offense_snaps"]].groupby(["player_id", "season", "week"], as_index=False).first()

    f = sn.merge(st, on=["player_id", "season", "week"], how="outer")
    f["team"] = f.team.fillna(f.snap_team)
    # plus everyone on a team's weekly roster who did not take a snap (inactive, ruled out, reserve lists), so the
    # history has the same player universe as a week being projected (built from the roster)
    rr = ro[ro.status.isin(ROSTER_OK) & (ro.position.isin(DEFPOS) | ro.depth_chart_position.isin(DEFPOS))]
    rr = rr[["gsis_id", "season", "week", "team"]].rename(columns={"gsis_id": "player_id"}).dropna()
    rr = rr.drop_duplicates(["player_id", "season", "week"])
    rr = rr.merge(f[["player_id", "season", "week"]], how="left", indicator=True)
    rr = rr[rr._merge == "left_only"].drop(columns="_merge")
    rr = rr[rr.season * 25 + rr.week <= (f.season * 25 + f.week).max()]   # finished weeks only
    f = pd.concat([f, rr], ignore_index=True)
    rpos = ro[["gsis_id", "season", "week", "position"]].rename(columns={"gsis_id": "player_id", "position": "ro_pos"})
    rpos = rpos.dropna().drop_duplicates(["player_id", "season", "week"])
    f = f.merge(rpos, on=["player_id", "season", "week"], how="left")
    f["pos_raw"] = f.snap_pos.fillna(f.position).fillna(f.ro_pos)
    f = f[f.pos_raw.isin(DEFPOS) | f.position_group.isin(["DL", "LB", "DB"])]
    f = f[(f.offense_snaps.fillna(0) < 10) | (f.defense_snaps.fillna(0) > 0)].copy()
    for c in STATS + ["pts", "defense_snaps", "defense_pct", "st_snaps"]:
        f[c] = f[c].fillna(0.0)
    f["played"] = ((f.defense_snaps > 0) | (f.tkl + f.sack + f.pd > 0)).astype(float)

    # ---- upcoming week: every defensive player on the season's latest weekly roster
    g = _i(pd.read_parquet(os.path.join(data, "games.parquet")))
    g = g[(g.game_type == "REG") & g.season.between(min(years), max(years))]
    if upcoming:
        S, W = upcoming[0], upcoming[1]
        WS = list(W) if isinstance(W, (list, tuple, range)) else [W]
        r = ro[ro.season == S]
        # each player's latest row from the last two roster weeks (Dec 9: nflverse's newest weekly roster can be
        # missing players - e.g. Budda Baker in Week 14 - who are still on their team; a cut / release shows up as
        # their latest row and drops them)
        r = r[r.week >= r.week.max() - 1].sort_values("week").drop_duplicates("gsis_id", keep="last")
        r = r[r.status.isin(ROSTER_OK) & (r.position.isin(DEFPOS) | r.depth_chart_position.isin(DEFPOS))]
        up = pd.DataFrame({"player_id": r.gsis_id, "team": r.team, "ro_pos": r.position, "pos_raw": r.position,
                           "player_display_name": r.full_name, "roster_status": r.status, "yahoo_id": r.yahoo_id})
        up = up.dropna(subset=["player_id"]).drop_duplicates("player_id")
        up = pd.concat([up.assign(season=S, week=w) for w in WS], ignore_index=True)
        f = f[~((f.season == S) & f.week.isin(WS))]
        f = pd.concat([f, up], ignore_index=True)
        f["upcoming"] = (f.season == S) & f.week.isin(WS)
    else:
        f["upcoming"] = False
    f["pgroup"] = f.pos_raw.map(PG).fillna("DB")

    # ---- games: opponent, home, Vegas
    side = []
    for home in (1, 0):
        x = g[["game_id", "season", "week", "home_team", "away_team", "spread_line", "total_line", "gameday"]].copy()
        x["team"] = x.home_team if home else x.away_team
        x["opp"] = x.away_team if home else x.home_team
        x["is_home"] = home
        x["team_spread"] = x.spread_line * (1 if home else -1)     # + = this team favored
        x["implied"] = x.total_line / 2 + x.team_spread / 2
        x["opp_implied"] = x.total_line / 2 - x.team_spread / 2
        x["stadium"] = x.home_team
        side.append(x)
    gs = pd.concat(side)[["game_id", "season", "week", "team", "opp", "is_home", "team_spread", "implied",
                          "opp_implied", "total_line", "stadium", "gameday"]]
    f = f.merge(gs, on=["season", "week", "team"], how="inner")
    f["gidx"] = (f.season * 25 + f.week).astype(int)

    # ---- team offense (as the opponent) and plays faced, from play-by-play, as of each team's last game
    pbp = _load(os.path.join(data, "pbp", "pbp_{y}.parquet"), pbp_years,
                columns=["season", "week", "season_type", "game_id", "play_id", "play_type", "posteam", "defteam",
                         "complete_pass", "sack", "touchdown", "qb_dropback", "rush", "interception", "fumble_lost",
                         "incomplete_pass"])
    pbp = _i(pbp[(pbp.season_type == "REG") & pbp.play_type.isin(["pass", "run"]) & pbp.posteam.notna()].copy())
    pbp["tkl_play"] = ((pbp.complete_pass == 1) | (pbp.play_type == "run") | (pbp.sack == 1)) & (pbp.touchdown == 0)
    tg = pbp.groupby(["season", "week", "posteam", "defteam", "game_id"]).agg(
        o_plays=("play_id", "size"), o_drop=("qb_dropback", "sum"), o_rush=("rush", "sum"), o_sacks=("sack", "sum"),
        o_tklplays=("tkl_play", "sum"), o_int=("interception", "sum"), o_fum=("fumble_lost", "sum"),
        o_inc=("incomplete_pass", "sum")).reset_index()
    tg["gidx"] = tg.season * 25 + tg.week
    OC = ["o_plays", "o_drop", "o_rush", "o_sacks", "o_tklplays", "o_int", "o_fum", "o_inc"]
    tg = tg.sort_values(["posteam", "gidx"])
    go = tg.groupby("posteam")
    feats = []
    for c in OC:
        for s, hl in (("_r", 4), ("_l", 16)):
            tg[c + s] = go[c].transform(lambda v: v.ewm(halflife=hl).mean())
            feats.append(c + s)
    tg["o_sackrate_l"] = tg.o_sacks_l / tg.o_drop_l
    tg["o_passrate_l"] = tg.o_drop_l / tg.o_plays_l
    feats += ["o_sackrate_l", "o_passrate_l"]
    o = tg.rename(columns={"posteam": "opp"})
    f = _asof(f, o, "opp", feats)
    f = f.rename(columns={c: "opp_" + c for c in feats}).drop(columns=["gidx_prev"])
    d = tg[["defteam", "gidx", "o_plays", "o_tklplays", "o_drop"]].sort_values(["defteam", "gidx"]).copy()
    gd = d.groupby("defteam")
    dfe = []
    for c, n in (("o_plays", "d_plays"), ("o_tklplays", "d_tklplays"), ("o_drop", "d_drop")):
        for s, hl in (("_r", 4), ("_l", 16)):
            d[n + s] = gd[c].transform(lambda v: v.ewm(halflife=hl).mean())
            dfe.append(n + s)
    f = _asof(f, d.rename(columns={"defteam": "team"}), "team", dfe).drop(columns=["gidx_prev"])

    # ---- stat crew (home stadium): tackle credits per tackle-producing play vs league, and assist share
    done = f[f.played == 1]
    tt = done.groupby(["game_id", "season", "week", "stadium"]).agg(credits=("tkl", "sum"), solo=("solo", "sum")).reset_index()
    tt = tt.merge(tg.groupby("game_id").o_tklplays.sum().rename("tklplays"), on="game_id")
    tt["ratio"] = tt.credits / tt.tklplays
    tt["ast_share"] = 1 - tt.solo / tt.credits
    tt["rel"] = tt.ratio / tt.groupby("season").ratio.transform("mean")
    tt["rel_ast"] = tt.ast_share - tt.groupby("season").ast_share.transform("mean")
    tt["gidx"] = tt.season * 25 + tt.week
    tt = tt.sort_values(["stadium", "gidx"])
    gst = tt.groupby("stadium")
    n = gst.cumcount() + 1
    for col, prior, name in (("rel", 1.0, "crew_rel"), ("rel_ast", 0.0, "crew_ast")):
        m = gst[col].transform(lambda v: v.ewm(halflife=12).mean())
        w = n / (n + 6.0)
        tt[name] = w * m + (1 - w) * prior
    f = _asof(f, tt, "stadium", ["crew_rel", "crew_ast"]).drop(columns=["gidx_prev"])
    f["crew_rel"] = f.crew_rel.fillna(1.0)
    f["crew_ast"] = f.crew_ast.fillna(0.0)

    # ---- what each offense gives up to each defensive position group (tackles, sacks, TFL, passes defended),
    # as of its last game, relative to the league average for that group
    done = f[(f.played == 1) & ~f.upcoming]
    ag = done.groupby(["game_id", "gidx", "opp", "pgroup"])[["tkl", "sack", "tfl", "pd"]].sum().reset_index()
    full = ag.set_index(["game_id", "gidx", "opp", "pgroup"]).unstack("pgroup", fill_value=0).stack(future_stack=True)
    ag = full.reset_index()
    ag = ag.sort_values(["opp", "pgroup", "gidx"])
    for c in ["tkl", "sack", "tfl", "pd"]:
        ag[c + "_avg"] = ag.groupby(["pgroup"])[c].transform(lambda v: v.rolling(400, min_periods=20).mean())
        ag["oa_" + c] = ag.groupby(["opp", "pgroup"])[c].transform(lambda v: v.ewm(halflife=8).mean()) - ag[c + "_avg"]
    oa = ag[["opp", "pgroup", "gidx", "oa_tkl", "oa_sack", "oa_tfl", "oa_pd"]].copy()
    oa["og"] = oa.opp + "|" + oa.pgroup
    f["og"] = f.opp + "|" + f.pgroup
    f = _asof(f, oa.drop(columns=["opp", "pgroup"]), "og", ["oa_tkl", "oa_sack", "oa_tfl", "oa_pd"]).drop(
        columns=["gidx_prev", "og"])

    # ---- player history, as of his last played game
    f["dsnap"], f["dpct"] = f.defense_snaps, f.defense_pct
    pf = f[(f.played == 1) & ~f.upcoming].sort_values(["player_id", "gidx"]).copy()
    gp = pf.groupby("player_id")
    H = []
    for c in RATE + ["dsnap", "dpct", "st_snaps"]:
        pf[c + "_r"] = gp[c].transform(lambda v: v.ewm(halflife=3).mean())
        pf[c + "_l"] = gp[c].transform(lambda v: v.ewm(halflife=12).mean())
        pf[c + "_c"] = gp[c].transform(lambda v: v.expanding().mean())
        H += [c + "_r", c + "_l", c + "_c"]
    pf["dpct_last"], pf["pts_last"], pf["tkl_last"] = pf.dpct, pf.pts, pf.tkl
    pf["pts_sd_l"] = gp.pts.transform(lambda v: v.rolling(12, min_periods=3).std())
    H += ["dpct_last", "pts_last", "tkl_last", "pts_sd_l"]
    for c in ["tkl", "sack", "tfl", "qbh", "pd", "int", "ff", "pts"]:
        for s in ("_l", "_r"):
            den = pf["dsnap" + s].replace(0, np.nan)
            pf[c + "_ps" + s] = pf[c + s] / den
            H.append(c + "_ps" + s)
    gps = pf.groupby(["player_id", "season"])
    for c in ["pts", "tkl", "dpct"]:
        pf[c + "_szn"] = gps[c].transform(lambda v: v.expanding().mean())
        H.append(c + "_szn")
    pf["games_szn_incl"] = gps.cumcount() + 1
    pf["games_hist_incl"] = gp.cumcount() + 1
    pf["nseason_incl"] = gp.season.transform(lambda v: v.rank(method="dense"))
    pf["season_prev"], pf["team_prev"] = pf.season, pf.team
    H += ["games_szn_incl", "games_hist_incl", "nseason_incl", "season_prev", "team_prev"]
    keep = [c for c in f.columns if c not in H]
    f = _asof(f[keep], pf, "player_id", H)
    new_szn = f.season_prev != f.season
    for c in ["pts_szn", "tkl_szn", "dpct_szn"]:
        f.loc[new_szn, c] = np.nan
    f["games_szn"] = np.where(new_szn, 0, f.games_szn_incl.fillna(0))
    f["games_hist"] = f.games_hist_incl.fillna(0)
    f["seasons_hist"] = np.where(new_szn, f.nseason_incl.fillna(0), f.nseason_incl.fillna(1) - 1)
    f["weeks_since"] = f.gidx - f.gidx_prev
    f["same_team"] = (f.team == f.team_prev).astype(float)
    f = f.drop(columns=["games_szn_incl", "games_hist_incl", "nseason_incl"])

    # ---- injuries
    inj = _load(os.path.join(data, "inj", "inj_{y}.parquet"), years)
    inj = _i(inj[inj.game_type == "REG"].copy())
    inj = inj.rename(columns={"gsis_id": "player_id"})[["player_id", "season", "week", "report_status", "practice_status"]]
    if inj_override is not None and upcoming:
        inj = inj[~((inj.season == upcoming[0]) & (inj.week == upcoming[1]))]
        inj = pd.concat([inj, inj_override[["player_id", "season", "week", "report_status", "practice_status"]]])
    inj = inj.drop_duplicates(["player_id", "season", "week"], keep="last")
    f = f.merge(inj, on=["player_id", "season", "week"], how="left")
    f["inj_q"] = (f.report_status == "Questionable").astype(float)
    f["inj_d"] = (f.report_status == "Doubtful").astype(float)
    f["inj_o"] = (f.report_status == "Out").astype(float)
    f["prac_dnp"] = f.practice_status.fillna("").str.contains("Did Not").astype(float)
    f["prac_lim"] = f.practice_status.fillna("").str.contains("Limited").astype(float)
    # weekly roster status (reserve lists are set before game day)
    rst = ro[["gsis_id", "season", "week", "status"]].rename(columns={"gsis_id": "player_id", "status": "ro_status"})
    f = f.merge(rst.drop_duplicates(["player_id", "season", "week"]), on=["player_id", "season", "week"], how="left")
    if "roster_status" in f.columns:
        f["ro_status"] = f.ro_status.fillna(f.roster_status)
    f["on_reserve"] = f.ro_status.isin(["RES", "PUP", "NFI", "SUS"]).astype(float)

    # regular teammates (long snap share > 30%) ruled Out / Doubtful or on reserve: vacated tackles and snaps
    tl = gs[["team", "season", "week"]].copy()
    tl["gidx"] = tl.season * 25 + tl.week
    tl = tl.sort_values(["team", "gidx"])
    tl["team_gidx_prev"] = tl.groupby("team").gidx.shift(1)
    f = f.merge(tl[["team", "gidx", "team_gidx_prev"]], on=["team", "gidx"], how="left")
    reg = f[f.dpct_l.fillna(0) > 0.3]
    # ruled Out / Doubtful, or just moved to a reserve list (played the team's last game)
    gone = reg[((reg.inj_o + reg.inj_d) > 0) | ((reg.on_reserve > 0) & (reg.gidx_prev >= reg.team_gidx_prev))]
    # teammates coming back: regulars who did not play the team's last game and are not ruled out now
    back = f[(f.dpct_l.fillna(0) > 0.5) & (f.gidx_prev < f.team_gidx_prev) & (f.inj_o + f.inj_d + f.on_reserve == 0)
             & (f.games_szn > 0)]
    for name, df_ in (("vac", gone), ("ret", back)):
        a = df_.groupby(["game_id", "team"]).agg(**{name + "_tkl": ("tkl_l", "sum"), name + "_pct": ("dpct_l", "sum")}).reset_index()
        b = df_.groupby(["game_id", "team", "pgroup"]).agg(**{name + "_tkl_g": ("tkl_l", "sum"),
                                                               name + "_pct_g": ("dpct_l", "sum")}).reset_index()
        f = f.merge(a, on=["game_id", "team"], how="left").merge(b, on=["game_id", "team", "pgroup"], how="left")
        for c in (name + "_tkl", name + "_pct", name + "_tkl_g", name + "_pct_g"):
            f[c] = f[c].fillna(0.0)
        me = f.player_id.isin(df_.player_id) & f.set_index(["player_id", "game_id"]).index.isin(
            df_.set_index(["player_id", "game_id"]).index)
        f.loc[me, name + "_tkl"] -= f.loc[me, "tkl_l"].fillna(0)
        f.loc[me, name + "_tkl_g"] -= f.loc[me, "tkl_l"].fillna(0)
        f.loc[me, name + "_pct"] -= f.loc[me, "dpct_l"].fillna(0)
        f.loc[me, name + "_pct_g"] -= f.loc[me, "dpct_l"].fillna(0)
    f["returning"] = ((f.dpct_l.fillna(0) > 0.5) & (f.gidx_prev < f.team_gidx_prev)).astype(float)

    # ---- bio
    bio = pl[["gsis_id", "birth_date", "draft_pick", "rookie_season", "weight", "display_name"]].rename(
        columns={"gsis_id": "player_id", "display_name": "bio_name"})
    f = f.merge(bio, on="player_id", how="left")
    f["age"] = (pd.to_datetime(f.gameday) - pd.to_datetime(f.birth_date, errors="coerce")).dt.days / 365.25
    f["draft_pick"] = f.draft_pick.fillna(300)
    f["exp"] = f.season - f.rookie_season
    f["week_n"] = f.week
    f["pg_code"] = f.pgroup.map({"DL": 0, "LB": 1, "DB": 2})
    f["pos_code"] = f.pos_raw.map({"DE": 0, "DT": 1, "NT": 1, "DL": 0, "EDGE": 0, "OLB": 2, "LB": 3, "ILB": 3,
                                   "MLB": 3, "CB": 4, "DB": 4, "S": 5, "FS": 5, "SS": 5, "SAF": 5}).fillna(3)
    f["name"] = f.player_display_name.fillna(f.bio_name)
    return f.copy()


CTX = ["games_hist", "seasons_hist", "games_szn", "weeks_since", "same_team", "is_home", "team_spread", "implied",
       "opp_implied", "total_line", "crew_rel", "crew_ast", "inj_q", "inj_d", "prac_dnp", "prac_lim", "vac_tkl",
       "vac_pct", "vac_tkl_g", "vac_pct_g", "age", "draft_pick", "exp", "week_n", "pg_code", "pos_code", "weight",
       "pts_sd_l"]
NEW = ["ret_tkl", "ret_pct", "ret_tkl_g", "ret_pct_g", "returning", "on_reserve"]
# oa_* (what each offense gives up to each position group) tested Dec 1: rank corr +0.0007, MAE +0.006 - not used


def features(f, new=True):
    base = [c for c in f.columns if c.endswith(("_r", "_l", "_c", "_ps_l", "_ps_r", "_szn", "_last"))
            and not c.startswith("oa_")]
    out = sorted(set(base + CTX + (NEW if new else [])))
    return [c for c in out if c in f.columns]


if __name__ == "__main__":
    import sys
    fr = build(sys.argv[1] if len(sys.argv) > 1 else "data")
    fr.to_parquet("frame2.parquet")
    print(fr.shape)
