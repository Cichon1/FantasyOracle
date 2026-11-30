"""Board v2 (Nov 30, 2026): the strongest preseason board we can build, developed on 2013-2019 only, tested once on
2020-2025 (PREREG Changes log, Nov 30).

v1 (board_model.py) was a first pass with thin inputs. v2 adds everything that existed before each draft:
  market    FFC ADP (12-team PPR + half / standard / 10 / 14-team boards as a consensus), ADP-implied points (isotonic
            by position on seasons < Y), FP expert consensus rank (2021+), Yahoo / MFL ADP where readable (GitHub run)
  player    prior 1-2 seasons and career: games, points per game in the league's scoring, expected fantasy points per
            game (ffverse ffopportunity: what his opportunities were worth) and over/under-performance vs it (regresses),
            second-half points per game, targets / carries / attempts per game, target share, WOPR, snap share,
            games missed, career missed rate
            age, years pro, NFL draft round / pick, combine (40, weight, height, speed score) for young players
            contract (pre-draft deals only, board_data.contract_features)
  team      (his team this season per FFC) head-coach change, QB quality (his team's best QB by ADP-implied points),
            QB change vs last season's main starter, teammates' ADP-implied points at his position and at all
            pass-catching spots (competition), targets / carries vacated by players who changed teams, last season's
            team pass attempts and offensive fantasy points per game
Targets / models (each fit only on seasons < Y, asserted):
  A  season points, gradient boosting (bagged)
  B  points per game (on games played, weighted by games) x expected games (separate model)
  M  market: ADP-implied points
  final = blend of A, B, M with weights chosen on 2013-2019 (walk-forward), then frozen.

  python automation/draft_test/board_v2.py build     # features -> model/lab/draft/board_v2_features.parquet
  python automation/draft_test/board_v2.py tune      # 2013-2019 only
  python automation/draft_test/board_v2.py test      # frozen CONFIG, 2020-2025, once
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import board_data as B  # noqa: E402
import board_model as M1  # noqa: E402
from audit_draft_data import norm  # noqa: E402

DATA, OUT = B.DATA, B.OUT
POS = ["QB", "RB", "WR", "TE"]
SEASONS = [y for y in B.SEASONS]                   # 2010, 2012-2025
TUNE = [y for y in SEASONS if 2013 <= y <= 2019]
TEST = [2020, 2021, 2022, 2023, 2024, 2025]
FEAT_PATH = os.path.join(OUT, "board_v2_features.parquet")


# ------------------------------------------------------------------ season tables
def weekly_all():
    rows = []
    for y in range(2009, 2026):
        p = os.path.join(DATA, f"week_{y}.parquet")
        w = pd.read_parquet(p if os.path.exists(p) else f"{B.NFLV}/stats_player/stats_player_week_{y}.parquet")
        w = w[(w["season_type"] == "REG") & (w["week"] <= 17)]
        pts = B.weekly(y)[["week", "gsis_id", "pts_bdsm", "pts_league"]]
        w = w.rename(columns={"player_id": "gsis_id"}).merge(pts, on=["week", "gsis_id"], how="left")
        rows.append(w[["season", "week", "gsis_id", "team", "position", "targets", "carries", "attempts",
                       "target_share", "wopr", "pts_bdsm", "pts_league"]])
    return pd.concat(rows, ignore_index=True)


def ffo_all():
    rows = []
    for y in range(2009, 2026):
        f = pd.read_parquet(os.path.join(DATA, "ffo", f"ep_weekly_{y}.parquet"),
                            columns=["season", "week", "player_id", "total_fantasy_points_exp", "total_fantasy_points"])
        rows.append(f)
    f = pd.concat(rows).rename(columns={"player_id": "gsis_id", "total_fantasy_points_exp": "xfp", "total_fantasy_points": "fp"})
    f["season"] = f["season"].astype(int)
    f["week"] = f["week"].astype(int)
    f = f[f["week"] <= 17]
    return f.groupby(["season", "week", "gsis_id"], as_index=False)[["xfp", "fp"]].sum()


def snaps_all(pl):
    rows = []
    for y in range(2012, 2026):
        p = os.path.join(DATA, "snaps", f"snaps_{y}.parquet")
        if os.path.exists(p):
            s = pd.read_parquet(p, columns=["season", "game_type", "week", "pfr_player_id", "offense_pct"])
            rows.append(s[s["game_type"] == "REG"])
    s = pd.concat(rows)
    s["gsis_id"] = s["pfr_player_id"].map(pl.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"])
    return s.groupby(["season", "gsis_id"])["offense_pct"].mean()


def season_table(lg_cols=("pts_bdsm", "pts_league")):
    w = weekly_all()
    f = ffo_all()
    w = w.merge(f, on=["season", "week", "gsis_id"], how="left")
    w["second_half"] = w["week"] >= 9
    g = w.groupby(["season", "gsis_id"])
    s = g.agg(games=("week", "nunique"), tgt=("targets", "sum"), car=("carries", "sum"), att=("attempts", "sum"),
              tshare=("target_share", "mean"), wopr=("wopr", "mean"), xfp=("xfp", "sum"), fp=("fp", "sum"),
              team=("team", lambda x: x.value_counts().index[0]), pos=("position", "first"),
              **{c: (c, "sum") for c in lg_cols}).reset_index()
    h2 = w[w["second_half"]].groupby(["season", "gsis_id"]).agg(g2=("week", "nunique"), p2=("pts_bdsm", "sum"))
    s = s.join(h2, on=["season", "gsis_id"])
    for c in ["tgt", "car", "att", "xfp", "fp"] + list(lg_cols):
        s[c + "_g"] = s[c] / s["games"].clip(lower=1)
    s["eff_g"] = s["fp_g"] - s["xfp_g"]
    s["h2_ppg"] = s["p2"] / s["g2"]
    gm = pd.read_parquet(os.path.join(DATA, "games.parquet"))
    gm = gm[(gm["game_type"] == "REG") & (gm["week"] <= 17)]
    tg = pd.concat([gm[["season", "home_team"]].rename(columns={"home_team": "team"}),
                    gm[["season", "away_team"]].rename(columns={"away_team": "team"})]).groupby(["season", "team"]).size()
    s["team_games"] = [tg.get((a, b), 16) for a, b in zip(s["season"], s["team"])]
    s["missed"] = (s["team_games"] - s["games"]).clip(lower=0)
    # team offense
    t = w.groupby(["season", "team"]).agg(t_att=("attempts", "sum"), t_pts=("pts_bdsm", "sum"), t_tgt=("targets", "sum"),
                                          t_car=("carries", "sum"))
    t = t.div(pd.Series(tg).reindex(t.index).fillna(16).values, axis=0).add_suffix("_g")
    return s, t, w


def coaches():
    gm = pd.read_parquet(os.path.join(DATA, "games.parquet"))
    gm = gm[gm["game_type"] == "REG"]
    c = pd.concat([gm[["season", "week", "home_team", "home_coach"]].set_axis(["season", "week", "team", "coach"], axis=1),
                   gm[["season", "week", "away_team", "away_coach"]].set_axis(["season", "week", "team", "coach"], axis=1)])
    first = c.sort_values("week").groupby(["season", "team"])["coach"].first()     # week-1 coach (hired in winter)
    last = c.sort_values("week").groupby(["season", "team"])["coach"].last()
    return first, last


def main_qbs():
    gm = pd.read_parquet(os.path.join(DATA, "games.parquet"))
    gm = gm[gm["game_type"] == "REG"]
    q = pd.concat([gm[["season", "home_team", "home_qb_id"]].set_axis(["season", "team", "qb"], axis=1),
                   gm[["season", "away_team", "away_qb_id"]].set_axis(["season", "team", "qb"], axis=1)])
    return q.groupby(["season", "team"])["qb"].agg(lambda x: x.value_counts().index[0])


# ------------------------------------------------------------------ features
TEAMFIX = M1.TEAMFIX


def iso_points(train_pool, col_rank, target, test_vals, pos):
    from sklearn.isotonic import IsotonicRegression
    t = train_pool[(train_pool["pos"] == pos)].dropna(subset=[col_rank])
    if len(t) < 10:
        return np.full(len(test_vals), np.nan)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(t[col_rank], t[target])
    return iso.predict(np.nan_to_num(test_vals, nan=t[col_rank].max() + 50))


def build():
    pl = pd.read_parquet(os.path.join(DATA, "players.parquet"))
    pl = pl.drop_duplicates("gsis_id")
    s, team_off, w = season_table()
    snap = snaps_all(pl)
    s["snap_pct"] = [snap.get((a, b), np.nan) for a, b in zip(s["season"], s["gsis_id"])]
    coach_first, coach_last = coaches()
    qbs = main_qbs()
    comb = pd.read_parquet(os.path.join(DATA, "combine.parquet"))
    comb = comb.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")
    pfr = pl.set_index("gsis_id")["pfr_id"]
    v1 = M1.load_all()                                   # v1 features (pools, other FFC ADPs, ECR, contracts)
    out = []
    for y in SEASONS:
        d = v1[v1["season"] == y].copy()
        d["team_n"] = d["team"].astype(str).str.upper().replace(TEAMFIX)
        prior_pools = v1[v1["season"] < y]
        # market: ADP-implied points (and ECR on the same curves) by position
        for lg in ["bdsm", "league"]:
            d[f"mkt_{lg}"] = np.nan
            d[f"mkt_ecr_{lg}"] = np.nan
            for p in POS:
                m = d["pos"] == p
                d.loc[m, f"mkt_{lg}"] = iso_points(prior_pools, "adp_ffc", f"pts_{lg}", d.loc[m, "adp_ffc"].values, p)
                if d["fp_ecr"].notna().any():
                    d.loc[m, f"mkt_ecr_{lg}"] = iso_points(prior_pools, "adp_ffc", f"pts_{lg}", d.loc[m, "fp_ecr"].values, p)
        d["ecr_log"] = np.log(d["fp_ecr"])
        d["ecr_minus_adp"] = d["ecr_log"] - d["adp_log"]
        d["ecr_pos_rank"] = d.groupby("pos")["fp_ecr"].rank()
        ffc_cols = [c for c in d if c.startswith("adp_ffc_") and c.endswith(("_12", "_10", "_14")) and not c.endswith("_diff")]
        d["adp_consensus_log"] = np.log(d[["adp_ffc"] + ffc_cols]).mean(axis=1)
        # player history beyond v1
        s1 = s[s["season"] == y - 1].set_index("gsis_id")
        s2 = s[s["season"] == y - 2].set_index("gsis_id")
        sc = s[s["season"] < y]
        for c in ["xfp_g", "eff_g", "h2_ppg", "snap_pct", "missed", "tgt_g", "car_g"]:
            d["q1_" + c] = d["gsis_id"].map(s1[c])
        for c in ["xfp_g", "eff_g", "missed"]:
            d["q2_" + c] = d["gsis_id"].map(s2[c])
        car = sc.groupby("gsis_id").agg(cg=("games", "sum"), ctg=("team_games", "sum"), cx=("xfp", "sum"),
                                         cfp=("fp", "sum"))
        d["career_missed_rate"] = d["gsis_id"].map(1 - car["cg"] / car["ctg"].clip(lower=1))
        d["career_eff_g"] = d["gsis_id"].map((car["cfp"] - car["cx"]) / car["cg"].clip(lower=1))
        # combine (pre-draft) for players in their first 3 seasons
        cb = d["gsis_id"].map(pfr).map(comb["forty"]), d["gsis_id"].map(pfr).map(comb["wt"])
        young = (d["years_pro"] <= 2) | d["years_pro"].isna()
        d["forty"] = cb[0].where(young)
        d["weight"] = cb[1].where(young)
        d["speed_score"] = (d["weight"] * 200 / d["forty"] ** 4).where(young)
        # team context (team this season per FFC)
        tm = d["team_n"]
        d["hc_change"] = [float(coach_first.get((y, t), "a") != coach_last.get((y - 1, t), "b")) if (y - 1, t) in coach_last.index
                          else np.nan for t in tm]
        for c in ["t_att_g", "t_pts_g", "t_tgt_g", "t_car_g"]:
            d["team_" + c] = [team_off[c].get((y - 1, t), np.nan) for t in tm]
        # QB on his team this year: best ADP QB of the team (market's view), his implied points; changed vs last year?
        qb = d[d["pos"] == "QB"].sort_values("adp_ffc").drop_duplicates("team_n").set_index("team_n")
        d["team_qb_mkt"] = tm.map(qb["mkt_bdsm"])
        d["team_qb_changed"] = [float(qb["gsis_id"].get(t) != qbs.get((y - 1, t))) if t in qb.index and (y - 1, t) in qbs.index
                                else np.nan for t in tm]
        # competition: teammates' market points (same position / all pass catchers), my rank on the team at my position
        d["mate_same_pos_mkt"] = d.groupby(["team_n", "pos"])["mkt_bdsm"].transform("sum") - d["mkt_bdsm"]
        pc = d["pos"].isin(["WR", "TE", "RB"])
        tot_pc = d[pc].groupby("team_n")["mkt_bdsm"].sum()
        d["mate_catchers_mkt"] = tm.map(tot_pc) - np.where(pc, d["mkt_bdsm"], 0)
        d["team_pos_rank"] = d.groupby(["team_n", "pos"])["adp_ffc"].rank()
        # vacated opportunity: last season's team targets / carries by players now listed on a different team
        prev = s1.reset_index()
        moved = set(d.loc[d["team_changed"] == 1, "gsis_id"])
        pt = prev.assign(team=prev["team"].astype(str).str.upper().replace(TEAMFIX))
        vac_t = pt[pt["gsis_id"].isin(moved)].groupby("team")["tgt"].sum() / pt.groupby("team")["tgt"].sum()
        vac_c = pt[pt["gsis_id"].isin(moved)].groupby("team")["car"].sum() / pt.groupby("team")["car"].sum()
        d["team_vacated_tgt"] = tm.map(vac_t).fillna(0)
        d["team_vacated_car"] = tm.map(vac_c).fillna(0)
        # his own team's prior-season numbers if he changed teams are already in p1_*; new-team context above
        out.append(d)
        print(y, len(d), flush=True)
    f = pd.concat(out, ignore_index=True)
    f.to_parquet(FEAT_PATH, index=False)
    return f


# ------------------------------------------------------------------ models
BASE_EXCLUDE = {"player", "pos", "team", "team_n", "key", "gsis_id", "season", "matched", "pts_bdsm", "pts_league",
                "bonus", "games", "c_type", "pred", "pred_adpvbd", "adp_ffc_high", "adp_ffc_low"}


def feature_cols(df, lg, sets):
    hist = [c for c in df if c.startswith(("p1_", "p2_", "q1_", "q2_", "career_"))] + ["team_changed"]
    player = ["age", "years_pro", "rookie", "draft_round", "draft_overall", "forty", "weight", "speed_score"]
    contract = ["c_apy", "c_gtd_share", "c_years_left", "c_contract_year", "c_new_deal", "c_rookie_deal", "c_apy_pos_rank"]
    team = [c for c in df if c.startswith(("team_", "mate_", "hc_change")) and c not in ("team_n", "team_changed")]
    market = M1.FEATS_BASE + ["adp_consensus_log", f"mkt_{lg}", "ecr_log", "ecr_minus_adp", "ecr_pos_rank", f"mkt_ecr_{lg}"]
    market += [c for c in df if c in ("adp_yahoo_diff", "adp_mfl_diff")]
    groups = {"market": market, "hist": hist, "player": player, "contract": contract, "team": team}
    cols = []
    for g in sets:
        cols += groups[g]
    return [c for c in dict.fromkeys(cols) if c in df] + ["pos_code"]


def gbm(train, test, feats, y_tr, cfg, w_tr=None, seed0=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats = [c for c in feats if c == "pos_code" or train[c].nunique() >= 2]
    preds = []
    rng = np.random.RandomState(seed0)
    for b in range(cfg["bag"]):
        idx = rng.randint(0, len(train), len(train))
        m = HistGradientBoostingRegressor(max_iter=cfg["max_iter"], learning_rate=cfg["lr"], max_depth=cfg["depth"],
                                          min_samples_leaf=cfg["leaf"], l2_regularization=cfg["l2"],
                                          categorical_features=[feats.index("pos_code")], random_state=b)
        m.fit(train[feats].iloc[idx], y_tr[idx], sample_weight=None if w_tr is None else w_tr[idx])
        preds.append(m.predict(test[feats]))
    return np.mean(preds, axis=0)


def rank_model(train, test, feats, target, cfg):
    """order within position: LightGBM lambdarank (groups = season x position, relevance = points decile) or a
    regression on the within-position percentile; recent seasons weighted more (half-life cfg['hl'] seasons)."""
    import lightgbm as lgb
    feats = [c for c in feats if c == "pos_code" or train[c].nunique() >= 2]
    tr = train.sort_values(["season", "pos"]).copy()
    pct = tr.groupby(["season", "pos"])[target].rank(pct=True)
    y_last = tr["season"].max()
    w = 0.5 ** ((y_last - tr["season"]) / cfg.get("hl", 99))
    preds = []
    for b in range(cfg["bag"]):
        rng = np.random.RandomState(b)
        keep = rng.rand(len(tr)) < 0.8
        t = tr[keep]
        if cfg["target"] == "rank":
            grp = t.groupby(["season", "pos"]).size().values
            rel = np.minimum((pct[keep] * 10).astype(int), 9)
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=cfg["max_iter"], learning_rate=cfg["lr"],
                               num_leaves=2 ** cfg["depth"], min_child_samples=cfg["leaf"], reg_lambda=cfg["l2"],
                               random_state=b, verbose=-1, label_gain=list(range(10)))
            m.fit(t[feats], rel, group=grp)
        else:
            m = lgb.LGBMRegressor(n_estimators=cfg["max_iter"], learning_rate=cfg["lr"], num_leaves=2 ** cfg["depth"],
                                  min_child_samples=cfg["leaf"], reg_lambda=cfg["l2"], random_state=b, verbose=-1,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
            m.fit(t[feats], pct[keep], sample_weight=w[keep])
        p = m.predict(test[feats])
        preds.append(pd.Series(p, index=test.index).groupby(test["pos"]).rank(pct=True).values)
    return np.mean(preds, axis=0)


def predict_season(d, y, lg, cfg):
    train, test = d[(d["season"] < y)], d[d["season"] == y].copy()
    assert train["season"].max() < y
    feats = feature_cols(d, lg, cfg["sets"])
    target = f"pts_{lg}"
    if cfg.get("target") in ("rank", "pct"):
        # ordering score within position -> points: map onto the market's points at the same within-position rank
        sc = rank_model(train, test, feats, target, cfg)
        # blend with the market's order: FFC ADP and FP expert rank (when there), as within-position percentiles
        mkt_rank = test[["adp_log", "ecr_log"]].mean(axis=1)
        mpct = (-mkt_rank).groupby(test["pos"]).rank(pct=True).values
        mix = cfg.get("mix", 1.0)
        test["score"] = mix * sc + (1 - mix) * mpct
        mk = test[f"mkt_{lg}"].fillna(0)
        test["pred"] = 0.0
        for p in POS:
            m = test["pos"] == p
            order = test.loc[m, "score"].rank(ascending=False, method="first").astype(int).values
            curve = np.sort(mk[m].values)[::-1]
            test.loc[m, "pred"] = curve[order - 1]
        test["pred_A"] = test["pred_B"] = test["pred"]
        test["pred_M"] = mk.values
        return test
    a = gbm(train, test, feats, train[target].values, cfg)
    # B: per game x games
    tg = train[train["games"] > 0]
    ppg = gbm(tg, test, feats, (tg[target] / tg["games"]).values, cfg, w_tr=tg["games"].values, seed0=1)
    tgames = lambda yy: np.where(yy >= 2021, 17, 16)                 # games a team plays in Weeks 1-17
    gshare = gbm(train, test, feats, (train["games"] / tgames(train["season"].values)).clip(upper=1).values, cfg, seed0=2)
    b = ppg * np.clip(gshare, 0.05, 1) * tgames(y)
    mkt = test[f"mkt_{lg}"].fillna(0).values
    wA, wB, wM = cfg["w"]
    test["pred"] = wA * a + wB * b + wM * mkt
    test["pred_A"], test["pred_B"], test["pred_M"] = a, b, mkt
    return test


def evaluate(d, seasons, lg, cfg, verbose=False):
    res = {}
    for y in seasons:
        t = predict_season(d, y, lg, cfg)
        repl = M1.replacement(d[d["season"] < y], lg)
        r = {"ours": M1.score(t, "pred", lg, False, repl), "ffc": M1.score(t, "adp_ffc", lg, True, repl),
             "market_pts": M1.score(t.assign(pred_mkt=t["pred_M"]), "pred_mkt", lg, False, repl)}
        for k in ["A", "B"]:
            r["only_" + k] = M1.score(t.assign(**{"pred_" + k + "x": t["pred_" + k]}), "pred_" + k + "x", lg, False, repl)
        if t["fp_ecr"].notna().sum() > 100:
            r["ecr"] = M1.score(t.assign(fp_ecr=t["fp_ecr"].fillna(t["fp_ecr"].max() + 1)), "fp_ecr", lg, True, repl)
        for c in ["adp_yahoo", "adp_mfl"]:
            if c in t and t[c].notna().sum() > 100:
                r[c[4:]] = M1.score(t.assign(**{c: t[c].fillna(t[c].max() + 1)}), c, lg, True, repl)
        res[y] = r
        if verbose:
            print(y, lg, {k: (round(v["pos_mean"], 3), round(v["overall"], 3)) for k, v in r.items()}, flush=True)
    return res


# frozen Nov 30 from 2013-2019 tuning (vs FFC ADP within position, BDSM / The League):
#   points model A+B        +0.041 (SE 0.021)
#   within-position order   +0.053 (0.028) / +0.043 (0.022)    lambdarank +0.034 (0.020), recency weighting worse
#   order, 50/50 with market (FFC ADP + FP ECR when there)  +0.037 (0.016) / +0.039 (0.018)   <- chosen: same gain,
#   least variance, and it carries the expert consensus the training years never had. Its order is mapped onto the
#   market's points curve, so it never claims a bigger spread than the market (v1's overconfidence made it reach).
CONFIG = {"sets": ["market", "hist", "player", "team"], "bag": 8, "max_iter": 300, "lr": 0.04, "depth": 3, "leaf": 20,
          "l2": 1.0, "w": [0.5, 0.5, 0.0], "target": "pct", "mix": 0.5}


def load():
    return pd.read_parquet(FEAT_PATH) if os.path.exists(FEAT_PATH) else build()


def tune():
    d = load()
    grid = [dict(CONFIG)]
    grid += [dict(CONFIG, sets=s) for s in (["market", "hist", "player"], ["market", "hist", "player", "team", "contract"])]
    grid += [dict(CONFIG, w=w) for w in ([1, 0, 0], [0, 1, 0], [0.4, 0.4, 0.2], [0.35, 0.35, 0.3])]
    grid += [dict(CONFIG, depth=4, leaf=30), dict(CONFIG, lr=0.02, max_iter=600), dict(CONFIG, bag=16)]
    log_path = os.path.join(OUT, "board_v2_tune.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else []
    done = {json.dumps(e["cfg"], sort_keys=True) + e["league"] for e in log}
    for cfg in grid:
        for lg in ["bdsm", "league"]:
            if json.dumps(cfg, sort_keys=True) + lg in done:
                continue
            res = evaluate(d, TUNE, lg, cfg)
            s = M1.summarize(res, f"{lg} {cfg}")
            log.append({"cfg": cfg, "league": lg, "summary": s, "by_season": res})
            with open(log_path, "w") as fh:                 # autosave per config
                json.dump(log, fh)


def test():
    d = load()
    out = {}
    for lg in ["bdsm", "league"]:
        res = evaluate(d, TEST, lg, CONFIG, verbose=True)
        out[lg] = {"summary": M1.summarize(res, lg), "by_season": res, "config": CONFIG}
        with open(os.path.join(OUT, "board_v2_test.json"), "w") as fh:
            json.dump(out, fh, indent=1)


def preds():
    """frozen v2's walk-forward predictions, 2013-2025, both leagues (for the strategy tournament)."""
    d = load()
    out = []
    for y in [s for s in SEASONS if s >= 2013]:
        parts = []
        for lg in ["bdsm", "league"]:
            t = predict_season(d, y, lg, CONFIG)
            parts.append(t[["season", "gsis_id", "pred", "fp_ecr"]].rename(columns={"pred": f"pred_{lg}"}))
        out.append(parts[0].merge(parts[1][["gsis_id", "pred_league"]], on="gsis_id"))
        print(y, flush=True)
    pd.concat(out).to_parquet(os.path.join(OUT, "board_v2_preds.parquet"), index=False)


if __name__ == "__main__":
    {"build": build, "tune": tune, "test": test, "preds": preds}[sys.argv[1]]()
