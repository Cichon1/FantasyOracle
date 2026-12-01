"""model/lab22_idp.py — run from a folder with frame.parquet (idp_frame.build output) and sleeper_idp.parquet.
Walk-forward test of the Ezekiel IDP weekly model (Dec 1, 2026).

Train on seasons before the test season (2014+), predict every game of the test season, 2020-2026.
Models (LightGBM):
  direct  : Ezekiel IDP points (L2)
  comp    : one model per scored stat (Poisson), points = scoring-weighted sum
  blend   : mean of direct and comp
Baselines: season-to-date average (shrunk to long average), long EWMA of points, Sleeper's projection scored in
Ezekiel scoring (2022-2026).
Pool: players who played defense (snaps > 0). Head-to-head with Sleeper on the players both cover.
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

SCORE = dict(tkl=1.0, sack=3.0, int=5.0, ff=2.0, fr=2.0, td=6.0, sfty=2.0, pd=1.0, blk=2.0, tfl=1.0, ret_yds=0.1)
COMP = ["tkl", "sack", "tfl", "pd", "int", "ff", "fr"]   # modeled; the rest (td, sfty, blk, ret_yds) via rates

import os
FRAME = os.environ.get("FRAME", "frame.parquet")
f = pd.read_parquet(FRAME)
f = f[(f.season >= 2014) & (f.played == 1) & (f.defense_snaps > 0)].copy()
f["dsnap_x"] = f.dsnap_r * 0.0   # placeholder (dropped)

BASE = [c for c in f.columns if c.endswith(("_r", "_l", "_c", "_ps_l", "_ps_r", "_szn", "_last"))
        ]
CTX = ["games_hist", "seasons_hist", "games_szn", "weeks_since", "same_team", "is_home", "team_spread", "implied",
       "opp_implied", "total_line", "crew_rel", "crew_ast", "inj_q", "inj_d", "prac_dnp", "prac_lim", "vac_tkl",
       "vac_pct", "vac_tkl_g", "vac_pct_g", "age", "draft_pick", "exp", "week_n", "pg_code", "pos_code", "weight",
       "pts_sd_l", "opp_o_sackrate_l", "opp_o_passrate_l"]
FEATS = sorted(set(BASE + CTX) - {"dsnap_x"})
if os.environ.get("NEWF"):
    FEATS = sorted(set(FEATS) | {"ret_tkl", "ret_pct", "ret_tkl_g", "ret_pct_g", "returning", "on_reserve"}
                   | ({"oa_tkl", "oa_sack", "oa_tfl", "oa_pd"} if os.environ.get("NEWF") == "2" else set()))
FEATS = [c for c in FEATS if c in f.columns]
print(len(FEATS), "features")

P = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)
NR = {"direct": 900, "comp": 700}


def fit_predict(tr, te, target, obj, n):
    m = lgb.train({**P, "objective": obj}, lgb.Dataset(tr[FEATS], tr[target]), num_boost_round=n)
    return m.predict(te[FEATS]), m


def run(test_years):
    out = []
    for Y in test_years:
        tr, te = f[f.season < Y], f[f.season == Y].copy()
        te["p_direct"], m = fit_predict(tr, te, "pts", "regression", NR["direct"])
        comp = 0
        for c in COMP:
            te["c_" + c], _ = fit_predict(tr, te, c, "poisson", NR["comp"])
            comp = comp + SCORE[c] * te["c_" + c]
        # rare stats: league per-snap rate of his position group x expected snaps proxy (recent snaps)
        for c in ("td", "sfty", "blk", "ret_yds"):
            rate = tr.groupby("pgroup")[c].mean()
            te["c_" + c] = te.pgroup.map(rate) * (te.dsnap_l.fillna(0) / tr.groupby("pgroup").dsnap.mean().reindex(
                te.pgroup).values)
            comp = comp + SCORE[c] * te["c_" + c]
        te["p_comp"] = comp
        te["p_blend"] = (te.p_direct + te.p_comp) / 2
        # baselines
        te["b_ewm"] = te.pts_l
        k = 4.0
        te["b_szn"] = ((te.pts_szn.fillna(0) * te.games_szn + k * te.pts_l.fillna(te.pts_szn)) /
                       (te.games_szn + k)).fillna(te.pts_l)
        out.append(te)
        if Y == test_years[-1]:
            imp = pd.Series(m.feature_importance("gain"), FEATS).sort_values(ascending=False)
            print((imp / imp.sum()).head(25).round(3).to_string())
        print("done", Y, flush=True)
    return pd.concat(out)


def metrics(d, cols, label):
    rows = []
    for c in cols:
        x = d.dropna(subset=[c])
        e = x[c] - x.pts
        sp = x.groupby(["season", "week", "pgroup"]).apply(
            lambda g: g[c].rank().corr(g.pts.rank()) if len(g) > 5 else np.nan, include_groups=False).mean()
        rows.append(dict(src=c, n=len(x), mae=e.abs().mean(), rmse=np.sqrt((e ** 2).mean()), bias=e.mean(),
                         r2=1 - (e ** 2).sum() / ((x.pts - x.pts.mean()) ** 2).sum(), rank_corr=sp))
    print(f"\n== {label}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:]] or [2020, 2021, 2022, 2023, 2024, 2025, 2026]
    r = run(years)
    r.to_parquet(os.environ.get("OUT", "lab_preds.parquet"))
    cols = ["p_direct", "p_comp", "p_blend", "b_ewm", "b_szn"]
    # relevant pool: regulars (long snap share >= 50%)
    metrics(r[r.dpct_l >= 0.5], cols, "regulars (snap share >= 50%), all test years")
    sl = pd.read_parquet("sleeper_idp.parquet").dropna(subset=["player_id"]).drop_duplicates(
        ["player_id", "season", "week"])
    h = r.merge(sl[["player_id", "season", "week", "sl_pts"]], on=["player_id", "season", "week"])
    for Y in sorted(h.season.unique()):
        metrics(h[h.season == Y], cols + ["sl_pts"], f"vs Sleeper {Y} (both cover, played)")
    metrics(h, cols + ["sl_pts"], "vs Sleeper, all")
    metrics(h[h.dpct_l >= 0.5], cols + ["sl_pts"], "vs Sleeper, regulars")
