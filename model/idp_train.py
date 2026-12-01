"""Train the Ezekiel 25.17 IDP models (Dec 1, 2026) and save them to model/idp/.

  python model/idp_train.py --data model/data --out model/idp            # final models, every finished game
  python model/idp_train.py --data model/data --out /tmp/x --before 2026  # walk-forward: seasons before 2026 only

Models (LightGBM, the configuration tested in the walk-forward lab, Dec 1):
  direct   Ezekiel IDP points per game played (L2)
  comp     one Poisson model per stat: combined tackles, sacks, TFL, passes defended, INT, forced fumbles,
           fumble recoveries; points = Ezekiel-weighted sum, plus position-group per-snap rates for defensive TDs,
           safeties, blocked kicks and return yards
  final    (direct + comp) / 2
Trained on every regular-season game a player took a defensive snap, 2014 on.
"""
import argparse
import json
import os
import sys

import lightgbm as lgb
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idp_frame as F  # noqa: E402

COMP = ["tkl", "sack", "tfl", "pd", "int", "ff", "fr"]
RARE = ["td", "sfty", "blk", "ret_yds"]
P = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)
ROUNDS = {"direct": 900, "comp": 700}


def train_rows(f):
    return f[(f.season >= 2014) & (f.played == 1) & (f.defense_snaps > 0) & ~f.upcoming]


def fit(tr, feats, out):
    os.makedirs(out, exist_ok=True)
    m = lgb.train({**P, "objective": "regression"}, lgb.Dataset(tr[feats], tr["pts"]), ROUNDS["direct"])
    m.save_model(os.path.join(out, "direct.txt"))
    for c in COMP:
        m = lgb.train({**P, "objective": "poisson"}, lgb.Dataset(tr[feats], tr[c]), ROUNDS["comp"])
        m.save_model(os.path.join(out, f"comp_{c}.txt"))
    rare = {c: tr.groupby("pgroup")[c].mean().to_dict() for c in RARE}
    snaps = tr.groupby("pgroup").dsnap.mean().to_dict()
    json.dump({"features": feats, "rare": rare, "snaps": snaps, "seasons": [int(tr.season.min()), int(tr.season.max())],
               "rows": len(tr), "last_game": int(tr.gidx.max())}, open(os.path.join(out, "meta.json"), "w"), indent=1)


def load(out):
    meta = json.load(open(os.path.join(out, "meta.json")))
    ms = {"direct": lgb.Booster(model_file=os.path.join(out, "direct.txt"))}
    for c in COMP:
        ms[c] = lgb.Booster(model_file=os.path.join(out, f"comp_{c}.txt"))
    return ms, meta


def predict(f, ms, meta):
    """Adds p_direct, c_<stat>, p_comp and proj (points if he plays) to f."""
    X = f[meta["features"]]
    f = f.copy()
    f["p_direct"] = ms["direct"].predict(X)
    comp = 0.0
    for c in COMP:
        f["c_" + c] = ms[c].predict(X)
        comp = comp + F.SCORE[c] * f["c_" + c]
    for c in RARE:
        rate = f.pgroup.map(meta["rare"][c]).astype(float)
        f["c_" + c] = rate * f.dsnap_l.fillna(0) / f.pgroup.map(meta["snaps"]).astype(float)
        comp = comp + F.SCORE[c] * f["c_" + c]
    f["p_comp"] = comp
    f["proj"] = ((f.p_direct + f.p_comp) / 2).clip(lower=0)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="idp")
    ap.add_argument("--before", type=int, default=None, help="train only on seasons before this one")
    ap.add_argument("--season", type=int, default=2026)
    a = ap.parse_args()
    f = F.build(a.data, years=range(2012, a.season + 1))
    tr = train_rows(f)
    if a.before:
        tr = tr[tr.season < a.before]
    fit(tr, F.features(f), a.out)
    print("trained on", len(tr), "games,", tr.season.min(), "-", tr.season.max())


if __name__ == "__main__":
    main()
