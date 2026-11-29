"""How often QB/RB/WR/TE regulars play, by their final injury-report designation (Nov 29, 2026; Bowers, Week 12).

Why: the official weekly projection averages the model with Sleeper and ESPN. The model prices a questionable
player's chance to sit (it learns it from the report features); the two sites' pre-game numbers don't (Bowers, Q
after a Friday DNP: model 8.0, Sleeper 14.1, ESPN 15.1). So the sites' numbers are scaled by these rates before the
blend (weekly_v5.site_availability).

Data: nflverse injury reports (final status + final practice day) 2018 through the latest played week, joined to
nflverse weekly stats (a row = he played). Regulars only: played in one of his team's previous three weeks.
Note: our archived site projections can't test this - ESPN's archive shows 0 for players who ended up inactive and
Sleeper's drops them, so their history already knows who sat.

  python lab21_q_play_rates.py   -> lab/q_play_rates.json
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    inj = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(HERE, "data", "inj", "inj_*.parquet")))])
    inj = inj[(inj["game_type"] == "REG") & inj["position"].isin(["QB", "RB", "WR", "TE"])]
    inj = inj.drop_duplicates(["season", "week", "gsis_id"], keep="last")
    wk = pd.concat([pd.read_parquet(f, columns=["season", "week", "player_id", "season_type"])
                    for f in sorted(glob.glob(os.path.join(HERE, "data", "week_20*.parquet")))])
    wk = wk[(wk["season_type"] == "REG") & (wk["season"] >= 2018)]
    played = set(zip(wk["season"], wk["week"], wk["player_id"]))
    prior = {(s, w + k, g) for s, w, g in played for k in (1, 2, 3)}
    inj = inj[inj["week"] <= inj["season"].map(wk.groupby("season")["week"].max())]
    ps = inj["practice_status"].fillna("")
    inj["grp"] = np.select([inj["report_status"] == "Doubtful",
                            (inj["report_status"] == "Questionable") & ps.str.startswith("Did Not"),
                            (inj["report_status"] == "Questionable") & ps.str.startswith("Limited"),
                            (inj["report_status"] == "Questionable") & ps.str.startswith("Full"),
                            inj["report_status"] == "Questionable"],
                           ["Doubtful", "Q+DNP", "Q+Limited", "Q+Full", "Q"], "")
    x = inj[(inj["grp"] != "").values & np.array([k in prior for k in zip(inj["season"], inj["week"], inj["gsis_id"])])].copy()
    x["played"] = [k in played for k in zip(x["season"], x["week"], x["gsis_id"])]
    q_all = x[x["grp"].str.startswith("Q")]
    out = {"rates": {g: round(float(v), 3) for g, v in x.groupby("grp")["played"].mean().items()},
           "n": {g: int(v) for g, v in x.groupby("grp").size().items()},
           "rates_2023_on": {g: round(float(v), 3) for g, v in x[x["season"] >= 2023].groupby("grp")["played"].mean().items()},
           "by_position": x.groupby(["grp", "position"])["played"].mean().round(3).unstack().to_dict("index"),
           "seasons": [int(x["season"].min()), int(x["season"].max())]}
    out["rates"]["Q"] = round(float(q_all["played"].mean()), 3)        # Q with any (or no) practice line
    # the model's own weekly projection by designation (walk-forward predictions 2023-2026, lab/sim_rows.parquet,
    # inactive players included as 0): actual / projected, shrunk toward 1 (10 rows' worth), and its bootstrap SE
    sr = pd.read_parquet(os.path.join(HERE, "lab", "sim_rows.parquet"))
    sr = sr[sr["season_type"] == "REG"] if "season_type" in sr else sr
    sr = sr.merge(inj[["season", "week", "gsis_id", "grp"]], left_on=["season", "week", "player_id"],
                  right_on=["season", "week", "gsis_id"], how="left")
    sr = sr[sr["pred"] >= 1]
    rng = np.random.default_rng(0)
    ratio, se = {}, {}
    for g, t in sr.groupby(sr["grp"].fillna("")):
        if g == "":
            continue
        a, pr = t["fantasy_points_ppr"].values, t["pred"].values
        m = 10 * pr.mean()
        ratio[g] = round(float((a.sum() + m) / (pr.sum() + m)), 3)
        bs = [((a[i].sum() + m) / (pr[i].sum() + m)) for i in (rng.integers(0, len(a), len(a)) for _ in range(500))]
        se[g] = round(float(np.std(bs)), 3)
    out["model_ratio"], out["model_ratio_se"] = ratio, se
    out["model_ratio_n"] = {g: int(v) for g, v in sr.groupby("grp").size().items()}
    json.dump(out, open(os.path.join(HERE, "lab", "q_play_rates.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
