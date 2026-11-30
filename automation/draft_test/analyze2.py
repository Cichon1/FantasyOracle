"""Tournament v2 analysis. Season = unit of evidence (per-season means, then mean and SE across seasons).

Each seat is paired with the plain-ADP control in the same simulated league AND the same in-season mode, so
"d_*" = this draft minus the ADP draft, both managed the same way. Also: active minus typical for the same draft
(does a draft make in-season moves worth more?), boards compared within strategy, rolling walk-forward 2021-2025
with four look-backs, per-season rankings, slot bands.

  python automation/draft_test/analyze2.py [results dir]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "tourney2")
LOOKBACKS = {"all prior": None, "last 5": 5, "last 3": 3, "recency (half-life 3)": "hl3"}
MET = ["title", "playoffs", "wins", "pf_rel"]


def load():
    d = pd.concat([pd.read_parquet(os.path.join(SRC, f)) for f in os.listdir(SRC) if f.endswith(".parquet")], ignore_index=True)
    d["seat"] = d["strategy"] + np.where(d["board"] == "-", "", " | " + d["board"])
    key = ["league", "season", "slot", "sim", "mode"]
    base = d[d["strategy"] == "c_adp"].set_index(key)[MET]
    d = d.join(base, on=key, rsuffix="_ctl")
    for m in MET:
        d["d_" + m] = d[m] - d[m + "_ctl"]
    d["d_pf"] = 100 * d["d_pf_rel"]
    return d


def season_means(d):
    return d.groupby(["league", "mode", "seat", "season"])[["title", "playoffs", "wins", "d_title", "d_playoffs", "d_wins", "d_pf", "trades"]].mean().reset_index()


def across(s, seasons=None):
    x = s if seasons is None else s[s["season"].isin(seasons)]
    g = x.groupby(["league", "mode", "seat"])
    o = g[["title", "playoffs", "d_title", "d_playoffs", "d_wins", "d_pf", "trades"]].mean()
    n = g.size()
    for c in ["d_title", "d_wins", "d_pf"]:
        o["se_" + c[2:]] = g[c].std(ddof=1) / np.sqrt(n)
    o["seasons"] = n
    o["title_up_in"] = g["d_title"].apply(lambda v: int((v > 0).sum()))
    o["t_title"] = o["d_title"] / o["se_title"]
    return o.reset_index()


def weights(seasons, y, lb):
    prior = [s for s in seasons if s < y]
    if lb is None:
        return {s: 1.0 for s in prior}
    if lb == "hl3":
        return {s: 0.5 ** ((y - 1 - s) / 3) for s in prior}
    return {s: 1.0 for s in prior[-lb:]}


def walk_forward(s, metric="d_title"):
    out = []
    for (lg, mode), x in s.groupby(["league", "mode"]):
        seasons = sorted(x["season"].unique())
        for y in [2021, 2022, 2023, 2024, 2025]:
            if y not in seasons:
                continue
            for name, lb in LOOKBACKS.items():
                w = weights(seasons, y, lb)
                h = x[x["season"].isin(w)]
                cnt = h.groupby("seat")["season"].nunique()
                h = h[h["seat"].isin(cnt[cnt == len(w)].index) & (h["seat"] != "c_adp")]
                if h.empty:
                    continue
                sc = h.groupby("seat").apply(lambda t: np.average(t[metric], weights=t["season"].map(w)))
                pick = sc.idxmax()
                r = x[(x["season"] == y) & (x["seat"] == pick)].iloc[0]
                out.append({"league": lg, "mode": mode, "test_season": y, "lookback": name, "picked": pick,
                            "test_d_title": r["d_title"], "test_d_wins": r["d_wins"], "test_d_pf": r["d_pf"]})
    return pd.DataFrame(out)


def interaction(d):
    """active minus typical for the same draft (same league / slot / sim): title, wins."""
    key = ["league", "season", "slot", "sim", "seat"]
    a = d[d["mode"] == "active"].set_index(key)[["title", "wins", "pf_rel"]]
    t = d[d["mode"] == "typical"].set_index(key)[["title", "wins", "pf_rel"]]
    x = (a - t).dropna().reset_index()
    s = x.groupby(["league", "seat", "season"])[["title", "wins"]].mean().reset_index()
    g = s.groupby(["league", "seat"])
    o = g[["title", "wins"]].mean().add_prefix("active_gain_")
    o["se_title"] = g["title"].std(ddof=1) / np.sqrt(g.size())
    return o.reset_index()


def main():
    d = load()
    s = season_means(d)
    os.makedirs(RES, exist_ok=True)
    s.to_csv(os.path.join(RES, "t2_by_season.csv"), index=False)
    a_all, a_rec = across(s), across(s, range(2020, 2026))
    a_all.to_csv(os.path.join(RES, "t2_overall_2013_2025.csv"), index=False)
    a_rec.to_csv(os.path.join(RES, "t2_overall_2020_2025.csv"), index=False)
    wf = walk_forward(s)
    if wf.empty:
        wf = pd.DataFrame(columns=["league", "mode", "test_season", "lookback", "picked", "test_d_title", "test_d_wins", "test_d_pf"])
    wf.to_csv(os.path.join(RES, "t2_walk_forward.csv"), index=False)
    ia = interaction(d)
    ia.to_csv(os.path.join(RES, "t2_active_gain.csv"), index=False)
    d["band"] = pd.cut(d["slot"], [0, 3, 9, 12], labels=["1-3", "4-9", "10-12"])
    sb = d.groupby(["league", "mode", "band", "seat", "season"], observed=True)[["d_title", "d_wins"]].mean().reset_index()
    sb = sb.groupby(["league", "mode", "band", "seat"], observed=True).agg(d_title=("d_title", "mean"), d_wins=("d_wins", "mean"),
                                                                           se=("d_title", lambda v: v.std(ddof=1) / np.sqrt(len(v)))).reset_index()
    sb.to_csv(os.path.join(RES, "t2_by_slot_band.csv"), index=False)
    # per-season ranking of strategies (by title gain vs ADP), typical + active
    rk = s[s["seat"] != "c_adp"].copy()
    rk["rank"] = rk.groupby(["league", "mode", "season"])["d_title"].rank(ascending=False)
    rk.to_csv(os.path.join(RES, "t2_rank_by_season.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["seat", "title", "d_title", "se_title", "title_up_in", "d_wins", "se_wins", "d_pf", "trades"]
    for lg in ["bdsm", "league"]:
        for mode in ["typical", "active"]:
            x = a_all[(a_all["league"] == lg) & (a_all["mode"] == mode)].sort_values("d_title", ascending=False)
            print(f"\n== {lg} / {mode}: 2013-2025\n", x[cols].head(14).round(3).to_string(index=False))
            print(" bottom:", x[cols].tail(4).round(3).to_string(index=False, header=False))
            x = a_rec[(a_rec["league"] == lg) & (a_rec["mode"] == mode)].sort_values("d_title", ascending=False)
            print(f"\n== {lg} / {mode}: 2020-2025\n", x[cols].head(8).round(3).to_string(index=False))
    print("\n== active minus typical (same draft)\n", ia.sort_values(["league", "active_gain_title"], ascending=[True, False]).groupby("league").head(8).round(3).to_string(index=False))
    print("\n== walk-forward\n", wf.groupby(["league", "mode", "lookback"])[["test_d_title", "test_d_wins", "test_d_pf"]].mean().round(3))
    print(wf.groupby(["league", "mode"])["picked"].agg(lambda v: v.value_counts().head(3).to_dict()))


if __name__ == "__main__":
    main()
