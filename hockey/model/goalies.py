"""Goalie model: fantasy points per start x expected starts.
Per start: shots faced, save % (heavily regressed: the noisiest stat in hockey), win rate, shutout rate.
"""
import sys, json, copy
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/nhl")
import model as M

G = pd.read_csv(M.D + "nhl_goalies.csv"); G["season"] = G.s // 10000
E = pd.read_csv(M.D + "nhl_early_season.csv"); E["season"] = E.s // 10000
EG = E[E.goalie == 1].copy()
GSC = dict(w=5, ga=-3, sv=0.6, so=5)  # Boat Crew 2 goalie scoring

GP = dict(w=(1, .5, .25), k_sv=1500, k_sa=15, k_w=40, k_so=120, w_cur=2.0)


def project(target, p=GP, current=None):
    hist = G[G.season < target]
    lg = hist[hist.season >= target - 3]
    lg_sv = lg.sv.sum() / lg.sa.sum()
    lg_sa = lg.sa.sum() / lg.gp.sum()
    lg_w = lg.w.sum() / lg.gs.sum()
    lg_so = lg.so.sum() / lg.gs.sum()
    frames = [(hist[hist.season == target - i - 1].set_index("id"), p["w"][i]) for i in range(3)]
    if current is not None:
        frames = [(current.set_index("id"), p["w_cur"])] + frames
    ids = set().union(*[set(f.index) for f, _ in frames])
    rows = []
    for pid in ids:
        acc = dict(sv=0, sa=0, gp=0, gs=0, w=0, so=0)
        for f, wt in frames:
            if pid in f.index:
                r = f.loc[pid]
                for k in acc:
                    acc[k] += wt * r[k]
        svp = (acc["sv"] + p["k_sv"] * lg_sv) / (acc["sa"] + p["k_sv"])
        sa = (acc["sa"] + p["k_sa"] * lg_sa) / (acc["gp"] + p["k_sa"])
        wr = (acc["w"] + p["k_w"] * lg_w) / (acc["gs"] + p["k_w"])
        so = (acc["so"] + p["k_so"] * lg_so) / (acc["gs"] + p["k_so"])
        rows.append(dict(id=pid, sv_pct=svp, sa=sa, sv=sa * svp, ga=sa * (1 - svp), w=wr, so=so))
    d = pd.DataFrame(rows)
    d["fp_start"] = sum(d[k] * v for k, v in GSC.items())
    return d


def team_tables(target, current=None, w_cur=1.0):
    """Team win rate per game and shots allowed per game: last season, plus this season so far."""
    last = G[(G.season == target - 1)].copy()
    last = last[~last.tm.astype(str).str.contains(r"\|")]
    t = last.groupby("tm").agg(w=("w", "sum"), gs=("gs", "sum"), sa=("sa", "sum"), gp=("gp", "sum"))
    if current is not None:
        c = current.copy()
        c = c[~c.tm.astype(str).str.contains(r"\|")]
        tc = c.groupby("tm").agg(w=("w", "sum"), gs=("gs", "sum"), sa=("sa", "sum"), gp=("gp", "sum"))
        t = t.add(tc * w_cur, fill_value=0)
    return (t.w / t.gs).to_dict(), (t.sa / t.gs).to_dict()


def project2(target, p, current=None, team_of=None):
    d = project(target, p, current)
    tw, tsa = team_tables(target, current, p.get("w_team_cur", 1.0))
    tm = d.id.map(team_of)
    a = p.get("team_w_share", 0.6)
    d["w"] = (1 - a) * d.w + a * tm.map(tw).fillna(d.w)
    d["fp_start"] = sum(d[k] * v for k, v in GSC.items())
    return d
