"""Daily-lineup simulation for Boat Crew 2 (Yahoo, daily lineups). See project copy for full docstring."""
import numpy as np
import pandas as pd

SLOTS = ["C", "C", "LW", "LW", "RW", "RW", "D", "D", "D", "D", "G", "G"]
ACTIVE = 17


def best_lineup(cands, slots=SLOTS):
    owner = [-1] * len(slots)
    chosen = []
    for val, idx, pos in sorted(cands, key=lambda c: -c[0]):
        seen = [False] * len(slots)
        def aug(i_pos, i):
            for s, sp in enumerate(slots):
                if sp in i_pos and not seen[s]:
                    seen[s] = True
                    if owner[s] == -1 or aug(posof[owner[s]], owner[s]):
                        owner[s] = i
                        return True
            return False
        posof[idx] = pos
        if aug(pos, idx):
            chosen.append(idx)
    best_lineup.owner = owner  # slot -> player index, for points by position
    return chosen


posof = {}

M32 = 0xFFFFFFFF


def urand(a, b, c):
    x = (a ^ ((b * 0x9E3779B1) & M32) ^ ((c * 0x85EBCA77) & M32)) & M32
    x ^= x >> 16; x = (x * 0x7FEB352D) & M32
    x ^= x >> 15; x = (x * 0x846CA68B) & M32
    x ^= x >> 16
    return x / 4294967296


def simulate(players, sched, days, n_sims=200, seed=7, week_days=None):
    P = players.reset_index(drop=True)
    ids = P.nhl_id.astype(int).to_numpy()
    n = len(P)
    pos = [tuple(str(x).split(",")) for x in P.positions]
    val = P.proj_fp_pg.fillna(0).to_numpy()
    p = P.dress_rate.fillna(0).clip(0, 1).to_numpy()
    miss = P.miss_games.fillna(0).to_numpy()
    teams = P.nhl_team.astype(str).to_numpy()
    by_day = sched.groupby("date").team.apply(set).to_dict()
    game_no = {}
    counter = {}
    for d in days:
        for t in sorted(by_day.get(d, ())):
            counter[t] = counter.get(t, 0) + 1
            game_no[(d, t)] = counter[t]
    week_days = set(week_days or [])
    tot = np.zeros(n_sims); wk = np.zeros(n_sims)
    counted = np.zeros(n); started = np.zeros(n); games = np.zeros(n)
    pos_pts = {p: 0.0 for p in set(SLOTS)}
    for s in range(n_sims):
        for di, d in enumerate(days):
            playing = by_day.get(d)
            if not playing:
                continue
            cands = []
            for i in range(n):
                t = teams[i]
                if t in playing and game_no[(d, t)] > miss[i]:
                    if urand(int(ids[i]), di, s) < p[i]:
                        games[i] += 1
                        cands.append((val[i], i, pos[i]))
            if not cands:
                continue
            for i in best_lineup(cands):
                tot[s] += val[i]; counted[i] += val[i]; started[i] += 1
                if d in week_days:
                    wk[s] += val[i]
            for si, i in enumerate(best_lineup.owner):
                if i != -1:
                    pos_pts[SLOTS[si]] += val[i]
    games = games / n_sims
    return dict(pos_pts={k: v / n_sims for k, v in pos_pts.items()}, total=tot.mean(), total_sd=tot.std(), week=wk.mean(), counted=counted / n_sims,
                start_share=np.divide(started / n_sims, games, out=np.zeros(n), where=games > 0))
