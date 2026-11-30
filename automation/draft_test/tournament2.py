"""Draft strategy tournament v2 (Nov 30, 2026; PREREG Changes log). Fixes run 1's handicaps:

  * Every board strategy drafts with ADP timing: it scores each candidate as his value now plus the expected best value
    still there at my next pick without him (availability from his ADP and ADP spread), so it waits on players who'll
    last and takes the ones who won't. Values are roster-aware (bench QB / TE worth little, extra RB / WR depth some).
  * Boards: ADP (FFC ADP as points), board v2 (frozen, board_v2.py), FP expert ranks (2021+).
  * K and DEF are drafted (FFC ADP; real weekly team K / DEF points in each league's scoring, lab17_kdef).
  * Two in-season modes for the test seat; the 11 opponents are always "typical":
      typical  1 waiver move a week (rest-of-season rate gain >= 1.5 pts), K / DEF covered on byes, never proposes
               trades; answers half of the offers it gets and accepts if its lineup gains >= 0.5 pts/wk and the
               player coming in is worth >= 90% of the one going out (rest-of-season rate).
      active   (the in-season recipe from the trade / waiver tournaments) up to 3 waiver moves a week (gain >= 1.0),
               streams DEF every week, proposes the best lineup-fit 1-for-1 trade every week through Week 11
               (own gain >= 1.0 pt/wk, partner gain >= 0.5 by the partner's own numbers).
  * Strategies: run 1's list (value_vs_adp folded into the timing rule) + "qb_te_lean" (the draft the trade / waiver
    tournaments evolved: QB by round 2, TE by round 4, depth from waivers / trades).
  * 12 slots x SIMS leagues per (season, league), common random numbers across every seat config.

  python automation/draft_test/tournament2.py <league> <season> [slots e.g. 1-6]   (SIMS env, default 16)
  output: <OUT2>/<league>_<season>_s<slots>.parquet  (one file per slot as it finishes: autosave + resume)
"""
import os
import sys
import time
from math import erf, sqrt

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import board_data as B  # noqa: E402
import sources as S  # noqa: E402
import tournament as T1  # noqa: E402

IN = os.environ.get("DRAFT_INPUTS", B.OUT)
OUT2 = os.environ.get("OUT2", os.path.join(B.OUT, "tourney2"))
SIMS = int(os.environ.get("SIMS", "16"))
TEAMS = 12
POS = ["QB", "RB", "WR", "TE", "K", "DEF"]
PI = {p: i for i, p in enumerate(POS)}
START = {"bdsm": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "K": 1, "DEF": 1},
         "league": {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "FLEX": 1, "K": 1, "DEF": 1}}
ROUNDS = 15                                       # BDSM 15-man roster; The League 16 incl. the keeper
CAP = {"QB": 2, "RB": 6, "WR": 7, "TE": 2, "K": 1, "DEF": 1}
REPL = {"bdsm": {"QB": 12, "RB": 29, "WR": 30, "TE": 13, "K": 12, "DEF": 12},
        "league": {"QB": 12, "RB": 29, "WR": 41, "TE": 13, "K": 12, "DEF": 12}}
PLAYOFF = {"bdsm": 8, "league": 6}
KEEPER_RANKS = T1.KEEPER_RANKS
SHRINK_K = 4.0
STRATEGIES = ["bpa", "zero_rb", "hero_rb", "robust_rb", "wr_heavy", "early_qb", "late_qb", "elite_te", "late_te",
              "tiers", "upside_late", "handcuff", "qb_te_lean"]
CONTROLS = ["c_adp", "c_ecr", "c_noisy"]
MODES = ["typical", "active"]
TEAMFIX = {"JAC": "JAX", "LA": "LAR", "STL": "LAR", "SD": "LAC", "OAK": "LV", "WSH": "WAS"}


def phi(x):
    return 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))


# ------------------------------------------------------------------ season data
def season_data(y, lg):
    base = T1.season_data(y, lg)                      # skill players: ADP, expectations, weekly points / proj, boards
    P = base["P"].copy()
    bp = pd.read_parquet(os.path.join(IN, "board_v2_preds.parquet"))
    bp = bp[bp["season"] == y].set_index("gsis_id")
    P["b_v2"] = P["gsis_id"].map(bp[f"pred_{lg}"]).fillna(P["exp_season"])
    P = P.drop(columns=["b_ours"])
    # K / DEF team units
    kd = pd.read_parquet(os.path.join(IN, "kdef_weekly_2012_2025.parquet"))
    kd = kd[(kd["league"] == lg)]
    cur, prev = kd[kd["season"] == y], kd[kd["season"] == y - 1]
    teams = sorted(cur["team"].unique())
    fd, _ = S.ffc("ppr", 12, y)
    fd["team_n"] = fd["team"].astype(str).str.upper().replace(TEAMFIX)
    units = []
    for unit, col, ffc_pos in [("K", "k_pts", "PK"), ("DEF", "def_pts", "DEF")]:
        prior = prev.groupby("team")[col].mean()
        adp = fd[fd["position"] == ffc_pos].drop_duplicates("team_n").set_index("team_n")["adp"]
        sd = fd[fd["position"] == ffc_pos].drop_duplicates("team_n").set_index("team_n")["stdev"]
        order = prior.reindex(teams).fillna(prior.mean()).rank(ascending=False)
        for t in teams:
            a = adp.get(t, np.nan)
            units.append({"gsis_id": f"{unit}_{t}", "player": f"{t} {unit}", "pos": unit, "team": t,
                          "adp_ffc": a if a == a else 170 + order[t], "adp_ffc_sd": sd.get(t, 10.0) if a == a else 10.0,
                          "in_pool": a == a, "exp_ppg": float(prior.get(t, prior.mean())),
                          "exp_season": float(prior.get(t, prior.mean())) * 16})
    U = pd.DataFrame(units)
    for c in ["b_adp", "b_v2", "b_ecr", "up80"]:
        if c in P:
            U[c] = U["exp_season"]
    U["ecr"] = np.nan
    n0 = len(P)
    P = pd.concat([P, U], ignore_index=True)
    # weekly points / played / honest projections for units
    pts = np.zeros((17, len(P)))
    played = np.zeros((17, len(P)), bool)
    pts[:, :n0] = base["pts"]
    proj = np.full((17, len(P)), -1.0)
    proj[:, :n0] = base["proj"]
    # rest-of-season rate (ignores this week's availability) for trades / waivers
    rate = np.zeros((17, len(P)))
    cum_pts = np.vstack([np.zeros(n0), np.cumsum(base["pts"] * (base["proj"] >= 0), axis=0)[:-1]])
    cum_g = np.vstack([np.zeros(n0), np.cumsum(base["proj"] >= 0, axis=0)[:-1]])
    rate[:, :n0] = (cum_pts + SHRINK_K * P["exp_ppg"].values[:n0]) / (cum_g + SHRINK_K)
    for j in range(n0, len(P)):
        unit, t = P.at[j, "pos"], P.at[j, "team"]
        col, avg = ("k_pts", "k_avg") if unit == "K" else ("def_pts", "def_avg")
        g = cur[cur["team"] == t].set_index("week")
        for w in range(17):
            if (w + 1) in g.index:
                r = g.loc[w + 1]
                ok = bool(r["played"])
                played[w, j] = ok
                pts[w, j] = r[col] if ok else 0.0
                a = r[avg] if r[avg] == r[avg] else P.at[j, "exp_ppg"]
                rate[w, j] = a
                proj[w, j] = a if ok else -1.0
    P["pi"] = P["pos"].map(PI)
    rep = dict(base["repl"])
    for unit, col in [("K", "k_pts"), ("DEF", "def_pts")]:
        s = prev.groupby("team")[col].sum().sort_values(ascending=False)
        rep[unit] = float(s.iloc[11]) if len(s) > 11 else 0.0
    return {"P": P, "pts": pts, "proj": proj, "rate": rate, "repl": rep, "back": base["back"], "lg": lg, "y": y,
            "pos": P["pi"].values, "adp": P["adp_ffc"].values, "sd": P["adp_ffc_sd"].values}


# ------------------------------------------------------------------ draft
def need_ok(counts, p, rnd, picks_left, lg, opp=True):
    if counts[p] >= CAP[p]:
        return False
    if p in ("QB", "TE") and counts[p] >= 1 and rnd < 10:
        return False
    if p in ("K", "DEF") and rnd < (13 if opp else 14):
        return False
    st = START[lg]
    short = sum(max(0, st[q] - counts[q]) for q in POS)
    flex_short = max(0, st["FLEX"] - sum(max(0, counts[q] - st[q]) for q in ("RB", "WR", "TE")))
    need = short + flex_short
    if picks_left <= need:
        if counts[p] < st[p]:
            return True
        return p in ("RB", "WR", "TE") and short == 0 and flex_short > 0
    return True


def need_mult(counts, p, lg):
    st = START[lg]
    if counts[p] < st[p]:
        return 1.0
    if p in ("RB", "WR", "TE"):
        flex_used = sum(max(0, counts[q] - st[q]) for q in ("RB", "WR", "TE"))
        if flex_used < st["FLEX"]:
            return 0.9
        return 0.6 if p in ("RB", "WR") else 0.25
    return 0.25 if p == "QB" else 0.1


def expected_next(vals, q):
    """E[best value still there at my next pick], players independent, vals sorted desc."""
    o = np.argsort(-vals)
    v, qq = vals[o], q[o]
    surv = np.cumprod(np.r_[1.0, 1 - qq[:-1]])
    return float(np.sum(v * qq * surv))


def seat_pick(cfg, D, avail, counts, roster, rnd, my_next_pick, pick_no, z_bad):
    P, lg = D["P"], D["lg"]
    kind, board = cfg
    adp, sd, posv = D["adp"], D["sd"], P["pos"].values
    picks_left = ROUNDS - rnd + 1
    ok_pos = {p: need_ok(counts, p, rnd, picks_left, lg, opp=False) for p in POS}
    cand = avail & np.array([ok_pos[p] for p in posv])
    if kind == "c_adp":
        return int(np.where(cand)[0][np.argmin(adp[cand])])
    if kind == "c_ecr":
        e = P["ecr"].fillna(9999).values
        return int(np.where(cand)[0][np.argmin(np.where(e < 9999, e, 9999 + adp)[cand])])
    if kind == "c_noisy":
        s = adp + 2.5 * sd * z_bad
        return int(np.where(cand)[0][np.argmin(s[cand])])
    n = counts
    allow = {p: True for p in POS}
    if kind == "zero_rb" and rnd <= 5:
        allow["RB"] = False
    if kind == "hero_rb" and ((rnd <= 2 and n["RB"] >= 1) or 3 <= rnd <= 5):
        allow["RB"] = False
    if kind == "robust_rb" and rnd <= 4 and n["RB"] < 3 and (4 - rnd + 1) <= (3 - n["RB"]):
        allow = {p: p == "RB" for p in POS}
    if kind == "wr_heavy" and rnd <= 4 and n["WR"] < 3 and (4 - rnd + 1) <= (3 - n["WR"]):
        allow = {p: p == "WR" for p in POS}
    if kind == "early_qb" and rnd == 3 and n["QB"] == 0:
        allow = {p: p == "QB" for p in POS}
    if kind == "late_qb" and rnd < 8:
        allow["QB"] = False
    if kind == "elite_te" and rnd == 3 and n["TE"] == 0:
        allow = {p: p == "TE" for p in POS}
    if kind == "late_te" and rnd < 10:
        allow["TE"] = False
    if kind == "qb_te_lean":
        if rnd == 2 and n["QB"] == 0:
            allow = {p: p == "QB" for p in POS}
        elif rnd == 4 and n["TE"] == 0:
            allow = {p: p == "TE" for p in POS}
    c2 = cand & np.array([allow[p] for p in posv])
    if not c2.any():
        c2 = cand
    bcol = P[f"b_{board}"].values
    if kind == "upside_late" and rnd >= 8:
        bcol = np.where(P["up80"].notna(), P["up80"].values, bcol)
    repl = P["pos"].map(D["repl"]).values
    mult = np.array([need_mult(counts, p, lg) for p in POS])[D["pos"]]
    val = (bcol - repl) * mult
    if kind == "handcuff" and rnd >= 10:
        rbs = [i for i in roster if posv[i] == "RB"]
        if rbs:
            b = D["back"].get(min(rbs, key=lambda i: adp[i]))
            if b is not None and c2[b]:
                return int(b)
    idx = np.where(c2)[0]
    if kind == "tiers":
        best, gain = None, -1e9
        for p in POS:
            m = idx[posv[idx] == p]
            if not len(m):
                continue
            later = m[adp[m] > my_next_pick]
            drop = val[m].max() - (val[later].max() if len(later) else val[m].min())
            if drop > gain:
                best, gain = p, drop
        m = idx[posv[idx] == best]
        return int(m[np.argmax(val[m])])
    # ADP timing: value now + expected best value left for my next pick without him
    top = idx[np.argsort(-val[idx])][:40]
    if my_next_pick >= 999:
        return int(top[0])
    q = 1 - phi((my_next_pick - adp[top]) / np.maximum(sd[top], 1.0))     # P(still there at my next pick)
    v = np.maximum(val[top], 0)
    best_i, best_s = top[0], -1e18
    for k in range(min(15, len(top))):
        qq = q.copy()
        qq[k] = 0.0
        s = v[k] + expected_next(v, qq)
        if s > best_s:
            best_s, best_i = s, top[k]
    return int(best_i)


def run_draft(D, seat, seat_cfg, z, z_bad, keepers):
    P, lg = D["P"], D["lg"]
    N = len(P)
    avail = np.ones(N, bool)
    rosters = [[] for _ in range(TEAMS)]
    counts = [{p: 0 for p in POS} for _ in range(TEAMS)]
    for t, k in keepers.items():
        avail[k] = False
        rosters[t].append(k)
        counts[t][P["pos"].iat[k]] += 1
    sampled = D["adp"] + D["sd"] * z
    posv = P["pos"].values
    order = []
    for r in range(ROUNDS):
        order += list(range(TEAMS)) if r % 2 == 0 else list(range(TEAMS))[::-1]
    seat_picks = [i for i, t in enumerate(order) if t == seat]
    for k, t in enumerate(order):
        rnd = k // TEAMS + 1
        if t == seat:
            nxt = [q for q in seat_picks if q > k]
            i = seat_pick(seat_cfg, D, avail, counts[t], rosters[t], rnd, (nxt[0] + 1) if nxt else 999, k + 1, z_bad)
        else:
            picks_left = ROUNDS - rnd + 1
            okp = np.array([need_ok(counts[t], p, rnd, picks_left, lg) for p in POS])
            cand = avail & okp[D["pos"]]
            i = int(np.where(cand)[0][np.argmin(sampled[cand])])
        avail[i] = False
        rosters[t].append(i)
        counts[t][posv[i]] += 1
    return rosters, avail


# ------------------------------------------------------------------ season
def lineup(roster, vals, posi, lg, need_ok_mask=None):
    """best lineup value given per-player values (vals < 0 = can't start)."""
    st = START[lg]
    r = np.array(roster)
    v = vals[r]
    order = r[np.argsort(-v)]
    used, total = [], 0.0
    for p in POS:
        c = [i for i in order if posi[i] == PI[p] and vals[i] >= 0][:st[p]]
        used += c
        total += vals[c].sum()
    fl = [i for i in order if posi[i] in (1, 2, 3) and i not in used and vals[i] >= 0][:st["FLEX"]]
    return total + vals[fl].sum(), used + fl


def score_week(roster, w, D, stream_def=None, cover_byes=None):
    lg, posi = D["lg"], D["pos"]
    proj, pts = D["proj"][w], D["pts"][w]
    r = list(roster)
    extra = []
    for unit in (4, 5):                              # K / DEF: bye cover or streaming (one-week pickup)
        mine = [i for i in r if posi[i] == unit]
        own_ok = any(proj[i] >= 0 for i in mine)
        if (cover_byes is not None and not own_ok) or (stream_def is not None and unit == 5):
            pool = cover_byes if cover_byes is not None else stream_def
            fa = pool[posi[pool] == unit]
            if len(fa):
                b = fa[np.argmax(proj[fa])]
                if proj[b] >= 0 and (not own_ok or proj[b] > max(proj[i] for i in mine)):
                    r = [i for i in r if posi[i] != unit] + [b]
                    extra.append(b)
    _, used = lineup(r, proj, posi, lg)
    return pts[used].sum()


def run_season(D, rosters, avail, sched, seat, mode, rng):
    rosters = [list(r) for r in rosters]
    avail = avail.copy()
    posi, lg = D["pos"], D["lg"]
    wins, pf = np.zeros(TEAMS), np.zeros(TEAMS)
    trades = 0
    for w in range(17):
        rate = D["rate"][w]
        if w >= 1:
            for t in np.lexsort((pf, wins)):
                moves, margin = (3, 1.0) if (t == seat and mode == "active") else (1, 1.5)
                for _ in range(moves):
                    fa = np.where(avail)[0]
                    best_gain, move = margin, None
                    for p in range(4):
                        f = fa[posi[fa] == p]
                        mine = [i for i in rosters[t] if posi[i] == p]
                        if not len(f) or not mine:
                            continue
                        cand = f[np.argmax(rate[f])]
                        worst = min(mine, key=lambda i: rate[i])
                        g = rate[cand] - rate[worst]
                        if g > best_gain:
                            best_gain, move = g, (cand, worst)
                    if not move:
                        break
                    a, d = move
                    rosters[t].remove(d)
                    rosters[t].append(a)
                    avail[a], avail[d] = False, True
            if mode == "active" and 1 <= w <= 10:                 # one proposal a week through Week 11
                trades += propose_trade(D, rosters, seat, rate, rng)
        fa_units = np.where(avail & (posi >= 4))[0]
        sc = np.array([score_week(rosters[t], w, D,
                                  stream_def=fa_units if (t == seat and mode == "active") else None,
                                  cover_byes=fa_units) for t in range(TEAMS)])
        if w < 14:
            for a, b in sched[w]:
                wins[a] += (sc[a] > sc[b]) + 0.5 * (sc[a] == sc[b])
                wins[b] += (sc[b] > sc[a]) + 0.5 * (sc[a] == sc[b])
            pf += sc
        elif w == 14:
            seeds = list(np.lexsort((pf, wins))[::-1])
            n = PLAYOFF[lg]
            if n == 8:
                alive = [seeds[i] if sc[seeds[i]] >= sc[seeds[7 - i]] else seeds[7 - i] for i in range(4)]
                byes = []
            else:
                byes = seeds[:2]
                alive = [seeds[2] if sc[seeds[2]] >= sc[seeds[5]] else seeds[5],
                         seeds[3] if sc[seeds[3]] >= sc[seeds[4]] else seeds[4]]
            playoff = set(seeds[:n])
        elif w == 15:
            if byes:
                lo = sorted(alive, key=lambda t: seeds.index(t))
                pairs = [(byes[0], lo[1]), (byes[1], lo[0])]
            else:
                pairs = [(alive[0], alive[3]), (alive[1], alive[2])]
            alive = [a if sc[a] >= sc[b] else b for a, b in pairs]
        elif w == 16:
            champ = alive[0] if sc[alive[0]] >= sc[alive[1]] else alive[1]
    return wins, pf, playoff, champ, trades


def propose_trade(D, rosters, seat, rate, rng):
    """best 1-for-1 lineup-fit trade for the seat; the partner answers half the time and accepts if it gains >= 0.5
    pts/wk and gets >= 90% of the rate it gives up."""
    posi, lg = D["pos"], D["lg"]
    mine = rosters[seat]
    base_me, _ = lineup(mine, rate, posi, lg)
    best = (1.0, None)
    my_top = [i for i in sorted(mine, key=lambda i: -rate[i]) if posi[i] < 4][:10]
    for t in rng.permutation([x for x in range(TEAMS) if x != seat]):
        theirs = rosters[t]
        base_t, _ = lineup(theirs, rate, posi, lg)
        for j in [x for x in sorted(theirs, key=lambda i: -rate[i]) if posi[x] < 4][:10]:
            for i in my_top:
                if rate[i] < 0.9 * rate[j]:
                    continue
                g_me = lineup([x for x in mine if x != i] + [j], rate, posi, lg)[0] - base_me
                if g_me <= best[0]:
                    continue
                g_t = lineup([x for x in theirs if x != j] + [i], rate, posi, lg)[0] - base_t
                if g_t >= 0.5:
                    best = (g_me, (t, i, j))
    if best[1] is None or rng.random() > 0.5:
        return 0
    t, i, j = best[1]
    rosters[seat].remove(i)
    rosters[seat].append(j)
    rosters[t].remove(j)
    rosters[t].append(i)
    return 1


# ------------------------------------------------------------------ tournament
def configs(D):
    has_ecr = "b_ecr" in D["P"] and D["P"]["ecr"].notna().sum() > 100
    boards = ["adp", "v2"] + (["ecr"] if has_ecr else [])
    cf = [(c, None) for c in CONTROLS if c != "c_ecr" or has_ecr]
    cf += [(s, b) for s in STRATEGIES for b in boards]
    return cf


def run(lg, y, slots):
    os.makedirs(OUT2, exist_ok=True)
    D = season_data(y, lg)
    P = D["P"]
    for slot in slots:
        path = os.path.join(OUT2, f"{lg}_{y}_slot{slot + 1:02d}.parquet")
        if os.path.exists(path):
            continue
        rows, t0 = [], time.time()
        for s in range(SIMS):
            rng = np.random.default_rng([y, slot, s, 7 if lg == "bdsm" else 11])
            z = rng.standard_normal(len(P))
            z_bad = rng.standard_normal(len(P))
            keepers = {}
            if lg == "league":
                skill = np.where(D["pos"] < 4)[0]
                order = skill[np.argsort(D["adp"][skill])]
                teams = rng.permutation(TEAMS)
                keepers = {int(t): int(order[r - 1]) for t, r in zip(teams, KEEPER_RANKS)}
            sched = T1.schedule(rng)
            seed = int(rng.integers(1 << 30))
            for cfg in configs(D):
                rosters, avail = run_draft(D, slot, cfg, z, z_bad, keepers)
                for mode in MODES:
                    if mode == "active" and cfg[0] in ("c_noisy",):
                        continue
                    r2 = np.random.default_rng(seed)
                    wins, pf, playoff, champ, trades = run_season(D, rosters, avail, sched, slot, mode, r2)
                    rows.append({"season": y, "league": lg, "slot": slot + 1, "sim": s, "strategy": cfg[0],
                                 "board": cfg[1] or "-", "mode": mode, "title": float(champ == slot),
                                 "playoffs": float(slot in playoff), "wins": wins[slot], "pf": pf[slot],
                                 "pf_rel": pf[slot] / pf.mean(), "trades": trades,
                                 "draft_pos": ",".join(P["pos"].iat[i][0] for i in rosters[slot])})
        tmp = path + ".tmp"
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        os.replace(tmp, path)                           # autosave per slot
        print(f"{lg} {y} slot {slot + 1}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    lg, y = sys.argv[1], int(sys.argv[2])
    a, b = (sys.argv[3].split("-") if len(sys.argv) > 3 else ("1", "12"))
    run(lg, y, list(range(int(a) - 1, int(b))))
