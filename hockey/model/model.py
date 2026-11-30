"""NHL fantasy projection model (v1).

Structure: per-game stat = projected ice time x regressed per-minute rate.
  - Ice time (EV, PP, SH per game) from recency-weighted past seasons,
    regressed toward the player's position average.
  - Rates per minute of the right situation:
      PP points per PP minute, non-PP points per EV+SH minute,
      shots / hits / blocks / PIM / faceoffs per minute of all situations.
  - Goals = shots x shooting %, the shooting % regressed hard (it is the
    noisiest stat); assists = points - goals.
  - Regression targets depend on role: a player's rate is pulled toward what
    players at his position with similar ice time produce, not toward the
    whole league.
  - In-season: the current season's games are added as one more (more
    heavily weighted) season.
Every weight is tuned walk-forward: a season is projected only from seasons
before it.
"""
import numpy as np
import pandas as pd

D = "/home/claude/nhl/data/"

RATE_STATS = ["sog", "hit", "blk", "pim", "fow", "fol", "pm", "gwg", "shp"]
TOI = ["ev", "pp", "sh"]


def load():
    s = pd.read_csv(D + "nhl_skaters.csv")
    s["F"] = (s.pos != "D").astype(int)
    for c in ["toi", "ev", "pp", "sh"]:
        s[c] = s[c].fillna(0) / 60.0  # minutes per game
    s["pts"] = s.g + s.a
    s["npp"] = s.pts - s.ppp  # even-strength + shorthanded points
    s["season"] = s.s // 10000  # starting year
    b = pd.read_csv(D + "nhl_birthdates.csv")
    b["by"] = pd.to_datetime(b.birth).dt.year + (pd.to_datetime(b.birth).dt.month - 1) / 12
    s = s.merge(b[["id", "by"]], on="id", how="left")
    names = pd.read_csv(D + "nhl_players.csv")
    return s, names


DEFAULT = dict(
    w=(1.0, 0.7, 0.45),     # weights for seasons T-1, T-2, T-3
    w_toi=(1.0, 0.45, 0.2),  # ice time is about role: more recency
    k_toi=12.0,              # games of position-average ice time added
    k_min=dict(sog=150, hit=250, blk=250, pim=400, fow=150, fol=150, pm=3000, gwg=4000, shp=1500,
               ppp=150, npp=500),  # minutes of role-average rate added
    k_sh=250.0,              # shots of average shooting % added
    w_cur=1.6,               # in-season: weight of a current-season game vs a last-season game
    w_cur_toi=3.0,
    age=True,
    age_b=(0.0, 0.0),        # filled by fit_age(): rate change per year (young, old)
)


def _role_curves(hist):
    """Per position group: rate per minute as a linear function of ice time per game."""
    out = {}
    h = hist[hist.gp >= 10]
    for F, g in h.groupby("F"):
        cur = {}
        x = g.toi.values
        wts = g.gp.values
        for st in RATE_STATS + ["ppp", "npp", "g"]:
            if st == "ppp":
                den = g.pp * g.gp
                ok = den > 0
                xx, yy, ww = g.pp.values[ok], (g[st] / den)[ok].values, den[ok].values
            elif st == "npp":
                den = (g.ev + g.sh) * g.gp
                xx, yy, ww = x, (g[st] / den).values, den.values
            elif st == "shp":
                den = g.sh * g.gp
                ok = den > 0
                xx, yy, ww = g.sh.values[ok], (g[st] / den)[ok].values, den[ok].values
            else:
                den = g.toi * g.gp
                xx, yy, ww = x, (g[st] / den).values, den.values
            A = np.vstack([np.ones_like(xx), xx]).T
            W = np.sqrt(ww)
            coef, *_ = np.linalg.lstsq(A * W[:, None], yy * W, rcond=None)
            cur[st] = coef
        # shooting %
        cur["shp_pct"] = g.g.sum() / max(g.sog.sum(), 1)
        cur["toi"] = {t: (g[t] * g.gp).sum() / g.gp.sum() for t in TOI}
        cur["gp_rate"] = None
        out[F] = cur
    return out


def _wsum(rows, wts, col, mult=None):
    v = 0.0
    for r, w in zip(rows, wts):
        if r is None:
            continue
        x = r[col] if mult is None else r[col] * r[mult]
        v += w * x
    return v


def project(s, target, p=DEFAULT, current=None, cur_season=None):
    """Per-game projections for season `target` (starting year) from seasons before it.

    current: optional DataFrame of this season's partial stats (same columns) to blend in.
    Returns one row per player who has history or current-season games.
    """
    hist = s[s.season < target]
    curves = _role_curves(hist[hist.season >= target - 3])
    prev = {y: hist[hist.season == y].set_index("id") for y in (target - 1, target - 2, target - 3)}
    ids = set().union(*[set(v.index) for v in prev.values()])
    cur = None
    if current is not None:
        cur = current.set_index("id")
        ids |= set(cur.index)
    pos_now = s.drop_duplicates("id", keep="last").set_index("id")
    # team plus/minus environment: team +/- per even-strength minute, last season and this season so far
    team_rate, player_team = {}, {}
    if p.get("team_pm"):
        frames = [(hist[hist.season == target - 1], 1.0)]
        if current is not None:
            frames.append((current, p.get("team_pm_cur", 1.0)))
        num, den = {}, {}
        for fr, wt in frames:
            f = fr[~fr.tm.astype(str).str.contains(r"\|")]  # traded players' rows mix teams
            for tm, g in f.groupby("tm"):
                num[tm] = num.get(tm, 0) + wt * g.pm.sum()
                den[tm] = den.get(tm, 0) + wt * (g.ev * g.gp).sum()
        team_rate = {tm: num[tm] / den[tm] for tm in num if den[tm] > 0}
        src = current if current is not None else s[s.season == target]
        if src is not None and len(src):
            player_team = src.set_index("id").tm.astype(str).str.split("|").str[-1].to_dict()
        last = hist[hist.season == target - 1].set_index("id").tm.astype(str).str.split("|").str[-1].to_dict()
        for k, v in last.items():
            player_team.setdefault(k, v)
    rows = []
    for pid in ids:
        seasons = [prev[target - 1].loc[pid] if pid in prev[target - 1].index else None,
                   prev[target - 2].loc[pid] if pid in prev[target - 2].index else None,
                   prev[target - 3].loc[pid] if pid in prev[target - 3].index else None]
        w = list(p["w"]); wt = list(p["w_toi"])
        if cur is not None and pid in cur.index:
            seasons = [cur.loc[pid]] + seasons
            w = [p["w_cur"]] + w
            wt = [p["w_cur_toi"]] + wt
        elif cur is not None:
            seasons = [None] + seasons
            w = [0] + w
            wt = [0] + wt
        any_row = next(r for r in seasons if r is not None)
        F = int(any_row["F"])
        c = curves[F]
        # --- ice time per game (minutes) ---
        gpw = _wsum(seasons, wt, "gp")
        toi = {}
        for t in TOI:
            toi[t] = (_wsum(seasons, wt, t, "gp") + p["k_toi"] * c["toi"][t]) / (gpw + p["k_toi"])
        tot = sum(toi.values())
        # --- rates per minute ---
        gpw_r = _wsum(seasons, w, "gp")
        mins_all = _wsum(seasons, w, "toi", "gp")
        mins_pp = _wsum(seasons, w, "pp", "gp")
        mins_np = _wsum(seasons, w, "ev", "gp") + _wsum(seasons, w, "sh", "gp")
        mins_sh = _wsum(seasons, w, "sh", "gp")
        out = dict(id=pid, F=F, toi=tot, ev=toi["ev"], pp=toi["pp"], sh=toi["sh"], gp_hist=gpw_r)
        for st in RATE_STATS:
            k = p["k_min"][st]
            if st == "shp":
                prior = c[st][0] + c[st][1] * toi["sh"]
                rate = (_wsum(seasons, w, st) + k * prior) / (mins_sh + k)
                out[st] = max(rate, 0) * toi["sh"]
            else:
                prior = c[st][0] + c[st][1] * tot
                if st == "pm" and team_rate:
                    tr = team_rate.get(player_team.get(pid))
                    if tr is not None:
                        prior = p.get("team_pm_mult", 1.0) * tr * toi["ev"] / max(tot, 1e-6)
                rate = (_wsum(seasons, w, st) + k * prior) / (mins_all + k)
                out[st] = (rate if st == "pm" else max(rate, 0)) * tot
        k = p["k_min"]["ppp"]
        prior = c["ppp"][0] + c["ppp"][1] * toi["pp"]
        ppp_rate = (_wsum(seasons, w, "ppp") + k * max(prior, 0)) / (mins_pp + k)
        k = p["k_min"]["npp"]
        prior = c["npp"][0] + c["npp"][1] * tot
        npp_rate = (_wsum(seasons, w, "npp") + k * max(prior, 0)) / (mins_np + k)
        out["ppp"] = ppp_rate * toi["pp"]
        out["pts"] = out["ppp"] + npp_rate * (toi["ev"] + toi["sh"])
        shots = _wsum(seasons, w, "sog")
        shpct = (_wsum(seasons, w, "g") + p["k_sh"] * c["shp_pct"]) / (shots + p["k_sh"])
        out["g"] = min(out["sog"] * shpct, out["pts"])
        out["a"] = out["pts"] - out["g"]
        # availability: share of team games played (for rest-of-season games)
        out["by"] = pos_now.loc[pid, "by"] if pid in pos_now.index else np.nan
        rows.append(out)
    df = pd.DataFrame(rows)
    df["age"] = target + 0.5 - df.by  # age at Jan 1
    if p.get("age") and any(p["age_b"]):
        young, old = p["age_b"]
        a = df.age.fillna(27)
        f = np.where(a < 26, 1 + young * (26 - a), np.where(a > 28, 1 + old * (a - 28), 1.0))
        f = np.clip(f, 0.6, 1.4)
        for st in ["pts", "ppp", "g", "a", "sog", "shp", "gwg"]:
            df[st] = df[st] * f
    return df
