"""Model vs Vegas: every saved player-prop yardage line next to the model's projection and the actual result.

Reads automation/history/props_*.csv (each pull of The Odds API) and docs/data/projections_v5.csv, keeps the
last line pulled before each game, and writes docs/data/props_model_v5.csv for the Research › Charts page.
Run by pipeline.py after the projections are copied; safe to run by hand:  python automation/props_vs_model.py
"""
from pathlib import Path
import csv, glob, re

ROOT = Path(__file__).resolve().parent.parent
MARKET = {"pass_yds": ("pass_yds", "act_pass_yds"), "rush_yds": ("rush_yds", "act_rush_yds"), "rec_yds": ("rec_yds", "act_rec_yds")}


def norm(n):
    n = re.sub(r"[.'’]", "", n.lower())
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n)
    return re.sub(r"\s+", " ", n).strip()


def main():
    proj = {}
    with open(ROOT / "docs/data/projections_v5.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            g = (r.get("game_id") or "").split("_")
            if len(g) != 4:
                continue
            proj[(norm(r["player"]), g[2] + "@" + g[3])] = r
    lines = {}
    files = sorted(glob.glob(str(ROOT / "automation/history/props_*.csv")))
    cur = ROOT / "docs/data/props.csv"
    if cur.exists():
        files.append(str(cur))
    for fn in files:
        with open(fn, encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r.get("market") not in MARKET or not r.get("line"):
                    continue
                if r.get("pulled_at") and r.get("kickoff") and r["pulled_at"] > r["kickoff"]:
                    continue
                lines[(norm(r["player"]), r["game"], r["market"])] = r   # later pulls replace earlier ones
    out = []
    for (pn, game, mk), r in lines.items():
        p = proj.get((pn, game))
        if not p:
            continue
        pc, ac = MARKET[mk]
        try:
            model = float(p[pc]) if p.get(pc) else None
        except ValueError:
            model = None
        if model is None:
            continue
        act = p.get(ac) or ""
        out.append({"week": p["week"], "key": p["key"], "player": p["player"], "pos": p["pos"], "team": p["team"], "game": game,
                    "market": mk, "line": r["line"], "p_over": r.get("p_over", ""), "books": r.get("books", ""),
                    "model": round(model, 1), "actual": act, "kickoff": r.get("kickoff", "")})
    out.sort(key=lambda x: (int(x["week"]), x["market"], x["player"]))
    dst = ROOT / "docs/data/props_model_v5.csv"
    with open(dst, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()) if out else ["week"])
        w.writeheader(); w.writerows(out)
    print(f"props_vs_model: {len(out)} lines matched from {len(files)} pulls -> {dst.name}")


if __name__ == "__main__":
    main()
