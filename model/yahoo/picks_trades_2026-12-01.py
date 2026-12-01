import pandas as pd
from datetime import datetime, timezone
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
P = "docs/data/league_picks_v5.csv"
old = pd.read_csv(P, dtype=str)
ro = pd.read_csv("docs/data/league_rosters_v5.csv", dtype=str)
# (round, original team, new owner), read off Yahoo's traded-picks pages on Dec 1, 2026
TRADES = {
 "200436": dict(rounds=16, keeper=True, t=[
   (3, "Just Another Team", "Golftimus Prime- 2027 #1 pick"), (3, "Givin’ it to you Mike’s Way", "Golftimus Prime- 2027 #1 pick"),
   (5, "Henry Given Sunday", "Golftimus Prime- 2027 #1 pick"), (5, "skabob", "Golftimus Prime- 2027 #1 pick"),
   (10, "Meatball MayecCarthy", "Henry Given Sunday"), (12, "Golftimus Prime- 2027 #1 pick", "Meatball MayecCarthy"),
   (14, "Golftimus Prime- 2027 #1 pick", "Just Another Team"), (15, "Golftimus Prime- 2027 #1 pick", "Givin’ it to you Mike’s Way"),
   (16, "Golftimus Prime- 2027 #1 pick", "skabob")]),
 "126912": dict(rounds=15, keeper=False, t=[
   (2, "WaxOnWaxOff", "Führer Jackson"), (4, "Hit Me With Your Prescott", "Führer Jackson"), (4, "WaxOnWaxOff", "Führer Jackson"),
   (5, "The PRICE Is Right", "Führer Jackson"), (7, "Finding Deebo", "WaxOnWaxOff"), (8, "I’m a coke head", "Führer Jackson"),
   (9, "Führer Jackson", "The PRICE Is Right"), (12, "Führer Jackson", "Hit Me With Your Prescott"),
   (13, "Führer Jackson", "I’m a coke head"), (14, "Führer Jackson", "Finding Deebo"), (15, "Führer Jackson", "WaxOnWaxOff")]),
}
norm = lambda s: s.replace("’", "'").strip().lower()
new = [old[~old.league_id.isin(TRADES)]]
for lid, cfg in TRADES.items():
    tm = ro[ro.league_id == lid][["team_id", "team"]].drop_duplicates()
    ids = {norm(n): i for i, n in zip(tm.team_id, tm.team)}
    print(lid, "roster team names:", sorted(tm.team))
    own = {(r, t): t for r in range(1, cfg["rounds"] + 1) for t in tm.team_id}
    for r, orig, owner in cfg["t"]:
        own[(r, ids[norm(orig)])] = ids[norm(owner)]
    df = pd.DataFrame([dict(league_id=lid, season="2027", round=str(r), owner_team_id=o, orig_team_id=t,
                            key=f"{lid}|2027|{r}|{t}", keeper_round=str(int(cfg["keeper"] and r == cfg["rounds"])),
                            pulled_at=now) for (r, t), o in sorted(own.items(), key=lambda x: (x[0][0], int(x[0][1])))])
    assert len(df) == cfg["rounds"] * 12
    cnt = df.groupby("owner_team_id").size()
    print(lid, len(df), "picks,", (df.owner_team_id != df.orig_team_id).sum(), "traded; picks per team:",
          {tm.set_index("team_id").team[k]: int(v) for k, v in cnt.items() if v != cfg["rounds"]})
    new.append(df)
out = pd.concat(new, ignore_index=True)[old.columns]
out.to_csv(P, index=False)
print(out.league_id.value_counts().to_dict())
