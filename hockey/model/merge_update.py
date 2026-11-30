import sys, json, io, pandas as pd
base, upd = sys.argv[1], sys.argv[2]
t = open(upd, encoding="utf-8").read()
parts = {}
for chunk in t.split("##")[1:]:
    k, body = chunk.split("\n", 1)
    parts[k.strip()] = body
cur = 20262027
def rd(s): return pd.read_csv(io.StringIO(s))
sk = pd.read_csv(base + "nhl_skaters.csv"); sk = pd.concat([sk[sk.s != cur], rd(parts["SK"])]); sk.to_csv("data/nhl_skaters.csv", index=False)
g = pd.read_csv(base + "nhl_goalies.csv"); g = pd.concat([g[g.s != cur], rd(parts["G"])]); g.to_csv("data/nhl_goalies.csv", index=False)
n = pd.concat([pd.read_csv(base + "nhl_players.csv"), rd(parts["N"])]).drop_duplicates("id", keep="last"); n.to_csv("data/nhl_players.csv", index=False)
b = pd.concat([pd.read_csv(base + "nhl_birthdates.csv"), rd(parts["B"])]).drop_duplicates("id", keep="last"); b.to_csv("data/nhl_birthdates.csv", index=False)
open("data/nhl_schedule.csv", "w").write(parts["SCHED"])
if "GL" in parts:  # goalie game logs, last season + this season (for start shares)
    open("data/goalie_gamelogs.csv", "w").write(parts["GL"])
y = json.loads(parts["YAHOO"].strip())
open("data/yahoo_rosters.tsv", "w", encoding="utf-8").write(y["ros"] + "\n")
open("data/yahoo_injuries.tsv", "w", encoding="utf-8").write(y["inj"] + "\n")
open("data/yahoo_fa_positions.tsv", "w", encoding="utf-8").write(y["fa"] + "\n")
json.dump(y["st"], open("data/yahoo_standings.json", "w", encoding="utf-8"), ensure_ascii=False)
print(sk.s.value_counts().sort_index().to_dict(), g.s.value_counts().sort_index().to_dict(), len(n), len(b))
sc = pd.read_csv("data/nhl_schedule.csv"); print(sc.state.value_counts().to_dict(), sc.date.max())
