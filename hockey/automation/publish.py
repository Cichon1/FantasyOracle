"""Copy a checked hockey model run into the hockey page (docs/hockey/data) and remember it as the last good run.

Only called by hockey/automation/update.sh after every check in hockey/model/validate.py passed.
  python hockey/automation/publish.py <model out dir> <bundle.txt>
"""
import json
import os
import shutil
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SITE = os.path.join(REPO, "docs", "hockey", "data")
GOOD = os.path.join(REPO, "hockey", "state", "last_good")
FILES = {"projections": "projections_dash.csv", "team_strength": "team_strength.csv", "build_info": "build_info.csv",
         "schedule": "schedule.csv", "team_positions": "team_positions.csv"}

out, bundle = sys.argv[1], sys.argv[2]
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
cat_p = os.path.join(SITE, "datasets.json")
cat = json.load(open(cat_p, encoding="utf-8"))
for ds, f in FILES.items():
    shutil.copyfile(os.path.join(out, f), os.path.join(SITE, f))
    cat["datasets"][ds]["updated"] = now
cat["updated"] = now
try:  # "Updated ... · Week N projections" in the page header, like football's
    import csv
    cat["note"] = "Week %s projections" % next(csv.DictReader(open(os.path.join(out, "build_info.csv"))))["week"]
except Exception:
    cat["note"] = ""
json.dump(cat, open(cat_p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
os.makedirs(GOOD, exist_ok=True)
shutil.copyfile(bundle, os.path.join(GOOD, "bundle.txt"))
shutil.copyfile(os.path.join(out, "projections_dash.csv"), os.path.join(GOOD, "projections_dash.csv"))
print("published", now)
