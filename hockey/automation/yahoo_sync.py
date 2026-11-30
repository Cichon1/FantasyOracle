"""Boat Crew 2 (Yahoo league 114445) -> the ##YAHOO section of a bundle, through Yahoo's official Fantasy Sports API.

Writes the same JSON the in-browser pull wrote: {ros, inj, fa, st}
  ros  team, slot, name, nhl_tm, ypos, status       every rostered player (incl. IR)
  inj  name, nhl_tm, status, injury                 every player with an injury status (rostered or not)
  fa   name, nhl_tm, ypos                           top 200 free-agent skaters + top 50 goalies by Yahoo's actual rank
  st   "rank team W-L-T .pct points_for"            standings lines

Sign-in: FantasyOracle's own Yahoo connection (the YAHOO_CLIENT_ID / YAHOO_CLIENT_SECRET secrets and the encrypted
token in automation/state/yahoo_token.enc), the same way automation/yahoo_sync.py (football) uses it. This script has
no connect step, so it can never replace that sign-in. It runs in the same "update" queue as football, so the two
never refresh the token at the same moment; if Yahoo hands back a new refresh token it is saved exactly as football's
script does.

  python hockey/automation/yahoo_sync.py pull OUT.json    # every update; exits 1 if it can't read the league
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
TOKEN = os.path.join(REPO, "automation", "state", "yahoo_token.enc")  # football's sign-in, shared
API = "https://fantasysports.yahooapis.com/fantasy/v2"
REDIRECT = os.environ.get("YAHOO_REDIRECT", "https://cichon1.github.io/FantasyOracle/yahoo.html")
LEAGUE = "114445"
UA = {"User-Agent": "Mozilla/5.0 (FantasyOracle hockey; +https://github.com/Cichon1/FantasyOracle)"}
POS = ["C", "LW", "RW", "D", "G"]


def _fernet():
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(os.environ["YAHOO_CLIENT_SECRET"].encode()).digest()))


def _token_call(data):
    auth = base64.b64encode(f"{os.environ['YAHOO_CLIENT_ID']}:{os.environ['YAHOO_CLIENT_SECRET']}".encode()).decode()
    req = urllib.request.Request("https://api.login.yahoo.com/oauth2/get_token", data=urllib.parse.urlencode(data).encode(),
                                 headers={"Authorization": "Basic " + auth, "Content-Type": "application/x-www-form-urlencoded", **UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"token request: HTTP {e.code} {e.read()[:300]!r}") from None


def save_refresh(tok):
    os.makedirs(os.path.dirname(TOKEN), exist_ok=True)
    open(TOKEN, "wb").write(_fernet().encrypt(tok.encode()))


def access_token():
    refresh = _fernet().decrypt(open(TOKEN, "rb").read()).decode()
    j = _token_call({"grant_type": "refresh_token", "refresh_token": refresh, "redirect_uri": REDIRECT})
    if j.get("refresh_token") and j["refresh_token"] != refresh:
        save_refresh(j["refresh_token"])
    return j["access_token"]


def get(tok, path):
    err = None
    for i in range(4):
        req = urllib.request.Request(f"{API}/{path}", headers={"Authorization": "Bearer " + tok, **UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                e = ET.fromstring(r.read())
            for x in e.iter():
                if "}" in x.tag:
                    x.tag = x.tag.split("}", 1)[1]
            return e
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code} {e.read()[:300]!r}"
            if e.code in (400, 401, 403, 404):
                break
        except Exception as e:
            err = str(e)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"GET {path}: {err}")


def t(e, path, default=""):
    x = e.find(path)
    return x.text.strip() if x is not None and x.text else default


def player_row(p):
    name = t(p, "name/full")
    tm = t(p, "editorial_team_abbr").upper()
    elig = [x.text for x in p.findall("eligible_positions/position") if x.text in POS]
    ypos = ",".join(elig) or t(p, "display_position")
    status = t(p, "status")
    injury = t(p, "injury_note")
    return name, tm, ypos, status, injury


def pull(out):
    tok = access_token()
    game_key = t(get(tok, "game/nhl"), ".//game_key")
    lk = f"{game_key}.l.{LEAGUE}"
    ros, injured = ["team\tslot\tname\tnhl_tm\typos\tstatus"], {}
    r = get(tok, f"league/{lk}/teams/roster")
    for tm in r.findall(".//teams/team"):
        tid = t(tm, "team_id")
        n = 0
        for p in tm.findall(".//roster/players/player"):
            name, nt, ypos, status, injury = player_row(p)
            slot = t(p, "selected_position/position")
            slot = "IR" if slot in ("IR+", "IL", "IL+", "IR") else slot
            ros.append("\t".join([tid, slot, name, nt, ypos, status]))
            if status:
                injured[name] = (nt, status, injury)
            n += 1
        print(f"team {tid}: {n}", flush=True)
    fa = ["name\tnhl_tm\typos"]
    for pos, mx in (("P", 175), ("G", 25)):
        for start in range(0, mx + 1, 25):
            x = get(tok, f"league/{lk}/players;status=A;position={pos};sort=AR;start={start};count=25")
            for p in x.findall(".//players/player"):
                name, nt, ypos, status, injury = player_row(p)
                fa.append("\t".join([name, nt, ypos]))
    # every available player with an injury status (the web injury page covered these): page through all of them
    start = 0
    while start < 2000:
        x = get(tok, f"league/{lk}/players;status=A;start={start};count=25")
        ps = x.findall(".//players/player")
        for p in ps:
            name, nt, ypos, status, injury = player_row(p)
            if status:
                injured.setdefault(name, (nt, status, injury))
        if len(ps) < 25:
            break
        start += 25
    inj = ["name\tnhl_tm\tstatus\tinjury"] + ["\t".join([k, v[0], v[1], v[2]]) for k, v in injured.items()]
    st = []
    s = get(tok, f"league/{lk}/standings")
    for tm in s.findall(".//teams/team"):
        ts = tm.find("team_standings")
        ot = ts.find("outcome_totals")
        rec = f"{t(ot, 'wins', '0')}-{t(ot, 'losses', '0')}-{t(ot, 'ties', '0')}"
        pct = float(t(ot, "percentage", "0") or 0)
        st.append(f"{t(ts, 'rank')} {t(tm, 'name')} {rec} {('%.3f' % pct).lstrip('0') if pct < 1 else '1.000'} {float(t(ts, 'points_for', '0') or 0):.2f}")
    st.sort(key=lambda x: int(x.split(" ", 1)[0] or 99))
    json.dump({"ros": "\n".join(ros), "inj": "\n".join(inj), "fa": "\n".join(fa), "st": st}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({"ros": len(ros) - 1, "inj": len(inj) - 1, "fa": len(fa) - 1, "st": len(st)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pull"])
    ap.add_argument("out")
    a = ap.parse_args()
    if not (os.path.exists(TOKEN) and os.environ.get("YAHOO_CLIENT_SECRET")):
        print("FantasyOracle's Yahoo sign-in isn't available (automation/state/yahoo_token.enc + secrets)")
        sys.exit(1)
    pull(a.out)


if __name__ == "__main__":
    main()
