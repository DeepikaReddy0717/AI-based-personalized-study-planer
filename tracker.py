"""Persistent study-session log."""
from datetime import date
import auth


def init():
    with auth._conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS sessions (uid INTEGER, day TEXT, slot TEXT, subject TEXT,
            status TEXT CHECK(status IN ('done','missed')), minutes INTEGER, difficulty INTEGER,
            PRIMARY KEY (uid, day, slot))""")


def log(uid, slot, subject, status, minutes=0, difficulty=3, day=None):
    with auth._conn() as c:
        c.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?)",
                  (uid, day or date.today().isoformat(), slot, subject, status, minutes if status == "done" else 0, difficulty))


def history(uid):
    with auth._conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM sessions WHERE uid=? ORDER BY day, slot", (uid,))]


def apply_progress(env, rows, before=None):
    """Raise estimated mastery for completed hours before `before`, so today's plan stays stable.
    Missed blocks add nothing, so those subjects keep their priority without extra daily load."""
    env = dict(env, m0=env["m0"].copy())
    before = before or date.today().isoformat()
    for r in rows:
        if r["status"] == "done" and r["day"] < before and r["subject"] in env["subjects"]:
            i = env["subjects"].index(r["subject"])
            env["m0"][i] += 0.06 * (1 - env["m0"][i]) * env["lm"][i] * min(r["minutes"] / 60, 3)
    return env
