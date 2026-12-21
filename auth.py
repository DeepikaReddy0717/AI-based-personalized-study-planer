import hashlib, hmac, json, os, re, secrets, sqlite3, time
from datetime import datetime

DB_PATH = os.path.join("data", "users.db")
ADMIN_USER = os.environ.get("PLANNER_ADMIN_USER", "admin")
ADMIN_PASS = os.environ.get("PLANNER_ADMIN_PASS")
_FAILS = {}


def _conn():
    os.makedirs("data", exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _hash(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


def init_db():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, name TEXT NOT NULL, email TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'student', salt TEXT NOT NULL, pwd_hash TEXT NOT NULL, created TEXT NOT NULL, profile TEXT NOT NULL DEFAULT '{}')""")
        adm = c.execute("SELECT * FROM users WHERE role='admin'").fetchone()
        weak = adm is not None and _hash("Admin@123", adm["salt"]) == adm["pwd_hash"]
        if adm is not None and not ADMIN_PASS and not weak:
            return
        pw = ADMIN_PASS or secrets.token_urlsafe(12)
        salt = secrets.token_hex(16)
        if adm is None:
            c.execute("INSERT INTO users (username,name,email,role,salt,pwd_hash,created) VALUES (?,?,?,?,?,?,?)",
                      (ADMIN_USER, "Administrator", "admin@localhost", "admin", salt, _hash(pw, salt), datetime.now().strftime("%Y-%m-%d %H:%M")))
        else:
            c.execute("UPDATE users SET salt=?, pwd_hash=? WHERE id=?", (salt, _hash(pw, salt), adm["id"]))
        if not ADMIN_PASS:
            print(f"Generated password for the admin account: {pw}", flush=True)


def _row(r):
    if r is None:
        return None
    return dict(id=r["id"], username=r["username"], name=r["name"], email=r["email"], role=r["role"], created=r["created"],
                profile=json.loads(r["profile"] or "{}"), sid=f"U{r['id']:04d}")


def validate(username, email, password):
    if not re.fullmatch(r"[A-Za-z0-9_.]{3,30}", username or ""):
        return "Username must be 3-30 characters (letters, digits, _ or .)."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email or ""):
        return "Enter a valid email address."
    if password is not None and len(password) < 8:
        return "Password must be at least 8 characters."
    return None


def register(username, name, email, password, profile):
    err = validate(username, email, password)
    if err:
        return False, err
    if not name.strip():
        return False, "Full name is required."
    with _conn() as c:
        if c.execute("SELECT 1 FROM users WHERE lower(username)=lower(?)", (username.strip(),)).fetchone():
            return False, "That username is already taken."
    salt = secrets.token_hex(16)
    try:
        with _conn() as c:
            c.execute("INSERT INTO users (username,name,email,role,salt,pwd_hash,created,profile) VALUES (?,?,?,?,?,?,?,?)",
                      (username.strip(), name.strip(), email.strip(), "student", salt, _hash(password, salt),
                       datetime.now().strftime("%Y-%m-%d %H:%M"), json.dumps(profile)))
    except sqlite3.IntegrityError:
        return False, "That username is already taken."
    return True, "Registration successful. You can log in now."


def login(username, password):
    key = (username or "").strip().lower()
    n, last = _FAILS.get(key, (0, 0))
    if n >= 5 and time.time() - last < 60:
        return None
    with _conn() as c:
        r = c.execute("SELECT * FROM users WHERE lower(username)=lower(?)", ((username or "").strip(),)).fetchone()
    if r is None or not hmac.compare_digest(_hash(password or "", r["salt"]), r["pwd_hash"]):
        _FAILS[key] = (n + 1, time.time())
        return None
    _FAILS.pop(key, None)
    return _row(r)


def get_user(uid):
    with _conn() as c:
        return _row(c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone())


def list_students():
    with _conn() as c:
        return [_row(r) for r in c.execute("SELECT * FROM users WHERE role='student' ORDER BY id")]


def update_profile(uid, name, email, profile):
    err = validate("valid_user", email, None)
    if err:
        return False, err
    with _conn() as c:
        c.execute("UPDATE users SET name=?, email=?, profile=? WHERE id=?", (name.strip(), email.strip(), json.dumps(profile), uid))
    return True, "Profile updated."


def set_password(uid, password):
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    salt = secrets.token_hex(16)
    with _conn() as c:
        c.execute("UPDATE users SET salt=?, pwd_hash=? WHERE id=?", (salt, _hash(password, salt), uid))
    return True, "Password changed."


def check_password(uid, password):
    with _conn() as c:
        r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    return r is not None and hmac.compare_digest(_hash(password, r["salt"]), r["pwd_hash"])


def delete_user(uid):
    with _conn() as c:
        if c.execute("DELETE FROM users WHERE id=? AND role='student'", (uid,)).rowcount and c.execute("SELECT 1 FROM sqlite_master WHERE name='sessions'").fetchone():
            c.execute("DELETE FROM sessions WHERE uid=?", (uid,))
