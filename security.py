"""
security.py — Enterprise security core for SOC Anomaly Guard
============================================================
Zero external dependencies (Python stdlib + Flask only).

Provides:
  * SQLite identity store (users, sessions, audit_log, api_keys, login_attempts)
  * scrypt password hashing + strong password policy + password history
  * TOTP (RFC 6238) multi-factor auth + hashed recovery codes
  * Server-side session registry (revocable), idle + absolute timeouts
  * Role based access control (admin / analyst / auditor / viewer)
  * CSRF protection (double-submit, session bound)
  * Brute-force lockout + per-IP sliding-window rate limiting
  * API keys for machine-to-machine SOC integrations
  * Security response headers (CSP w/ nonce, HSTS, frame-deny, ...)
  * Tamper-evident audit log (hash chain)
"""
from __future__ import annotations

import base64
import functools
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import struct
import threading
import time
from datetime import datetime, timezone

from flask import g, jsonify, redirect, request, session, url_for

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'soc_platform.db')
SECRET_KEY_FILE = os.path.join(BASE_DIR, '.flask_secret_key')

# ── Policy knobs ───────────────────────────────────────────────
PASSWORD_MIN_LEN = 12
PASSWORD_MAX_LEN = 128
PASSWORD_HISTORY = 5
PASSWORD_MAX_AGE_DAYS = 90
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 15 * 60
IDLE_TIMEOUT_SECONDS = 30 * 60
ABSOLUTE_SESSION_SECONDS = 12 * 60 * 60
LOGIN_RATE_LIMIT = (10, 300)      # 10 attempts / 5 min / IP
API_RATE_LIMIT = (600, 60)        # 600 requests / min / identity
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 15, 8, 1
RECOVERY_CODE_COUNT = 8

WEAK_PASSWORDS = {
    'password', 'passw0rd', 'password123', 'administrator', 'admin1234',
    'qwerty123456', 'welcome1234', 'letmein12345', 'changeme123',
    'soc123456789', '123456789012', 'iloveyou1234',
}

# ── RBAC matrix ────────────────────────────────────────────────
PERMISSIONS = [
    'dashboard.view', 'incidents.view', 'incidents.manage', 'hunting.run',
    'analytics.view', 'live.view', 'live.control', 'integrations.view',
    'integrations.use', 'model.train', 'reports.view', 'reports.generate',
    'users.manage', 'audit.view', 'settings.manage', 'apikeys.manage',
]

ROLES = {
    'admin': {
        'label_en': 'Administrator', 'label_ar': 'مدير النظام',
        'permissions': set(PERMISSIONS),
        'mfa_required': True,
    },
    'analyst': {
        'label_en': 'SOC Analyst', 'label_ar': 'محلل أمني',
        'permissions': {
            'dashboard.view', 'incidents.view', 'incidents.manage',
            'hunting.run', 'analytics.view', 'live.view', 'live.control',
            'integrations.view', 'integrations.use', 'reports.view',
            'reports.generate',
        },
        'mfa_required': False,
    },
    'auditor': {
        'label_en': 'Compliance Auditor', 'label_ar': 'مدقق امتثال',
        'permissions': {
            'dashboard.view', 'incidents.view', 'analytics.view',
            'reports.view', 'reports.generate', 'audit.view',
            'integrations.view', 'live.view',
        },
        'mfa_required': True,
    },
    'viewer': {
        'label_en': 'Read-only Viewer', 'label_ar': 'مشاهد',
        'permissions': {
            'dashboard.view', 'incidents.view', 'analytics.view',
            'reports.view', 'live.view',
        },
        'mfa_required': False,
    },
}


def role_permissions(role: str) -> set:
    return set(ROLES.get(role, {}).get('permissions', set()))


# ── Time helpers ───────────────────────────────────────────────
def now_ts() -> int:
    return int(time.time())


def iso(ts: int | float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts else time.time(),
                                  tz=timezone.utc).isoformat(timespec='seconds')


# ═══════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════
_db_lock = threading.Lock()
_local = threading.local()


def db() -> sqlite3.Connection:
    conn = getattr(_local, 'conn', None)
    if conn is None:
        conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA foreign_keys=ON')
        _local.conn = conn
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT UNIQUE NOT NULL,
    email           TEXT,
    full_name       TEXT,
    password_hash   TEXT NOT NULL,
    role            TEXT NOT NULL DEFAULT 'viewer',
    is_active       INTEGER NOT NULL DEFAULT 1,
    must_change_pw  INTEGER NOT NULL DEFAULT 0,
    mfa_secret      TEXT,
    mfa_enabled     INTEGER NOT NULL DEFAULT 0,
    recovery_codes  TEXT,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until    INTEGER NOT NULL DEFAULT 0,
    pw_changed_at   INTEGER NOT NULL DEFAULT 0,
    pw_history      TEXT NOT NULL DEFAULT '[]',
    created_at      INTEGER NOT NULL,
    created_by      TEXT,
    last_login      INTEGER,
    last_login_ip   TEXT,
    lang            TEXT NOT NULL DEFAULT 'ar'
);
CREATE TABLE IF NOT EXISTS user_sessions (
    sid         TEXT PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  INTEGER NOT NULL,
    last_seen   INTEGER NOT NULL,
    ip          TEXT,
    user_agent  TEXT,
    revoked     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS audit_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        INTEGER NOT NULL,
    actor     TEXT,
    actor_id  INTEGER,
    action    TEXT NOT NULL,
    target    TEXT,
    result    TEXT NOT NULL DEFAULT 'success',
    severity  TEXT NOT NULL DEFAULT 'info',
    ip        TEXT,
    user_agent TEXT,
    detail    TEXT,
    prev_hash TEXT,
    entry_hash TEXT
);
CREATE TABLE IF NOT EXISTS login_attempts (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       INTEGER NOT NULL,
    username TEXT,
    ip       TEXT,
    success  INTEGER NOT NULL,
    reason   TEXT
);
CREATE TABLE IF NOT EXISTS api_keys (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    prefix      TEXT NOT NULL,
    key_hash    TEXT NOT NULL,
    role        TEXT NOT NULL DEFAULT 'analyst',
    created_at  INTEGER NOT NULL,
    created_by  TEXT,
    last_used   INTEGER,
    revoked     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS incidents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ref         TEXT UNIQUE NOT NULL,
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL,
    title       TEXT NOT NULL,
    severity    TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'new',
    score       REAL,
    source      TEXT,
    src_ip      TEXT,
    dst_ip      TEXT,
    assignee    TEXT,
    verdict     TEXT,
    notes       TEXT,
    raw         TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts DESC);
CREATE INDEX IF NOT EXISTS idx_attempts_ip ON login_attempts(ip, ts DESC);
CREATE INDEX IF NOT EXISTS idx_inc_status ON incidents(status, severity);
"""


def init_db() -> dict:
    """Create schema and bootstrap the first administrator."""
    with _db_lock:
        conn = db()
        conn.executescript(SCHEMA)
        conn.commit()
        row = conn.execute('SELECT COUNT(*) c FROM users').fetchone()
        bootstrap = None
        if row['c'] == 0:
            temp_pw = _generate_bootstrap_password()
            create_user('admin', temp_pw, 'admin', email='admin@localhost',
                        full_name='Bootstrap Administrator',
                        must_change_pw=True, created_by='system', _skip_policy=True)
            bootstrap = {'username': 'admin', 'password': temp_pw}
            write_audit('system', None, 'bootstrap.admin_created', 'admin',
                        severity='warning', detail='initial administrator created')
    return {'bootstrap': bootstrap}


def _generate_bootstrap_password() -> str:
    alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
    lower = 'abcdefghijkmnopqrstuvwxyz'
    digits = '23456789'
    symbols = '!@#$%^&*?'
    pool = alphabet + lower + digits + symbols
    while True:
        pw = (secrets.choice(alphabet) + secrets.choice(lower) +
              secrets.choice(digits) + secrets.choice(symbols) +
              ''.join(secrets.choice(pool) for _ in range(12)))
        pw = ''.join(secrets.SystemRandom().sample(pw, len(pw)))
        if validate_password(pw, 'admin')[0]:
            return pw


# ═══════════════════════════════════════════════════════════════
# PASSWORDS
# ═══════════════════════════════════════════════════════════════
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode('utf-8'), salt=salt,
                        n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=64,
                        maxmem=64 * 1024 * 1024)
    return 'scrypt${}${}${}${}${}'.format(
        SCRYPT_N, SCRYPT_R, SCRYPT_P, salt.hex(), dk.hex())


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_hex, hash_hex = stored.split('$')
        if algo != 'scrypt':
            return False
        dk = hashlib.scrypt(password.encode('utf-8'), salt=bytes.fromhex(salt_hex),
                            n=int(n), r=int(r), p=int(p), dklen=len(hash_hex) // 2,
                            maxmem=64 * 1024 * 1024)
        return hmac.compare_digest(dk.hex(), hash_hex)
    except Exception:
        return False


def validate_password(password: str, username: str = '', history: list | None = None):
    """Return (ok, [error_codes]). Codes are translated in the UI."""
    errs = []
    pw = password or ''
    if len(pw) < PASSWORD_MIN_LEN:
        errs.append('pw_too_short')
    if len(pw) > PASSWORD_MAX_LEN:
        errs.append('pw_too_long')
    if not re.search(r'[A-Z]', pw):
        errs.append('pw_no_upper')
    if not re.search(r'[a-z]', pw):
        errs.append('pw_no_lower')
    if not re.search(r'\d', pw):
        errs.append('pw_no_digit')
    if not re.search(r'[^A-Za-z0-9]', pw):
        errs.append('pw_no_symbol')
    if re.search(r'(.)\1{2,}', pw):
        errs.append('pw_repeat')
    if pw.lower() in WEAK_PASSWORDS:
        errs.append('pw_weak')
    if username and username.lower() in pw.lower():
        errs.append('pw_contains_username')
    if re.search(r'(?:0123|1234|2345|3456|4567|5678|6789|abcd|qwer)', pw.lower()):
        errs.append('pw_sequence')
    for old in (history or []):
        if verify_password(pw, old):
            errs.append('pw_reused')
            break
    return (len(errs) == 0, errs)


def password_strength(pw: str) -> int:
    """Rough 0-100 score used by the UI meter."""
    if not pw:
        return 0
    score = min(40, len(pw) * 3)
    classes = sum(bool(re.search(p, pw)) for p in
                  (r'[a-z]', r'[A-Z]', r'\d', r'[^A-Za-z0-9]'))
    score += classes * 12
    score += min(12, len(set(pw)) // 2)
    if pw.lower() in WEAK_PASSWORDS or re.search(r'(.)\1{2,}', pw):
        score -= 30
    return max(0, min(100, score))


# ═══════════════════════════════════════════════════════════════
# TOTP (RFC 6238) + recovery codes
# ═══════════════════════════════════════════════════════════════
TOTP_STEP = 30
TOTP_DIGITS = 6
TOTP_WINDOW = 1  # accept ±1 step for clock drift


def generate_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode('ascii').rstrip('=')


def totp_at(secret: str, counter: int) -> str:
    padded = secret + '=' * ((8 - len(secret) % 8) % 8)
    key = base64.b32decode(padded.upper())
    digest = hmac.new(key, struct.pack('>Q', counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = struct.unpack('>I', digest[offset:offset + 4])[0] & 0x7FFFFFFF
    return str(code % (10 ** TOTP_DIGITS)).zfill(TOTP_DIGITS)


def verify_totp(secret: str, code: str) -> bool:
    if not secret or not code:
        return False
    code = re.sub(r'\D', '', code)
    if len(code) != TOTP_DIGITS:
        return False
    counter = int(time.time()) // TOTP_STEP
    for drift in range(-TOTP_WINDOW, TOTP_WINDOW + 1):
        if hmac.compare_digest(totp_at(secret, counter + drift), code):
            return True
    return False


def totp_uri(secret: str, username: str, issuer: str = 'SOC Anomaly Guard') -> str:
    from urllib.parse import quote
    return (f'otpauth://totp/{quote(issuer)}:{quote(username)}?secret={secret}'
            f'&issuer={quote(issuer)}&algorithm=SHA1&digits={TOTP_DIGITS}&period={TOTP_STEP}')


def generate_recovery_codes(count: int = RECOVERY_CODE_COUNT):
    """Return (plain_codes, hashed_json) — plain codes are shown once only."""
    codes = ['-'.join(secrets.token_hex(2) for _ in range(3)) for _ in range(count)]
    hashed = [hashlib.sha256(c.encode()).hexdigest() for c in codes]
    return codes, json.dumps(hashed)


def consume_recovery_code(user_id: int, code: str) -> bool:
    row = db().execute('SELECT recovery_codes FROM users WHERE id=?', (user_id,)).fetchone()
    if not row or not row['recovery_codes']:
        return False
    try:
        hashed = json.loads(row['recovery_codes'])
    except Exception:
        return False
    digest = hashlib.sha256(code.strip().encode()).hexdigest()
    for i, h in enumerate(hashed):
        if hmac.compare_digest(h, digest):
            hashed.pop(i)
            db().execute('UPDATE users SET recovery_codes=? WHERE id=?',
                         (json.dumps(hashed), user_id))
            db().commit()
            return True
    return False


# ═══════════════════════════════════════════════════════════════
# AUDIT LOG (tamper-evident hash chain)
# ═══════════════════════════════════════════════════════════════
_audit_lock = threading.Lock()


def write_audit(actor, actor_id, action, target=None, result='success',
                severity='info', detail=None, ip=None, user_agent=None) -> None:
    with _audit_lock:
        conn = db()
        last = conn.execute(
            'SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1').fetchone()
        prev = last['entry_hash'] if last and last['entry_hash'] else 'GENESIS'
        ts = now_ts()
        payload = '|'.join(str(x) for x in
                           (prev, ts, actor, actor_id, action, target,
                            result, severity, ip, detail))
        entry = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        conn.execute(
            'INSERT INTO audit_log (ts,actor,actor_id,action,target,result,'
            'severity,ip,user_agent,detail,prev_hash,entry_hash) '
            'VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
            (ts, actor, actor_id, action, target, result, severity, ip,
             user_agent, detail, prev, entry))
        conn.commit()


def audit(action, target=None, result='success', severity='info', detail=None):
    """Request-aware audit helper — pulls actor/IP from the Flask context."""
    user = getattr(g, 'user', None)
    try:
        ip, ua = client_ip(), (request.headers.get('User-Agent') or '')[:250]
    except Exception:
        ip, ua = None, None
    write_audit(user['username'] if user else 'anonymous',
                user['id'] if user else None,
                action, target, result, severity, detail, ip, ua)


def list_audit(limit=200, offset=0, action=None, actor=None, severity=None):
    sql = 'SELECT * FROM audit_log WHERE 1=1'
    params = []
    if action:
        sql += ' AND action LIKE ?'; params.append(f'%{action}%')
    if actor:
        sql += ' AND actor LIKE ?'; params.append(f'%{actor}%')
    if severity:
        sql += ' AND severity=?'; params.append(severity)
    sql += ' ORDER BY id DESC LIMIT ? OFFSET ?'
    params += [int(limit), int(offset)]
    return [dict(r) for r in db().execute(sql, params).fetchall()]


def verify_audit_chain() -> dict:
    """Recompute the hash chain to detect tampering."""
    rows = db().execute('SELECT * FROM audit_log ORDER BY id ASC').fetchall()
    prev = 'GENESIS'
    for r in rows:
        payload = '|'.join(str(x) for x in
                           (prev, r['ts'], r['actor'], r['actor_id'], r['action'],
                            r['target'], r['result'], r['severity'], r['ip'],
                            r['detail']))
        expect = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        if expect != r['entry_hash'] or r['prev_hash'] != prev:
            return {'valid': False, 'broken_at': r['id'], 'total': len(rows)}
        prev = r['entry_hash']
    return {'valid': True, 'broken_at': None, 'total': len(rows)}


# ═══════════════════════════════════════════════════════════════
# USERS
# ═══════════════════════════════════════════════════════════════
USERNAME_RE = re.compile(r'^[A-Za-z0-9._-]{3,32}$')
PUBLIC_USER_COLS = (
    'id,username,email,full_name,role,is_active,must_change_pw,mfa_enabled,'
    'failed_attempts,locked_until,pw_changed_at,created_at,created_by,'
    'last_login,last_login_ip,lang')


def get_user(user_id=None, username=None):
    if user_id is not None:
        row = db().execute('SELECT * FROM users WHERE id=?', (user_id,)).fetchone()
    elif username:
        row = db().execute('SELECT * FROM users WHERE username=? COLLATE NOCASE',
                           (username.strip(),)).fetchone()
    else:
        return None
    return dict(row) if row else None


def list_users():
    rows = db().execute(
        f'SELECT {PUBLIC_USER_COLS} FROM users ORDER BY id ASC').fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d['role_label_en'] = ROLES.get(d['role'], {}).get('label_en', d['role'])
        d['role_label_ar'] = ROLES.get(d['role'], {}).get('label_ar', d['role'])
        d['locked'] = d['locked_until'] > now_ts()
        out.append(d)
    return out


def create_user(username, password, role='viewer', email=None, full_name=None,
                must_change_pw=False, created_by=None, lang='ar',
                _skip_policy=False):
    username = (username or '').strip()
    if not USERNAME_RE.match(username):
        raise ValueError('invalid_username')
    if role not in ROLES:
        raise ValueError('invalid_role')
    if get_user(username=username):
        raise ValueError('username_taken')
    if not _skip_policy:
        ok, errs = validate_password(password, username)
        if not ok:
            raise ValueError('|'.join(errs))
    ts = now_ts()
    conn = db()
    cur = conn.execute(
        'INSERT INTO users (username,email,full_name,password_hash,role,'
        'must_change_pw,pw_changed_at,pw_history,created_at,created_by,lang) '
        'VALUES (?,?,?,?,?,?,?,?,?,?,?)',
        (username, email, full_name, hash_password(password), role,
         1 if must_change_pw else 0, ts, '[]', ts, created_by, lang))
    conn.commit()
    return cur.lastrowid


def update_user(user_id, **fields):
    allowed = {'email', 'full_name', 'role', 'is_active', 'lang',
               'mfa_enabled', 'mfa_secret', 'recovery_codes', 'must_change_pw'}
    sets, params = [], []
    for k, v in fields.items():
        if k in allowed:
            if k == 'role' and v not in ROLES:
                raise ValueError('invalid_role')
            sets.append(f'{k}=?')
            params.append(v)
    if not sets:
        return False
    params.append(user_id)
    conn = db()
    conn.execute(f'UPDATE users SET {",".join(sets)} WHERE id=?', params)
    conn.commit()
    return True


def set_password(user_id, new_password, enforce_policy=True,
                 must_change=False) -> tuple:
    u = get_user(user_id=user_id)
    if not u:
        return False, ['user_not_found']
    try:
        history = json.loads(u['pw_history'] or '[]')
    except Exception:
        history = []
    if enforce_policy:
        ok, errs = validate_password(new_password, u['username'],
                                     history + [u['password_hash']])
        if not ok:
            return False, errs
    new_hash = hash_password(new_password)
    history = ([u['password_hash']] + history)[:PASSWORD_HISTORY]
    conn = db()
    conn.execute('UPDATE users SET password_hash=?, pw_history=?, '
                 'pw_changed_at=?, must_change_pw=? WHERE id=?',
                 (new_hash, json.dumps(history), now_ts(),
                  1 if must_change else 0, user_id))
    conn.commit()
    return True, []


def password_expired(user: dict) -> bool:
    if not PASSWORD_MAX_AGE_DAYS:
        return False
    return now_ts() - (user.get('pw_changed_at') or 0) > PASSWORD_MAX_AGE_DAYS * 86400


def delete_user(user_id) -> bool:
    conn = db()
    conn.execute('DELETE FROM user_sessions WHERE user_id=?', (user_id,))
    conn.execute('DELETE FROM users WHERE id=?', (user_id,))
    conn.commit()
    return True


# ═══════════════════════════════════════════════════════════════
# RATE LIMITING (in-memory sliding window)
# ═══════════════════════════════════════════════════════════════
_rl_lock = threading.Lock()
_rl_buckets: dict = {}


def rate_limit(key: str, limit: int, window: int) -> tuple:
    """Return (allowed, retry_after_seconds)."""
    now = time.time()
    with _rl_lock:
        hits = [t for t in _rl_buckets.get(key, []) if now - t < window]
        if len(hits) >= limit:
            _rl_buckets[key] = hits
            return False, int(window - (now - hits[0])) + 1
        hits.append(now)
        _rl_buckets[key] = hits
        if len(_rl_buckets) > 5000:            # crude GC
            for k in [k for k, v in _rl_buckets.items()
                      if not v or now - v[-1] > 3600]:
                _rl_buckets.pop(k, None)
    return True, 0


def client_ip() -> str:
    fwd = request.headers.get('X-Forwarded-For', '')
    if fwd:
        return fwd.split(',')[0].strip()[:45]
    return (request.remote_addr or 'unknown')[:45]


# ═══════════════════════════════════════════════════════════════
# LOGIN / LOCKOUT
# ═══════════════════════════════════════════════════════════════
def record_attempt(username, ip, success, reason=None):
    conn = db()
    conn.execute('INSERT INTO login_attempts (ts,username,ip,success,reason) '
                 'VALUES (?,?,?,?,?)', (now_ts(), username, ip,
                                        1 if success else 0, reason))
    conn.execute('DELETE FROM login_attempts WHERE ts < ?', (now_ts() - 30 * 86400,))
    conn.commit()


def lock_remaining(user: dict) -> int:
    return max(0, (user.get('locked_until') or 0) - now_ts())


def authenticate(username, password, ip=None, user_agent=None) -> dict:
    """Return {'status': ..., ...}.

    status ∈ ok | mfa_required | invalid | locked | disabled | rate_limited
    """
    ip = ip or 'unknown'
    allowed, retry = rate_limit(f'login:{ip}', *LOGIN_RATE_LIMIT)
    if not allowed:
        record_attempt(username, ip, False, 'rate_limited')
        write_audit(username, None, 'auth.rate_limited', username,
                    result='blocked', severity='warning', ip=ip,
                    user_agent=user_agent, detail=f'retry after {retry}s')
        return {'status': 'rate_limited', 'retry_after': retry}

    user = get_user(username=username)
    if not user:
        # constant-ish work to avoid user enumeration by timing
        hash_password(password or secrets.token_hex(8))
        record_attempt(username, ip, False, 'unknown_user')
        write_audit(username, None, 'auth.failed', username, result='failure',
                    severity='warning', ip=ip, user_agent=user_agent,
                    detail='unknown user')
        return {'status': 'invalid'}

    remaining = lock_remaining(user)
    if remaining > 0:
        record_attempt(username, ip, False, 'locked')
        write_audit(username, user['id'], 'auth.locked_attempt', username,
                    result='blocked', severity='warning', ip=ip,
                    user_agent=user_agent)
        return {'status': 'locked', 'retry_after': remaining}

    if not user['is_active']:
        record_attempt(username, ip, False, 'disabled')
        write_audit(username, user['id'], 'auth.disabled_attempt', username,
                    result='blocked', severity='warning', ip=ip,
                    user_agent=user_agent)
        return {'status': 'disabled'}

    if not verify_password(password or '', user['password_hash']):
        fails = user['failed_attempts'] + 1
        locked_until = 0
        severity = 'warning'
        if fails >= MAX_FAILED_ATTEMPTS:
            locked_until = now_ts() + LOCKOUT_SECONDS
            fails = 0
            severity = 'critical'
        conn = db()
        conn.execute('UPDATE users SET failed_attempts=?, locked_until=? WHERE id=?',
                     (fails, locked_until, user['id']))
        conn.commit()
        record_attempt(username, ip, False, 'bad_password')
        write_audit(username, user['id'],
                    'auth.lockout' if locked_until else 'auth.failed',
                    username, result='failure', severity=severity, ip=ip,
                    user_agent=user_agent,
                    detail=f'failed_attempts={fails}')
        if locked_until:
            return {'status': 'locked', 'retry_after': LOCKOUT_SECONDS}
        return {'status': 'invalid',
                'attempts_left': MAX_FAILED_ATTEMPTS - fails}

    conn = db()
    conn.execute('UPDATE users SET failed_attempts=0, locked_until=0 WHERE id=?',
                 (user['id'],))
    conn.commit()

    role_mfa = ROLES.get(user['role'], {}).get('mfa_required', False)
    if user['mfa_enabled'] and user['mfa_secret']:
        return {'status': 'mfa_required', 'user': user}
    if role_mfa:
        # role demands MFA but it is not enrolled yet → force enrollment
        return {'status': 'mfa_enroll', 'user': user}
    return {'status': 'ok', 'user': user}


# ═══════════════════════════════════════════════════════════════
# SESSIONS
# ═══════════════════════════════════════════════════════════════
def load_secret_key() -> bytes:
    if os.path.exists(SECRET_KEY_FILE):
        with open(SECRET_KEY_FILE, 'rb') as fh:
            data = fh.read().strip()
            if len(data) >= 32:
                return data
    key = secrets.token_bytes(64)
    with open(SECRET_KEY_FILE, 'wb') as fh:
        fh.write(key)
    try:
        os.chmod(SECRET_KEY_FILE, 0o600)
    except Exception:
        pass
    return key


def start_session(user: dict, ip=None, user_agent=None) -> str:
    sid = secrets.token_urlsafe(32)
    ts = now_ts()
    conn = db()
    conn.execute('INSERT INTO user_sessions (sid,user_id,created_at,last_seen,'
                 'ip,user_agent) VALUES (?,?,?,?,?,?)',
                 (sid, user['id'], ts, ts, ip, (user_agent or '')[:250]))
    conn.execute('UPDATE users SET last_login=?, last_login_ip=? WHERE id=?',
                 (ts, ip, user['id']))
    conn.commit()
    session.clear()
    session['sid'] = sid
    session['uid'] = user['id']
    session['csrf'] = secrets.token_urlsafe(32)
    session['lang'] = user.get('lang') or 'ar'
    session.permanent = True
    return sid


def revoke_session(sid: str):
    conn = db()
    conn.execute('UPDATE user_sessions SET revoked=1 WHERE sid=?', (sid,))
    conn.commit()


def revoke_user_sessions(user_id: int, except_sid: str | None = None):
    conn = db()
    if except_sid:
        conn.execute('UPDATE user_sessions SET revoked=1 WHERE user_id=? AND sid<>?',
                     (user_id, except_sid))
    else:
        conn.execute('UPDATE user_sessions SET revoked=1 WHERE user_id=?', (user_id,))
    conn.commit()


def list_sessions(user_id=None):
    sql = ('SELECT s.*, u.username FROM user_sessions s '
           'JOIN users u ON u.id=s.user_id WHERE s.revoked=0')
    params = []
    if user_id:
        sql += ' AND s.user_id=?'; params.append(user_id)
    sql += ' ORDER BY s.last_seen DESC LIMIT 200'
    return [dict(r) for r in db().execute(sql, params).fetchall()]


def resolve_session() -> tuple:
    """Return (user_dict | None, reason). Enforces idle + absolute timeouts."""
    sid = session.get('sid')
    if not sid:
        return None, 'no_session'
    row = db().execute('SELECT * FROM user_sessions WHERE sid=?', (sid,)).fetchone()
    if not row or row['revoked']:
        session.clear()
        return None, 'revoked'
    now = now_ts()
    if now - row['last_seen'] > IDLE_TIMEOUT_SECONDS:
        revoke_session(sid)
        session.clear()
        return None, 'idle_timeout'
    if now - row['created_at'] > ABSOLUTE_SESSION_SECONDS:
        revoke_session(sid)
        session.clear()
        return None, 'absolute_timeout'
    user = get_user(user_id=row['user_id'])
    if not user or not user['is_active']:
        revoke_session(sid)
        session.clear()
        return None, 'disabled'
    if now - row['last_seen'] > 30:            # throttle writes
        conn = db()
        conn.execute('UPDATE user_sessions SET last_seen=? WHERE sid=?', (now, sid))
        conn.commit()
    user['permissions'] = role_permissions(user['role'])
    user['session_created'] = row['created_at']
    return user, 'ok'


# ═══════════════════════════════════════════════════════════════
# CSRF
# ═══════════════════════════════════════════════════════════════
SAFE_METHODS = {'GET', 'HEAD', 'OPTIONS', 'TRACE'}


def csrf_token() -> str:
    tok = session.get('csrf')
    if not tok:
        tok = secrets.token_urlsafe(32)
        session['csrf'] = tok
    return tok


def validate_csrf() -> bool:
    if request.method in SAFE_METHODS:
        return True
    expected = session.get('csrf')
    if not expected:
        return False
    sent = (request.headers.get('X-CSRF-Token')
            or request.form.get('csrf_token')
            or (request.get_json(silent=True) or {}).get('csrf_token')
            or '')
    return bool(sent) and hmac.compare_digest(str(sent), str(expected))


# ═══════════════════════════════════════════════════════════════
# API KEYS (machine-to-machine)
# ═══════════════════════════════════════════════════════════════
def create_api_key(name, role='analyst', created_by=None) -> dict:
    if role not in ROLES:
        raise ValueError('invalid_role')
    raw = secrets.token_urlsafe(32)
    prefix = secrets.token_hex(4)
    full = f'sag_{prefix}_{raw}'
    conn = db()
    cur = conn.execute(
        'INSERT INTO api_keys (name,prefix,key_hash,role,created_at,created_by) '
        'VALUES (?,?,?,?,?,?)',
        (name, prefix, hashlib.sha256(full.encode()).hexdigest(), role,
         now_ts(), created_by))
    conn.commit()
    return {'id': cur.lastrowid, 'name': name, 'prefix': prefix, 'key': full,
            'role': role}


def list_api_keys():
    return [dict(r) for r in db().execute(
        'SELECT id,name,prefix,role,created_at,created_by,last_used,revoked '
        'FROM api_keys ORDER BY id DESC').fetchall()]


def revoke_api_key(key_id) -> bool:
    conn = db()
    conn.execute('UPDATE api_keys SET revoked=1 WHERE id=?', (key_id,))
    conn.commit()
    return True


def verify_api_key(raw: str):
    if not raw or not raw.startswith('sag_'):
        return None
    digest = hashlib.sha256(raw.encode()).hexdigest()
    row = db().execute('SELECT * FROM api_keys WHERE revoked=0').fetchall()
    for r in row:
        if hmac.compare_digest(r['key_hash'], digest):
            conn = db()
            conn.execute('UPDATE api_keys SET last_used=? WHERE id=?',
                         (now_ts(), r['id']))
            conn.commit()
            return {'id': -r['id'], 'username': f'apikey:{r["name"]}',
                    'role': r['role'], 'is_active': 1, 'mfa_enabled': 1,
                    'must_change_pw': 0, 'lang': 'en',
                    'permissions': role_permissions(r['role']),
                    'is_api_key': True}
    return None


# ═══════════════════════════════════════════════════════════════
# DECORATORS
# ═══════════════════════════════════════════════════════════════
def _wants_json() -> bool:
    return (request.path.startswith('/api/')
            or request.accept_mimetypes.best == 'application/json'
            or request.headers.get('X-Requested-With') == 'XMLHttpRequest')


def _deny(code: int, error: str, **extra):
    if _wants_json():
        return jsonify({'success': False, 'error': error, **extra}), code
    if code == 401:
        return redirect(url_for('login', next=request.path))
    return (f'<h1>{code}</h1><p>{error}</p>', code)


def login_required(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if not getattr(g, 'user', None):
            return _deny(401, 'authentication_required',
                         reason=getattr(g, 'auth_reason', 'no_session'))
        return fn(*a, **kw)
    return wrapper


def require_perm(*perms):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            user = getattr(g, 'user', None)
            if not user:
                return _deny(401, 'authentication_required')
            granted = user.get('permissions') or role_permissions(user['role'])
            missing = [p for p in perms if p not in granted]
            if missing:
                audit('authz.denied', request.path, result='denied',
                      severity='warning', detail='missing=' + ','.join(missing))
                return _deny(403, 'permission_denied', required=list(perms))
            return fn(*a, **kw)
        return wrapper
    return deco


def require_role(*roles):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            user = getattr(g, 'user', None)
            if not user:
                return _deny(401, 'authentication_required')
            if user['role'] not in roles:
                audit('authz.denied_role', request.path, result='denied',
                      severity='warning', detail='role=' + user['role'])
                return _deny(403, 'role_denied', required=list(roles))
            return fn(*a, **kw)
        return wrapper
    return deco


# ═══════════════════════════════════════════════════════════════
# FLASK INTEGRATION
# ═══════════════════════════════════════════════════════════════
PUBLIC_ENDPOINTS = {
    'login', 'do_login', 'mfa_verify', 'logout', 'static', 'healthz',
    'mfa_enroll_page', 'mfa_enroll_confirm', 'change_password_page',
    'do_change_password',
}

CDN_HOSTS = ("https://cdnjs.cloudflare.com https://fonts.googleapis.com "
             "https://fonts.gstatic.com https://cdn.jsdelivr.net")


def install_security(app):
    from datetime import timedelta
    app.secret_key = load_secret_key()
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE='Lax',
        SESSION_COOKIE_NAME='sag_session',
        SESSION_COOKIE_SECURE=bool(os.environ.get('SAG_HTTPS')),
        PERMANENT_SESSION_LIFETIME=timedelta(seconds=ABSOLUTE_SESSION_SECONDS),
        MAX_CONTENT_LENGTH=512 * 1024 * 1024,
        JSON_SORT_KEYS=False,
    )

    @app.before_request
    def _security_before():
        g.nonce = secrets.token_urlsafe(16)
        g.user = None
        g.auth_reason = 'no_session'

        api_key = (request.headers.get('X-API-Key')
                   or request.headers.get('Authorization', '').replace('Bearer ', ''))
        if api_key and request.path.startswith('/api/'):
            u = verify_api_key(api_key.strip())
            if u:
                ok, retry = rate_limit(f'apikey:{u["username"]}', *API_RATE_LIMIT)
                if not ok:
                    return jsonify({'success': False, 'error': 'rate_limited',
                                    'retry_after': retry}), 429
                g.user = u
                g.auth_reason = 'ok'
                return None
            return jsonify({'success': False, 'error': 'invalid_api_key'}), 401

        user, reason = resolve_session()
        g.user = user
        g.auth_reason = reason

        if user:
            ok, retry = rate_limit(f'user:{user["id"]}', *API_RATE_LIMIT)
            if not ok:
                return jsonify({'success': False, 'error': 'rate_limited',
                                'retry_after': retry}), 429
            if not validate_csrf():
                audit('csrf.rejected', request.path, result='denied',
                      severity='critical')
                return jsonify({'success': False, 'error': 'csrf_invalid'}), 403
            if (user.get('must_change_pw') or password_expired(user)) and \
                    request.endpoint not in {'change_password_page',
                                             'do_change_password', 'logout',
                                             'static', 'api_me'}:
                if _wants_json():
                    return jsonify({'success': False,
                                    'error': 'password_change_required'}), 403
                return redirect(url_for('change_password_page'))
        return None

    @app.after_request
    def _security_headers(resp):
        nonce = getattr(g, 'nonce', '')
        resp.headers['Content-Security-Policy'] = (
            "default-src 'self'; "
            f"script-src 'self' 'nonce-{nonce}' {CDN_HOSTS}; "
            f"style-src 'self' 'unsafe-inline' {CDN_HOSTS}; "
            f"font-src 'self' data: {CDN_HOSTS}; "
            "img-src 'self' data: blob:; "
            "connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'self'; form-action 'self'; object-src 'none'")
        resp.headers['X-Frame-Options'] = 'DENY'
        resp.headers['X-Content-Type-Options'] = 'nosniff'
        resp.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
        resp.headers['Permissions-Policy'] = (
            'geolocation=(), microphone=(), camera=(), payment=(), usb=()')
        resp.headers['Cross-Origin-Opener-Policy'] = 'same-origin'
        resp.headers['X-Permitted-Cross-Domain-Policies'] = 'none'
        if os.environ.get('SAG_HTTPS'):
            resp.headers['Strict-Transport-Security'] = \
                'max-age=31536000; includeSubDomains'
        if request.path.startswith('/api/') or request.path == '/login':
            resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate'
            resp.headers['Pragma'] = 'no-cache'
        return resp

    @app.context_processor
    def _inject():
        user = getattr(g, 'user', None)
        lang = session.get('lang') or (user or {}).get('lang') or 'ar'
        return {
            'current_user': user,
            'csrf_token': csrf_token(),
            'nonce': getattr(g, 'nonce', ''),
            'lang': lang,
            'rtl': lang == 'ar',
            'ROLES': ROLES,
            'has_perm': (lambda p: bool(user) and p in (
                user.get('permissions') or role_permissions(user['role']))),
        }

    return app
