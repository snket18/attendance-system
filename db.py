"""
db.py — NeonDB (PostgreSQL) integration for Smart Classroom AI
"""

import os
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()
_DSN = os.getenv("DATABASE_URL")


def _connect():
    return psycopg2.connect(_DSN, cursor_factory=psycopg2.extras.RealDictCursor)


def init_db():
    with _connect() as conn:
        with conn.cursor() as cur:
            # Students table — stores profile photos as binary
            cur.execute("""
                CREATE TABLE IF NOT EXISTS students (
                    id        SERIAL PRIMARY KEY,
                    name      TEXT NOT NULL,
                    prn       TEXT NOT NULL,
                    photo     BYTEA NOT NULL,
                    added_at  TIMESTAMP NOT NULL DEFAULT NOW()
                );
            """)
            # Attendance table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS attendance (
                    id           SERIAL PRIMARY KEY,
                    name         TEXT NOT NULL,
                    prn          TEXT NOT NULL,
                    marked_at    TIMESTAMP NOT NULL DEFAULT NOW(),
                    session_date DATE NOT NULL DEFAULT CURRENT_DATE,
                    UNIQUE(prn, session_date)
                );
            """)
            # Session reports
            cur.execute("""
                CREATE TABLE IF NOT EXISTS session_reports (
                    id           SERIAL PRIMARY KEY,
                    session_date DATE NOT NULL DEFAULT CURRENT_DATE,
                    generated_at TIMESTAMP NOT NULL DEFAULT NOW(),
                    report_json  JSONB NOT NULL
                );
            """)
        conn.commit()
    print("[db] Tables ready.")


# ── Student enrollment ────────────────────────────────────────────────────────

def add_student_photo(name: str, prn: str, image_bytes: bytes) -> int:
    """Save a student face photo to DB. Returns new row id."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO students (name, prn, photo)
                VALUES (%s, %s, %s) RETURNING id;
            """, (name, prn, psycopg2.Binary(image_bytes)))
            row_id = cur.fetchone()["id"]
        conn.commit()
    print(f"[db] Photo saved for {name} ({prn}) → id={row_id}")
    return row_id


def get_all_student_photos() -> list[dict]:
    """Return all student photos as list of {name, prn, photo_bytes}."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT name, prn, photo FROM students ORDER BY id;")
            rows = cur.fetchall()
    return [{"name": r["name"], "prn": r["prn"], "photo": bytes(r["photo"])} for r in rows]


def delete_student(prn: str) -> int:
    """Delete all photos for a student by PRN. Returns deleted count."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM students WHERE prn = %s;", (prn,))
            count = cur.rowcount
        conn.commit()
    return count


def list_students() -> list[dict]:
    """Return unique students (name, prn, photo_count)."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT name, prn, COUNT(*) AS photo_count
                FROM students GROUP BY name, prn ORDER BY name;
            """)
            return [dict(r) for r in cur.fetchall()]


# ── Attendance ────────────────────────────────────────────────────────────────

def mark_attendance(name: str, prn: str, marked_at: str) -> bool:
    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO attendance (name, prn, marked_at, session_date)
                    VALUES (%s, %s, %s, CURRENT_DATE)
                    ON CONFLICT (prn, session_date) DO NOTHING
                    RETURNING id;
                """, (name, prn, marked_at))
                inserted = cur.fetchone() is not None
            conn.commit()
        if inserted:
            print(f"[db] Attendance saved: {name} ({prn})")
        return inserted
    except Exception as e:
        print(f"[db] mark_attendance error: {e}")
        return False


def get_today_attendance() -> list[dict]:
    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT name, prn, TO_CHAR(marked_at, 'HH24:MI:SS') AS marked_at
                    FROM attendance WHERE session_date = CURRENT_DATE
                    ORDER BY marked_at ASC;
                """)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"[db] get_today_attendance error: {e}")
        return []


def get_all_attendance_history() -> list[dict]:
    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT name, prn,
                           TO_CHAR(session_date, 'YYYY-MM-DD') AS session_date,
                           TO_CHAR(marked_at, 'HH24:MI:SS') AS marked_at
                    FROM attendance ORDER BY session_date DESC, marked_at ASC;
                """)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"[db] get_all_attendance_history error: {e}")
        return []


# ── Reports ───────────────────────────────────────────────────────────────────

def log_session_record(record: dict):
    """No-op stub kept for compatibility with camera.py import."""
    pass


def save_report(report: dict):
    try:
        import json
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO session_reports (report_json)
                    VALUES (%s);
                """, (json.dumps(report),))
            conn.commit()
        print("[db] Session report saved.")
    except Exception as e:
        print(f"[db] save_report error: {e}")
