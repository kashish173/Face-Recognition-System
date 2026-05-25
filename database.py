"""
database.py — SQLite setup & queries for the Face Recognition Attendance System.

Tables:
  - faces: maps a unique integer ID to a person's name
  - attendance: stores attendance logs with daily deduplication
"""

import sqlite3
from datetime import date
from pathlib import Path

DB_PATH = Path(__file__).parent / "attendance.db"


def get_connection():
    """Get a connection to the SQLite database."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """Create the faces and attendance tables if they don't exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Create tables
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            date TEXT NOT NULL
        )
    """)

    # Index for fast attendance deduplication lookups
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_attendance_name_date
        ON attendance (name, date)
    """)

    conn.commit()
    conn.close()
    print("[DB] Database initialized successfully.")


def get_or_create_face(name):
    """
    Get the ID for a name, creating it if it doesn't exist.

    Args:
        name: Person's name (str)

    Returns:
        Integer ID for the person.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM faces WHERE name = ?", (name,))
    row = cursor.fetchone()

    if row:
        face_id = row[0]
    else:
        cursor.execute("INSERT INTO faces (name) VALUES (?)", (name,))
        face_id = cursor.lastrowid
        conn.commit()

    conn.close()
    return face_id


def get_name_by_id(face_id):
    """
    Look up a name by its integer ID.

    Args:
        face_id: Integer ID

    Returns:
        String name or "Unknown"
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM faces WHERE id = ?", (face_id,))
    row = cursor.fetchone()
    conn.close()
    
    return row[0] if row else "Unknown"


def get_all_faces():
    """
    Retrieve all registered faces (id, name).
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name FROM faces")
    rows = cursor.fetchall()
    conn.close()
    return rows


def list_registered_names():
    """
    Get a list of all unique registered names.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM faces ORDER BY name")
    names = [row[0] for row in cursor.fetchall()]
    conn.close()
    return names


def log_attendance(name):
    """
    Log attendance for a person. Only one entry per person per day (deduplication).
    """
    today = date.today().isoformat()
    conn = get_connection()
    cursor = conn.cursor()

    # Check if already logged today
    cursor.execute(
        "SELECT COUNT(*) FROM attendance WHERE name = ? AND date = ?",
        (name, today)
    )
    count = cursor.fetchone()[0]

    if count > 0:
        conn.close()
        return False

    # Log new attendance
    cursor.execute(
        "INSERT INTO attendance (name, date) VALUES (?, ?)",
        (name, today)
    )
    conn.commit()
    conn.close()
    print(f"[ATTENDANCE] Logged attendance for '{name}' on {today}.")
    return True


def get_attendance(target_date=None):
    """
    Query attendance records.
    """
    conn = get_connection()
    cursor = conn.cursor()

    if target_date:
        cursor.execute(
            "SELECT name, timestamp, date FROM attendance WHERE date = ? ORDER BY timestamp",
            (target_date,)
        )
    else:
        cursor.execute(
            "SELECT name, timestamp, date FROM attendance ORDER BY date DESC, timestamp"
        )

    rows = cursor.fetchall()
    conn.close()
    return rows


def delete_face(name):
    """Remove a person's registration."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM faces WHERE name = ?", (name,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted
