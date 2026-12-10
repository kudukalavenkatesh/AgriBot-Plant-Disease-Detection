import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "instance" / "plant_health.db"

EXTRA_COLUMNS = {
    "class_index": "INTEGER",
    "crop_name": "TEXT",
    "severity_level": "TEXT",
    "recovery_guidance": "TEXT",
    "sources_json": "TEXT",
}


def connect(db_path: Path | None = None):
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(target)
    db.row_factory = sqlite3.Row
    return db


@contextmanager
def _session(db_path: Path | None = None):
    db = connect(db_path)
    try:
        with db:
            yield db
    finally:
        db.close()


def init_db(db_path: Path | None = None):
    with _session(db_path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS diagnoses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_name TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            image_filename TEXT NOT NULL,
            disease_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            pesticide_recommended TEXT,
            language TEXT NOT NULL DEFAULT 'en',
            class_index INTEGER,
            crop_name TEXT,
            severity_level TEXT,
            recovery_guidance TEXT,
            sources_json TEXT
        )""")
        existing_cols = {
            row["name"] for row in db.execute("PRAGMA table_info(diagnoses)").fetchall()
        }
        for col_name, col_type in EXTRA_COLUMNS.items():
            if col_name not in existing_cols:
                db.execute(f"ALTER TABLE diagnoses ADD COLUMN {col_name} {col_type}")


def add_record(
    farmer_name,
    image_filename,
    disease_name,
    confidence,
    pesticide,
    language,
    class_index=None,
    crop_name=None,
    severity_level=None,
    recovery_guidance=None,
    sources=None,
    db_path: Path | None = None,
):
    sources_json = json.dumps(sources or [], ensure_ascii=False)
    with _session(db_path) as db:
        cursor = db.execute(
            """INSERT INTO diagnoses
            (farmer_name, image_filename, disease_name, confidence, pesticide_recommended,
             language, class_index, crop_name, severity_level, recovery_guidance, sources_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                farmer_name,
                image_filename,
                disease_name,
                confidence,
                pesticide,
                language,
                class_index,
                crop_name,
                severity_level,
                recovery_guidance,
                sources_json,
            ),
        )
        return cursor.lastrowid


def update_record_sources(record_id: int, sources: list[dict] | list[str], db_path: Path | None = None):
    if not record_id:
        return
    with _session(db_path) as db:
        db.execute(
            "UPDATE diagnoses SET sources_json = ? WHERE id = ?",
            (json.dumps(sources or [], ensure_ascii=False), record_id),
        )


def get_records(limit=100, db_path: Path | None = None):
    with _session(db_path) as db:
        return db.execute(
            "SELECT * FROM diagnoses ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def get_record_by_id(record_id: int, db_path: Path | None = None):
    with _session(db_path) as db:
        return db.execute("SELECT * FROM diagnoses WHERE id = ?", (record_id,)).fetchone()


def get_dashboard_metrics(language_names: dict | None = None, db_path: Path | None = None) -> dict:
    """Compute the 5 agreed dashboard metrics from SQLite diagnoses history."""
    with _session(db_path) as db:
        total_diagnoses = db.execute("SELECT COUNT(*) FROM diagnoses").fetchone()[0]
        common_row = db.execute(
            """SELECT disease_name, COUNT(*) AS cnt
               FROM diagnoses
               GROUP BY disease_name
               ORDER BY cnt DESC, disease_name ASC
               LIMIT 1"""
        ).fetchone()
        weekly_count = db.execute(
            "SELECT COUNT(*) FROM diagnoses WHERE datetime(created_at) >= datetime('now', '-7 days')"
        ).fetchone()[0]
        lang_rows = db.execute(
            """SELECT language, COUNT(*) AS cnt
               FROM diagnoses
               GROUP BY language
               ORDER BY cnt DESC, language ASC"""
        ).fetchall()
        recent_rows = db.execute(
            "SELECT * FROM diagnoses ORDER BY created_at DESC, id DESC LIMIT 10"
        ).fetchall()

    languages_used = []
    for row in lang_rows:
        code = row["language"]
        display = language_names.get(code, {}).get("name", code.upper()) if language_names else code.upper()
        languages_used.append({"code": code, "name": display, "count": row["cnt"]})

    return {
        "total_diagnoses": total_diagnoses,
        "most_common_disease": common_row["disease_name"] if common_row else "No records yet",
        "most_common_count": common_row["cnt"] if common_row else 0,
        "diagnoses_this_week": weekly_count,
        "languages_count": len(languages_used),
        "languages_used": languages_used,
        "recent_predictions": recent_rows,
    }
