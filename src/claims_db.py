import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

DEFAULT_DB_PATH = Path("data/claims.db")


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    with closing(get_connection(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS claims (
                id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                phash TEXT NOT NULL,
                embedding TEXT,
                fields TEXT NOT NULL,
                submitted_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_claims_sha256 ON claims(sha256)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_claims_phash ON claims(phash)")
        conn.commit()


def insert_claim(
    claim_id: str,
    sha256: str,
    phash: str,
    fields: Dict[str, Any],
    submitted_at: Optional[str] = None,
    embedding: Optional[np.ndarray] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict:
    """Insert or replace a submitted receipt claim record in SQLite."""
    init_db(db_path)
    ts = submitted_at or datetime.now(timezone.utc).isoformat()
    emb_json = json.dumps(embedding.astype(float).tolist()) if embedding is not None else None
    fields_json = json.dumps(fields, sort_keys=True)

    with closing(get_connection(db_path)) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO claims (id, sha256, phash, embedding, fields, submitted_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (claim_id, sha256, phash, emb_json, fields_json, ts),
        )
        conn.commit()

    return {
        "id": claim_id,
        "sha256": sha256,
        "phash": phash,
        "fields": fields,
        "submitted_at": ts,
    }


def fetch_all_claims(db_path: Path = DEFAULT_DB_PATH) -> List[dict]:
    if not db_path.exists():
        return []
    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM claims ORDER BY submitted_at ASC").fetchall()
    results = []
    for r in rows:
        emb = np.array(json.loads(r["embedding"]), dtype=np.float32) if r["embedding"] else None
        results.append(
            {
                "id": r["id"],
                "sha256": r["sha256"],
                "phash": r["phash"],
                "embedding": emb,
                "fields": json.loads(r["fields"]),
                "submitted_at": r["submitted_at"],
            }
        )
    return results


if __name__ == "__main__":
    test_db = Path("data/claims_smoke.db")
    if test_db.exists():
        test_db.unlink()
    rec = insert_claim(
        claim_id="CLM-001",
        sha256="a" * 64,
        phash="0f0f0f0f0f0f0f0f",
        fields={"vendor": "AP MART", "date": "2026-12-10", "total": 450.0, "receipt_no": "INV-101"},
        db_path=test_db,
    )
    print("Inserted:", rec["id"], "| Total rows:", len(fetch_all_claims(test_db)))
    test_db.unlink()