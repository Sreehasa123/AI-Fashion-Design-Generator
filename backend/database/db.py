"""SQLite database initialization and CRUD repository for STYLEGEN AI."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

from backend.database.models import DesignRecord

logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Raised when an SQLite persistence operation fails."""


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS designs (
    design_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('success', 'failed')),
    collection TEXT NOT NULL,
    garment_type TEXT NOT NULL,
    fabric TEXT NOT NULL,
    primary_color TEXT NOT NULL,
    primary_color_hex TEXT DEFAULT '',
    secondary_color TEXT DEFAULT '',
    secondary_color_hex TEXT DEFAULT '',
    occasion TEXT NOT NULL,
    fashion_style TEXT NOT NULL,
    sleeve_design TEXT,
    neck_design TEXT,
    pattern TEXT NOT NULL,
    fit_silhouette TEXT NOT NULL,
    presentation_mode TEXT NOT NULL,
    saree_drape_style TEXT,
    saree_border_detail TEXT,
    custom_description TEXT DEFAULT '',
    generated_prompt TEXT NOT NULL,
    negative_prompt TEXT DEFAULT '',
    ai_provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    inference_provider TEXT DEFAULT '',
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    num_inference_steps INTEGER,
    guidance_scale REAL,
    seed_used INTEGER,
    elapsed_seconds REAL DEFAULT 0.0,
    image_path TEXT NOT NULL DEFAULT '',
    file_size_bytes INTEGER DEFAULT 0,
    dominant_colors_json TEXT DEFAULT '[]',
    error_message TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_designs_created_at ON designs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_designs_status ON designs (status);
CREATE INDEX IF NOT EXISTS idx_designs_garment ON designs (garment_type);
"""


class DesignRepository:
    """Encapsulates SQLite operations for design history and image metadata."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Context-managed SQLite connection with row dictionary access."""
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            logger.exception("SQLite operation failed")
            raise DatabaseError(f"Database error: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def insert_design(self, record: DesignRecord) -> str:
        """Persist a design generation record.

        Enforces that successful records always carry a non-empty image_path.
        """
        if record.status not in ("success", "failed"):
            raise ValueError(f"Invalid design status '{record.status}'.")
        if record.status == "success" and not record.image_path.strip():
            raise ValueError("Successful design records must include a saved image_path.")

        sql = """
        INSERT INTO designs (
            design_id, created_at, status, collection, garment_type, fabric,
            primary_color, primary_color_hex, secondary_color, secondary_color_hex,
            occasion, fashion_style, sleeve_design, neck_design, pattern,
            fit_silhouette, presentation_mode, saree_drape_style, saree_border_detail,
            custom_description, generated_prompt, negative_prompt,
            ai_provider, model_id, inference_provider,
            width, height, num_inference_steps, guidance_scale, seed_used,
            elapsed_seconds, image_path, file_size_bytes, dominant_colors_json, error_message
        ) VALUES (
            :design_id, :created_at, :status, :collection, :garment_type, :fabric,
            :primary_color, :primary_color_hex, :secondary_color, :secondary_color_hex,
            :occasion, :fashion_style, :sleeve_design, :neck_design, :pattern,
            :fit_silhouette, :presentation_mode, :saree_drape_style, :saree_border_detail,
            :custom_description, :generated_prompt, :negative_prompt,
            :ai_provider, :model_id, :inference_provider,
            :width, :height, :num_inference_steps, :guidance_scale, :seed_used,
            :elapsed_seconds, :image_path, :file_size_bytes, :dominant_colors_json, :error_message
        )
        """
        with self._connection() as conn:
            conn.execute(sql, record.to_row_params())
        return record.design_id

    def get_design(self, design_id: str) -> Optional[DesignRecord]:
        """Retrieve a single design record by unique design_id."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM designs WHERE design_id = ?",
                (design_id,),
            ).fetchone()
        return DesignRecord.from_row(dict(row)) if row else None

    def list_designs(
        self,
        status: Optional[str] = None,
        collection: Optional[str] = None,
        garment_type: Optional[str] = None,
        occasion: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: int = 100,
    ) -> List[DesignRecord]:
        """Query design records ordered newest-first with optional filters."""
        clauses: List[str] = []
        params: List[object] = []

        if status:
            clauses.append("status = ?")
            params.append(status)
        if collection and collection != "All":
            clauses.append("collection = ?")
            params.append(collection)
        if garment_type and garment_type != "All":
            clauses.append("garment_type = ?")
            params.append(garment_type)
        if occasion and occasion != "All":
            clauses.append("occasion = ?")
            params.append(occasion)
        if search_query and search_query.strip():
            like = f"%{search_query.strip()}%"
            clauses.append(
                "(garment_type LIKE ? OR fabric LIKE ? OR primary_color LIKE ? "
                "OR fashion_style LIKE ? OR custom_description LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM designs {where_sql} ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, int(limit)))

        with self._connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        return [DesignRecord.from_row(dict(row)) for row in rows]

    def delete_design(self, design_id: str) -> Optional[DesignRecord]:
        """Delete a design record by ID and return the deleted record if found."""
        existing = self.get_design(design_id)
        if existing is None:
            return None

        with self._connection() as conn:
            conn.execute("DELETE FROM designs WHERE design_id = ?", (design_id,))
        return existing

    def count_by_status(self) -> dict[str, int]:
        """Return aggregate counts grouped by generation status."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM designs GROUP BY status"
            ).fetchall()
        counts = {"success": 0, "failed": 0}
        for row in rows:
            counts[row["status"]] = int(row["cnt"])
        return counts
