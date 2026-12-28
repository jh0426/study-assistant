import json
import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.getenv("HISTORY_DB_PATH", "data/chat_history.db"))


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_history_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                citations TEXT NOT NULL,
                mode TEXT DEFAULT 'hybrid',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_chat_turn(question: str, answer: str, citations: list[dict], mode: str = "hybrid") -> int:
    init_history_db()
    with _get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO chat_history (question, answer, citations, mode) VALUES (?, ?, ?, ?)",
            (question, answer, json.dumps(citations, ensure_ascii=False), mode),
        )
        return int(cur.lastrowid)


def get_chat_history() -> list[dict]:
    init_history_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, question, answer, citations, mode, created_at FROM chat_history ORDER BY id ASC"
        ).fetchall()
    return [
        {
            "id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "citations": json.loads(row["citations"]),
            "mode": row["mode"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def delete_chat_turn(item_id: int) -> bool:
    init_history_db()
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM chat_history WHERE id = ?", (item_id,))
        return cur.rowcount > 0


def clear_chat_history() -> int:
    init_history_db()
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM chat_history")
        return cur.rowcount
