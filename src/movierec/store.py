"""SQLite 持久化：用户录入的电影、访客档案与其评分。

设计约束：
- 内置 MovieLens 的 movieId 最大 49530，自定义电影从 CUSTOM_ID_BASE 起编号，永不冲突；
- 每次操作开一个短连接（FastAPI 同步端点跑在线程池里，长连接需要 check_same_thread 与锁）；
- 只存"事实"（谁录了什么），派生的向量/邻居由 catalog.CatalogOverlay 负责。
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

CUSTOM_ID_BASE = 1_000_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS custom_movies (
    movie_id   INTEGER PRIMARY KEY,
    title      TEXT NOT NULL,
    year       INTEGER,
    genres     TEXT NOT NULL DEFAULT '',
    tags       TEXT NOT NULL DEFAULT '',
    imdb_id    TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS visitors (
    visitor_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    name              TEXT,
    gender            TEXT,
    age_bucket        TEXT,
    education         TEXT,
    favorite_genres   TEXT NOT NULL DEFAULT '[]',
    created_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS visitor_ratings (
    visitor_id INTEGER NOT NULL,
    movie_id   INTEGER NOT NULL,
    rating     REAL NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (visitor_id, movie_id),
    FOREIGN KEY (visitor_id) REFERENCES visitors(visitor_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_visitor_ratings_visitor ON visitor_ratings(visitor_id);
CREATE INDEX IF NOT EXISTS idx_custom_movies_title ON custom_movies(title);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    # ------------------------------------------------------------- 电影
    def add_movie(self, title: str, genres, year=None, tags="", imdb_id=None) -> int:
        """写入库并返回分配的自定义 movieId。"""
        clean = [g.strip() for g in genres if str(g).strip()] if genres else []
        if not str(title).strip():
            raise ValueError("电影标题不能为空")
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(movie_id) AS m FROM custom_movies").fetchone()
            next_id = CUSTOM_ID_BASE + 1 if row["m"] is None else int(row["m"]) + 1
            conn.execute(
                "INSERT INTO custom_movies (movie_id, title, year, genres, tags, imdb_id, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (next_id, str(title).strip(), year, "|".join(clean), str(tags or ""), imdb_id, _now()),
            )
        return next_id

    def list_movies(self, limit: int = 100, offset: int = 0) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM custom_movies ORDER BY movie_id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._movie_dict(r) for r in rows]

    def count_movies(self) -> int:
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) AS c FROM custom_movies").fetchone()["c"])

    def delete_movie(self, movie_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM custom_movies WHERE movie_id = ?", (int(movie_id),))
            return cur.rowcount > 0

    @staticmethod
    def _movie_dict(row: sqlite3.Row) -> dict:
        return {
            "movie_id": int(row["movie_id"]),
            "title": row["title"],
            "year": row["year"],
            "genres": [g for g in str(row["genres"]).split("|") if g],
            "tags": str(row["tags"] or ""),
            "imdb_id": row["imdb_id"],
            "source": "user",
        }

    # ------------------------------------------------------------- 访客
    def create_visitor(
        self,
        gender: str | None = None,
        age_bucket: str | None = None,
        education: str | None = None,
        favorite_genres=None,
        name: str | None = None,
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO visitors (name, gender, age_bucket, education, favorite_genres, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (
                    name,
                    (gender or "").upper() or None,
                    age_bucket,
                    education,
                    json.dumps(list(favorite_genres or []), ensure_ascii=False),
                    _now(),
                ),
            )
            return int(cur.lastrowid)

    def get_visitor(self, visitor_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM visitors WHERE visitor_id = ?", (int(visitor_id),)
            ).fetchone()
        if row is None:
            return None
        return {
            "visitor_id": int(row["visitor_id"]),
            "name": row["name"],
            "gender": row["gender"],
            "age_bucket": row["age_bucket"],
            "education": row["education"],
            "favorite_genres": json.loads(row["favorite_genres"] or "[]"),
            "ratings": self.get_ratings(int(row["visitor_id"])),
        }

    def list_visitors(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT v.visitor_id, v.name, v.gender, v.age_bucket, v.education,
                          COUNT(r.movie_id) AS rated_count
                   FROM visitors v LEFT JOIN visitor_ratings r ON r.visitor_id = v.visitor_id
                   GROUP BY v.visitor_id ORDER BY v.visitor_id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def rate(self, visitor_id: int, movie_id: int, rating: float) -> None:
        if not 0.5 <= float(rating) <= 5.0:
            raise ValueError("评分需在 0.5~5.0 之间")
        with self._conn() as conn:
            if conn.execute("SELECT 1 FROM visitors WHERE visitor_id = ?", (int(visitor_id),)).fetchone() is None:
                raise KeyError(f"visitor {visitor_id} 不存在")
            conn.execute(
                "INSERT INTO visitor_ratings (visitor_id, movie_id, rating, created_at) VALUES (?,?,?,?)"
                " ON CONFLICT(visitor_id, movie_id) DO UPDATE SET rating=excluded.rating,"
                " created_at=excluded.created_at",
                (int(visitor_id), int(movie_id), float(rating), _now()),
            )

    def get_ratings(self, visitor_id: int) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT movie_id, rating FROM visitor_ratings WHERE visitor_id = ?"
                " ORDER BY rating DESC, movie_id",
                (int(visitor_id),),
            ).fetchall()
        return [{"movie_id": int(r["movie_id"]), "rating": float(r["rating"])} for r in rows]

    def delete_visitor(self, visitor_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM visitors WHERE visitor_id = ?", (int(visitor_id),))
            return cur.rowcount > 0

    def stats(self) -> dict:
        with self._conn() as conn:
            return {
                "custom_movies": int(conn.execute("SELECT COUNT(*) AS c FROM custom_movies").fetchone()["c"]),
                "visitors": int(conn.execute("SELECT COUNT(*) AS c FROM visitors").fetchone()["c"]),
                "visitor_ratings": int(
                    conn.execute("SELECT COUNT(*) AS c FROM visitor_ratings").fetchone()["c"]
                ),
                "db_path": str(self.path),
            }
