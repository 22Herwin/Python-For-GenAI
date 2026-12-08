"""Module 19.7 - Non-blocking interaction logging helper."""

import sqlite3
import time
from pathlib import Path

def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float, path: str = "data/interactions.db") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS logs(session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)")
        connection.execute("INSERT INTO logs VALUES(?,?,?,?,?,?)", (session_id, query, response[:500], tokens, latency_ms, time.time()))
