"""SQLite persistence: normalised schema, indexes, and query logging.

Tables
------
intents, risk_levels            lookup tables
support_tickets                 historical tickets (loaded from CSV)
transactions                    transaction records (loaded from CSV)
query_log                       one row per processed customer query
query_log_actions               suggested actions for each query (1-to-many)
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, Iterator, List, Optional

import pandas as pd

from src.config import (DB_PATH, INTENT_LABELS, TICKETS_CSV, TRANSACTIONS_CSV)

SCHEMA = """
CREATE TABLE IF NOT EXISTS intents (
    intent_id INTEGER PRIMARY KEY, intent_name TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS risk_levels (
    risk_level_id INTEGER PRIMARY KEY, risk_name TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id TEXT PRIMARY KEY, date_created TEXT, customer_id TEXT, channel TEXT,
    category TEXT, sub_category TEXT, query_text TEXT, sentiment TEXT,
    risk_level_id INTEGER REFERENCES risk_levels(risk_level_id),
    resolution_text TEXT, resolution_time_minutes INTEGER, resolved_by TEXT,
    customer_satisfaction INTEGER, escalated TEXT);
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY, account_id TEXT, timestamp TEXT, amount_inr REAL,
    merchant_name TEXT, merchant_category TEXT, transaction_type TEXT, city TEXT,
    hour_of_day INTEGER, day_of_week TEXT, is_international TEXT, velocity_flag TEXT,
    geo_anomaly_flag TEXT, high_amount_flag TEXT, fraud_label INTEGER, fraud_reason TEXT);
CREATE TABLE IF NOT EXISTS query_log (
    query_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
    query_text TEXT NOT NULL,
    intent_id INTEGER REFERENCES intents(intent_id), intent_confidence REAL,
    sentiment_label TEXT, urgency_score REAL,
    risk_level_id INTEGER REFERENCES risk_levels(risk_level_id),
    response_text TEXT, response_mode TEXT, latency_ms REAL);
CREATE TABLE IF NOT EXISTS query_log_actions (
    action_id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id INTEGER NOT NULL REFERENCES query_log(query_id),
    action_name TEXT NOT NULL, priority TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON support_tickets(category);
CREATE INDEX IF NOT EXISTS idx_tickets_risk ON support_tickets(risk_level_id);
CREATE INDEX IF NOT EXISTS idx_txn_fraud ON transactions(fraud_label);
CREATE INDEX IF NOT EXISTS idx_txn_account ON transactions(account_id);
CREATE INDEX IF NOT EXISTS idx_txn_type ON transactions(transaction_type);
CREATE INDEX IF NOT EXISTS idx_log_created ON query_log(created_at);
CREATE INDEX IF NOT EXISTS idx_log_risk ON query_log(risk_level_id);
CREATE INDEX IF NOT EXISTS idx_log_intent ON query_log(intent_id);
CREATE INDEX IF NOT EXISTS idx_log_actions_query ON query_log_actions(query_id);
"""


@contextmanager
def get_connection(path=DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a connection that commits on success and rolls back on error."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialise_database(path=DB_PATH) -> None:
    """Create schema, seed lookups and load the CSV datasets (idempotent)."""
    with get_connection(path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT OR IGNORE INTO intents(intent_name) VALUES (?)",
                         [(name,) for name in INTENT_LABELS])
        conn.executemany("INSERT OR IGNORE INTO risk_levels(risk_name) VALUES (?)",
                         [("Low",), ("Medium",), ("High",)])
        risk_map = dict(conn.execute("SELECT risk_name, risk_level_id FROM risk_levels"))
        if conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0] == 0:
            tickets = pd.read_csv(TICKETS_CSV)
            tickets["risk_level_id"] = tickets.pop("risk_level").map(risk_map)
            tickets.to_sql("support_tickets", conn, if_exists="append", index=False)
        if conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0:
            pd.read_csv(TRANSACTIONS_CSV).to_sql("transactions", conn, if_exists="append", index=False)


def log_query(result: Dict, path=DB_PATH) -> Optional[int]:
    """Persist a processed query; returns the new query_id (None on DB error)."""
    try:
        with get_connection(path) as conn:
            intent_id = conn.execute("SELECT intent_id FROM intents WHERE intent_name=?",
                                     (result["intent"],)).fetchone()[0]
            risk_id = conn.execute("SELECT risk_level_id FROM risk_levels WHERE risk_name=?",
                                   (result["risk"]["level"],)).fetchone()[0]
            cursor = conn.execute(
                """INSERT INTO query_log(created_at, query_text, intent_id, intent_confidence,
                   sentiment_label, urgency_score, risk_level_id, response_text, response_mode, latency_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (datetime.now().isoformat(timespec="seconds"), result["query"], intent_id,
                 result["intent_confidence"], result["sentiment"]["label"],
                 result["sentiment"]["urgency_score"], risk_id, result["response"]["text"],
                 result["response"]["mode"], result["latency_ms"]))
            query_id = cursor.lastrowid
            conn.executemany(
                "INSERT INTO query_log_actions(query_id, action_name, priority, detail) VALUES (?,?,?,?)",
                [(query_id, a["action"], a["priority"], a["detail"]) for a in result["actions"]])
            return query_id
    except sqlite3.Error as err:
        print(f"[db] could not log query: {err}")
        return None


def fetch_query_log(limit: int = 20, offset: int = 0, risk: Optional[str] = None) -> pd.DataFrame:
    """Paginated history of processed queries, optionally filtered by risk."""
    sql = """SELECT q.query_id, q.created_at, q.query_text, i.intent_name AS intent,
                    r.risk_name AS risk, q.sentiment_label, q.latency_ms
             FROM query_log q JOIN intents i USING(intent_id) JOIN risk_levels r USING(risk_level_id)
             {where} ORDER BY q.query_id DESC LIMIT ? OFFSET ?"""
    params: List = []
    where = ""
    if risk and risk != "All":
        where, params = "WHERE r.risk_name = ?", [risk]
    try:
        with get_connection() as conn:
            return pd.read_sql_query(sql.format(where=where), conn, params=params + [limit, offset])
    except sqlite3.Error:
        return pd.DataFrame()


def fetch_table_page(table: str, limit: int, offset: int, where: str = "", params=()) -> pd.DataFrame:
    """Paginated read of a whitelisted table (for the dashboard explorer)."""
    if table not in {"support_tickets", "transactions"}:
        raise ValueError("Unsupported table")
    with get_connection() as conn:
        return pd.read_sql_query(f"SELECT * FROM {table} {where} LIMIT ? OFFSET ?", conn,
                                 params=list(params) + [limit, offset])


def count_rows(table: str, where: str = "", params=()) -> int:
    if table not in {"support_tickets", "transactions", "query_log"}:
        raise ValueError("Unsupported table")
    with get_connection() as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table} {where}", params).fetchone()[0]
