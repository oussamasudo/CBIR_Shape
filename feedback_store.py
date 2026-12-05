"""Stockage local des avis de pertinence sur les résultats de recherche."""

import sqlite3
from contextlib import closing
from pathlib import Path

DATABASE = Path(__file__).with_name("feedback.sqlite3")
SCHEMA = """
    CREATE TABLE IF NOT EXISTS feedback (
        query_id TEXT NOT NULL,
        query_name TEXT NOT NULL,
        result_name TEXT NOT NULL,
        relevant INTEGER NOT NULL CHECK (relevant IN (0, 1)),
        PRIMARY KEY (query_id, result_name)
    )
"""


def load_votes(query_id):
    """Retourne les votes enregistrés pour une requête, par nom de résultat."""
    if not DATABASE.is_file():
        return {}
    with closing(sqlite3.connect(DATABASE)) as connection:
        connection.execute(SCHEMA)
        rows = connection.execute(
            "SELECT result_name, relevant FROM feedback WHERE query_id = ?", (query_id,)
        )
        return dict(rows)


def save_vote(query_id, query_name, result_name, relevant):
    """Enregistre ou modifie un avis. Une valeur None retire l'avis."""
    with closing(sqlite3.connect(DATABASE)) as connection, connection:
        connection.execute(SCHEMA)
        if relevant is None:
            connection.execute(
                "DELETE FROM feedback WHERE query_id = ? AND result_name = ?", (query_id, result_name)
            )
        else:
            connection.execute(
                """
                INSERT INTO feedback (query_id, query_name, result_name, relevant)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (query_id, result_name) DO UPDATE SET
                    query_name = excluded.query_name,
                    relevant = excluded.relevant
                """,
                (query_id, query_name, result_name, relevant),
            )
