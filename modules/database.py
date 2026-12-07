
import sqlite3
from pathlib import Path
from contextlib import contextmanager
import pandas as pd


# Database location
DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "database"
    / "documents.db"
)


# 1. Database connection
@contextmanager
def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.execute("PRAGMA foreign_keys = ON")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# 2. Initialise database
def init_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                document_type TEXT NOT NULL,
                content TEXT NOT NULL,
                publisher TEXT,
                country TEXT,
                created_at TIMESTAMP
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                entity_id INTEGER PRIMARY KEY
                    AUTOINCREMENT,
                document_id TEXT NOT NULL,
                entity_text TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,

                FOREIGN KEY (document_id)
                    REFERENCES documents(document_id)
                    ON DELETE CASCADE
            )
        """)
        # Store original uploaded article files
        conn.execute("""
            CREATE TABLE IF NOT EXISTS article_files (
                document_id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                file_data BLOB NOT NULL,

                FOREIGN KEY (document_id)
                    REFERENCES documents(document_id)
                    ON DELETE CASCADE
            )
        """)
        # Indexes for faster retrieval
        conn.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_entity_text
            ON entities(
                entity_text COLLATE NOCASE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_entity_type
            ON entities(entity_type)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_document_id
            ON entities(document_id)
        """)


# 3. Save document and entities
def save_document(document, entities, source_file=None):
    with get_connection() as conn:

        conn.execute("""
            INSERT INTO documents (
                document_id,
                title,
                document_type,
                content,
                publisher,
                country
            )
            VALUES (?, ?, ?, ?, ?, ?)

            ON CONFLICT(document_id)
            DO UPDATE SET
                title = excluded.title,
                document_type = excluded.document_type,
                content = excluded.content,
                publisher = excluded.publisher,
                country = excluded.country
        """, (
            document["Document_ID"],
            document["Title"],
            document["Document_Type"],
            document["Document_Text"],
            document.get("Publisher", ""),
            document.get("Country", "")
        ))

        # Remove previous entities when re-indexing
        conn.execute("""
            DELETE FROM entities
            WHERE document_id = ?
        """, (document["Document_ID"],))

        # Save recognised entities
        conn.executemany("""
            INSERT INTO entities (
                document_id,
                entity_text,
                entity_type,
                start_char,
                end_char
            )
            VALUES (?, ?, ?, ?, ?)
        """, [
            (
                document["Document_ID"],
                entity["Entity"],
                entity["Type"],
                entity["Start"],
                entity["End"]
            )
            for entity in entities
        ])
        # Save original uploaded file when provided
        if source_file is not None:

            conn.execute("""
                INSERT INTO article_files (
                    document_id,
                    file_name,
                    mime_type,
                    file_data
                )
                VALUES (?, ?, ?, ?)

                ON CONFLICT(document_id)
                DO UPDATE SET
                    file_name = excluded.file_name,
                    mime_type = excluded.mime_type,
                    file_data = excluded.file_data
            """, (
                document["Document_ID"],
                source_file["file_name"],
                source_file["mime_type"],
                source_file["file_data"]
            ))

# 4. Retrieve indexed document IDs
def get_indexed_document_ids():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT document_id
            FROM documents
            WHERE document_type = 'Journal'
        """).fetchall()

    return {row[0] for row in rows}


# 5. Retrieve database statistics
def get_database_statistics():

    with get_connection() as conn:

        documents = conn.execute("""
            SELECT COUNT(*) FROM documents
        """).fetchone()[0]

        journals = conn.execute("""
            SELECT COUNT(*) FROM documents
            WHERE document_type = 'Journal'
        """).fetchone()[0]

        articles = conn.execute("""
            SELECT COUNT(*) FROM documents
            WHERE document_type = 'Article'
        """).fetchone()[0]

        entities = conn.execute("""
            SELECT COUNT(*) FROM entities
        """).fetchone()[0]

        unique_entities = conn.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT
                    entity_text COLLATE NOCASE,
                    entity_type
                FROM entities
            )
        """).fetchone()[0]

    return {
        "documents": documents,
        "journals": journals,
        "articles": articles,
        "entities": entities,
        "unique_entities": unique_entities
    }


# 6. Retrieve entity distribution
def get_entity_distribution():

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT
                entity_type AS "Entity Type",
                COUNT(*) AS "Count"
            FROM entities
            GROUP BY entity_type
            ORDER BY COUNT(*) DESC
        """, conn)


# 7. Retrieve stored documents
def get_documents(limit=100):

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT
                document_id AS "Document ID",
                title AS "Title",
                document_type AS "Type",
                publisher AS "Publisher",
                country AS "Country"
            FROM documents
            ORDER BY document_id
            LIMIT ?
        """, conn, params=(limit,))


# 8. Retrieve stored entities
def get_entities(limit=100):

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT
                document_id AS "Document ID",
                entity_text AS "Entity",
                entity_type AS "Type",
                start_char AS "Start",
                end_char AS "End"
            FROM entities
            ORDER BY entity_id
            LIMIT ?
        """, conn, params=(limit,))


# 9. Retrieve individual document
def get_document(document_id):

    with get_connection() as conn:

        conn.row_factory = sqlite3.Row

        row = conn.execute("""
            SELECT *
            FROM documents
            WHERE document_id = ?
        """, (document_id,)).fetchone()

        return dict(row) if row else None


# 10. Retrieve entities for a document
def get_document_entities(document_id):

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT
                entity_text AS "Entity",
                entity_type AS "Type",
                start_char AS "Start",
                end_char AS "End"
            FROM entities
            WHERE document_id = ?
            ORDER BY start_char
        """, conn, params=(document_id,))

