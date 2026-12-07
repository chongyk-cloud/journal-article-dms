
import pandas as pd

from modules.database import get_connection

# User-friendly entity category names
ENTITY_NAMES = {
    "JOURNAL": "Academic Journal",
    "RESEARCH_FIELD": "Research Field",
    "ORG": "Organisation",
    "GPE": "Country or City",
    "PERSON": "Person",
    "DATE": "Date",
    "LOC": "Location",
    "NORP": "Nationality or Group",
    "FAC": "Facility",
    "EVENT": "Event",
    "WORK_OF_ART": "Publication or Work",
    "PRODUCT": "Product",
    "LANGUAGE": "Language",
    "LAW": "Law",
    "TIME": "Time",
    "MONEY": "Monetary Value",
    "PERCENT": "Percentage",
    "QUANTITY": "Quantity",
    "ORDINAL": "Ordinal Number",
    "CARDINAL": "Number"
}

# 1. Construct search conditions
def build_search_conditions(
    query,
    entity_type=None,
    document_type=None
):

    conditions = [
        "e.entity_text = ? COLLATE NOCASE"
    ]

    params = [query.strip()]

    if entity_type:

        conditions.append(
            "e.entity_type = ?"
        )

        params.append(entity_type)

    if document_type:

        conditions.append(
            "d.document_type = ?"
        )

        params.append(document_type)

    return " AND ".join(conditions), params

# 2. Count matching documents
def count_matching_documents(
    query,
    entity_type=None,
    document_type=None
):

    conditions, params = build_search_conditions(
        query,
        entity_type,
        document_type
    )

    with get_connection() as conn:

        result = conn.execute(f"""
            SELECT COUNT(DISTINCT d.document_id)

            FROM documents d

            INNER JOIN entities e
                ON d.document_id = e.document_id

            WHERE {conditions}
        """, params).fetchone()

    return result[0]

# 3. Search documents using recognised entities
def search_documents(
    query,
    entity_type=None,
    document_type=None,
    limit=10,
    offset=0
):

    if not query.strip():
        return pd.DataFrame()

    conditions, params = build_search_conditions(
        query,
        entity_type,
        document_type
    )

    with get_connection() as conn:

        results = pd.read_sql_query(f"""
            SELECT
                d.document_id AS "Document_ID",
                d.title AS "Title",
                d.document_type AS "Document Type",
                d.publisher AS "Publisher",
                d.country AS "Country",

                COUNT(e.entity_id) AS "Matches",

                GROUP_CONCAT(
                    DISTINCT e.entity_type
                ) AS "Entity Types"

            FROM documents d

            INNER JOIN entities e
                ON d.document_id = e.document_id

            WHERE {conditions}

            GROUP BY
                d.document_id,
                d.title,
                d.document_type,
                d.publisher,
                d.country

            ORDER BY
                COUNT(e.entity_id) DESC,
                d.title COLLATE NOCASE,
                d.document_id

            LIMIT ? OFFSET ?

        """, conn, params=(
            params + [limit, offset]
        ))

    return results

# 4. Retrieve matched entity positions
def get_matching_entities(
    document_id,
    query,
    entity_type=None
):

    sql = """
        SELECT
            entity_text AS "Entity",
            entity_type AS "Type",
            start_char AS "Start",
            end_char AS "End"

        FROM entities

        WHERE document_id = ?

        AND entity_text = ? COLLATE NOCASE
    """

    params = [
        document_id,
        query.strip()
    ]

    if entity_type:

        sql += " AND entity_type = ?"

        params.append(entity_type)

    sql += " ORDER BY start_char"

    with get_connection() as conn:

        return pd.read_sql_query(
            sql,
            conn,
            params=params
        )

# 5. Retrieve available entity categories
def get_search_entity_types():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT DISTINCT entity_type

            FROM entities

            ORDER BY entity_type
        """).fetchall()

    return [row[0] for row in rows]
