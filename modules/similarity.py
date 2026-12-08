
import streamlit as st

from rapidfuzz import fuzz
from modules.database import get_connection


# Common academic abbreviations
ALIASES = {
    "ai": "Artificial Intelligence",
    "ml": "Machine Learning",
    "nlp": "Natural Language Processing",
    "uk": "United Kingdom",
    "usa": "United States",
    "us": "United States",
    "it": "Information Technology",
    "iot": "Internet of Things"
}


# Load semantic similarity model
@st.cache_resource
def load_semantic_model():

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )


# Retrieve available entities from the database
def get_candidate_entities(
    entity_type=None,
    document_type=None
):

    conditions = []
    params = []

    if entity_type:
        conditions.append("e.entity_type = ?")
        params.append(entity_type)

    if document_type:
        conditions.append("d.document_type = ?")
        params.append(document_type)

    where = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    with get_connection() as conn:

        rows = conn.execute(f"""
            SELECT
                MIN(e.entity_text),
                e.entity_type

            FROM entities e

            JOIN documents d
                ON e.document_id = d.document_id

            {where}

            GROUP BY
                e.entity_text COLLATE NOCASE,
                e.entity_type

            ORDER BY
                e.entity_text COLLATE NOCASE,
                e.entity_type
        """, params).fetchall()

    return rows


# Cache entity embeddings
@st.cache_data(
    show_spinner=False,
    max_entries=3
)
def encode_entities(entity_names):

    model = load_semantic_model()

    return model.encode(
        list(entity_names),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False
    )


# Find related entities
def suggest_entities(
    query,
    entity_type=None,
    document_type=None,
    top_k=5
):

    query = query.strip()

    if not query:
        return []

    candidates = get_candidate_entities(
        entity_type,
        document_type
    )

    if not candidates:
        return []

    # 1. Abbreviation expansion
    expanded_query = ALIASES.get(
        query.casefold(),
        query
    )

    if expanded_query != query:

        alias_matches = [
            {
                "Entity": name,
                "Type": label,
                "Method": "Abbreviation expansion"
            }
            for name, label in candidates
            if name.casefold() ==
            expanded_query.casefold()
        ]

        if alias_matches:
            return alias_matches[:top_k]

    # 2. Fuzzy matching
    fuzzy_results = []

    if len(expanded_query) >= 4:

        for name, label in candidates:

            score = fuzz.ratio(
                expanded_query.casefold(),
                name.casefold()
            )

            if score >= 88:

                fuzzy_results.append({
                    "Entity": name,
                    "Type": label,
                    "Method": "Spelling similarity",
                    "Score": round(score / 100, 3)
                })

    fuzzy_results.sort(
        key=lambda item: item["Score"],
        reverse=True
    )

    if fuzzy_results:
        return fuzzy_results[:top_k]

    # 3. Semantic similarity
    model = load_semantic_model()

    names = tuple(
        name for name, label in candidates
    )

    vectors = encode_entities(names)

    query_vector = model.encode(
        expanded_query,
        normalize_embeddings=True
    )

    # Cosine similarity of normalised vectors
    scores = vectors @ query_vector

    ranked_indices = scores.argsort()[::-1]

    semantic_results = []

    for i in ranked_indices[:top_k]:

        score = float(scores[i])

        if score < 0.42:
            continue

        name, label = candidates[i]

        semantic_results.append({
            "Entity": name,
            "Type": label,
            "Method": "Semantic similarity",
            "Score": round(score, 3)
        })

    return semantic_results
