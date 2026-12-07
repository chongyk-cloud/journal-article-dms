
import hashlib
import re
import unicodedata
from pathlib import Path

import fitz

from modules.database import (
    get_connection,
    get_document,
    save_document
)

from modules.ner import (
    recognize_entities,
    extract_entity_records
)


MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_TEXT_LENGTH = 100_000
MAX_PAGES = 100


# 1. Extract text from PDF or TXT
def extract_text(filename, file_data):

    extension = Path(filename).suffix.lower()

    if not file_data:
        raise ValueError("The uploaded file is empty.")

    if len(file_data) > MAX_FILE_SIZE:
        raise ValueError("Maximum file size is 20 MB.")

    if extension == ".pdf":

        with fitz.open(
            stream=file_data,
            filetype="pdf"
        ) as pdf:

            if pdf.needs_pass:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            if len(pdf) > MAX_PAGES:
                raise ValueError(
                    "Maximum PDF length is 100 pages."
                )

            text = "\n\n".join(
                page.get_text("text", sort=True)
                for page in pdf
            )

    elif extension == ".txt":

        try:
            text = file_data.decode("utf-8-sig")

        except UnicodeDecodeError:
            raise ValueError(
                "Please save your TXT file using UTF-8 encoding."
            )

    else:

        raise ValueError(
            "Only PDF and TXT files are supported."
        )

    return text


# 2. Preprocess extracted article text
def clean_article_text(text):

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalise horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Preserve paragraph structure
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# 3. Process and store uploaded article
def add_article(filename, file_data, title, nlp, matcher):

    # Prevent duplicate file uploads
    file_hash = hashlib.sha256(file_data).hexdigest()

    document_id = f"ART-{file_hash}"

    existing = get_document(document_id)

    if existing:
        return document_id, False

    # Extract and preprocess text
    text = extract_text(filename, file_data)

    text = clean_article_text(text)

    if not text:
        raise ValueError(
            "No readable text was found. "
            "Scanned PDFs may require OCR."
        )

    if len(text) > min(MAX_TEXT_LENGTH, nlp.max_length):
        raise ValueError(
            "The document is too long. "
            "Please upload a shorter article."
        )

    # Automatically perform Hybrid NER
    doc = recognize_entities(
        nlp,
        matcher,
        text
    )

    entities = extract_entity_records(
        doc,
        document_id
    )

    # Generate article title
    article_title = title.strip()

    if not article_title:
        article_title = Path(filename).stem

    document = {
        "Document_ID": document_id,
        "Title": article_title,
        "Document_Type": "Article",
        "Document_Text": text,
        "Publisher": "",
        "Country": ""
    }

    mime_type = (
        "application/pdf"
        if Path(filename).suffix.lower() == ".pdf"
        else "text/plain"
    )

    source_file = {
        "file_name": filename,
        "mime_type": mime_type,
        "file_data": file_data
    }

    # Store article, entities and original file
    save_document(
        document,
        entities,
        source_file=source_file
    )

    return document_id, True


# 4. Retrieve article collection
def list_articles(query=""):

    with get_connection() as conn:

        import sqlite3

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                d.document_id,
                d.title,
                d.created_at,
                f.file_name,
                f.mime_type

            FROM documents d

            LEFT JOIN article_files f
                ON d.document_id = f.document_id

            WHERE d.document_type = 'Article'

            ORDER BY
                d.created_at DESC,
                d.document_id DESC
        """).fetchall()

    articles = [dict(row) for row in rows]

    query = query.strip().casefold()

    return [
        article
        for article in articles
        if query in article["title"].casefold()
        or query in (
            article["file_name"] or ""
        ).casefold()
    ]


# 5. Retrieve original uploaded file
def get_original_file(document_id):

    with get_connection() as conn:

        import sqlite3

        conn.row_factory = sqlite3.Row

        row = conn.execute("""
            SELECT
                file_name,
                mime_type,
                file_data

            FROM article_files

            WHERE document_id = ?
        """, (document_id,)).fetchone()

    return dict(row) if row else None


# 6. Rename an article
def rename_article(document_id, new_title):

    new_title = new_title.strip()

    if not new_title:
        raise ValueError("Article title cannot be empty.")

    with get_connection() as conn:

        conn.execute("""
            UPDATE documents

            SET title = ?

            WHERE document_id = ?
                AND document_type = 'Article'
        """, (
            new_title,
            document_id
        ))


# 7. Delete an article
def delete_article(document_id):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM documents

            WHERE document_id = ?
                AND document_type = 'Article'
        """, (document_id,))
