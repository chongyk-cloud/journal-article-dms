
from modules.ner import (
    recognize_entities,
    extract_entity_records
)

from modules.database import (
    save_document,
    get_indexed_document_ids
)


# Index journals in batches
def index_journals(
    df,
    nlp,
    matcher,
    batch_size=100,
    progress_callback=None
):

    indexed_ids = get_indexed_document_ids()

    # Select documents that are not indexed
    pending = df[
        ~df["Document_ID"].isin(indexed_ids)
    ].head(batch_size)

    total = len(pending)

    processed = 0
    entity_count = 0

    errors = []

    for _, row in pending.iterrows():

        try:

            document_id = row["Document_ID"]

            # Perform Hybrid NER
            doc = recognize_entities(
                nlp,
                matcher,
                row["Document_Text"]
            )

            # Extract structured entity records
            entities = extract_entity_records(
                doc,
                document_id
            )

            # Construct database document
            document = {
                "Document_ID": document_id,
                "Title": row["Title"],
                "Document_Type": "Journal",
                "Document_Text": row[
                    "Document_Text"
                ],
                "Publisher": row["Publisher"],
                "Country": row["Country"]
            }

            # Store document and entities
            save_document(document, entities)

            processed += 1
            entity_count += len(entities)

        except Exception as error:

            errors.append({
                "Document_ID": row["Document_ID"],
                "Error": str(error)
            })

        if progress_callback:

            progress_callback(
                processed + len(errors),
                total
            )

    return {
        "processed": processed,
        "entities": entity_count,
        "failed": len(errors),
        "errors": errors
    }
