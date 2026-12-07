
import pandas as pd
from spacy.matcher import PhraseMatcher
from spacy.tokens import Span
from spacy.util import filter_spans


# Custom entity descriptions
ENTITY_DESCRIPTIONS = {
    "JOURNAL": "Academic journal or publication",
    "RESEARCH_FIELD": "Academic subject or research area",
    "ORG": "Organisation, university or publisher",
    "GPE": "Country, city or geographical region",
    "PERSON": "Person or researcher",
    "DATE": "Date or time period",
    "LOC": "Geographical location",
    "WORK_OF_ART": "Title of a creative work"
}


# Colours for entity highlighting
ENTITY_COLORS = {
    "JOURNAL": "#c4b5fd",
    "RESEARCH_FIELD": "#fde68a",
    "ORG": "#86efac",
    "GPE": "#93c5fd",
    "PERSON": "#f9a8d4",
    "DATE": "#fdba74",
    "LOC": "#67e8f9",
    "WORK_OF_ART": "#d1d5db"
}


# 1. Extract unique values from dataset
def get_unique_values(df, column):

    if column not in df.columns:
        return []

    values = df[column].dropna().astype(str)

    return sorted({
        value.strip()
        for value in values
        if len(value.strip()) >= 2
    })


# 2. Build academic entity dictionary
def build_entity_dictionary(df):

    dictionary = {
        "JOURNAL": get_unique_values(
            df, "Title"
        ),
        "ORG": get_unique_values(
            df, "Publisher"
        ),
        "GPE": get_unique_values(
            df, "Country"
        ),
        "RESEARCH_FIELD": get_unique_values(
            df, "Best Subject Area"
        )
    }

    # Extract individual academic categories
    categories = set(
        dictionary["RESEARCH_FIELD"]
    )

    for value in get_unique_values(
        df, "Best Categories"
    ):

        for category in value.split(","):

            category = category.strip()

            if len(category) >= 2:
                categories.add(category)

    dictionary["RESEARCH_FIELD"] = sorted(
        categories
    )

    return dictionary


# 3. Create rule-based academic matcher
def build_matcher(nlp, df):

    dictionary = build_entity_dictionary(df)

    matcher = PhraseMatcher(
        nlp.vocab,
        attr="LOWER"
    )

    for label, terms in dictionary.items():

        patterns = [
            nlp.make_doc(term)
            for term in terms
        ]

        if patterns:
            matcher.add(label, patterns)

    return matcher


# 4. Hybrid Named Entity Recognition
def recognize_entities(nlp, matcher, text):

    # Statistical NER
    doc = nlp(text)

    original_entities = list(doc.ents)

    # Rule-based NER
    matches = matcher(doc)

    rule_entities = []

    for match_id, start, end in matches:

        label = nlp.vocab.strings[match_id]

        span = Span(
            doc,
            start,
            end,
            label=label
        )

        rule_entities.append(span)

    # Resolve competing dictionary matches
    priority = {
        "JOURNAL": 4,
        "ORG": 3,
        "GPE": 2,
        "RESEARCH_FIELD": 1
    }

    rule_entities.sort(
        key=lambda ent: (
            -(ent.end - ent.start),
            -priority.get(ent.label_, 0),
            ent.start
        )
    )

    selected_rules = []
    occupied = set()

    for ent in rule_entities:

        positions = set(
            range(ent.start, ent.end)
        )

        if not positions.intersection(occupied):

            selected_rules.append(ent)
            occupied.update(positions)

    # Preserve non-overlapping statistical entities
    combined_entities = list(selected_rules)

    for ent in original_entities:

        positions = set(
            range(ent.start, ent.end)
        )

        if not positions.intersection(occupied):

            combined_entities.append(ent)

    doc.ents = filter_spans(combined_entities)

    return doc


# 5. Convert entities into structured records
def extract_entity_records(doc, document_id=None):

    records = []

    for ent in doc.ents:

        records.append({
            "Document_ID": document_id,
            "Entity": ent.text,
            "Type": ent.label_,
            "Description": ENTITY_DESCRIPTIONS.get(
                ent.label_,
                "Named entity"
            ),
            "Start": ent.start_char,
            "End": ent.end_char
        })

    return records


# 6. Generate entity dictionary statistics
def get_dictionary_statistics(df):

    dictionary = build_entity_dictionary(df)

    return pd.DataFrame([
        {
            "Entity Type": label,
            "Dictionary Entries": len(terms)
        }
        for label, terms in dictionary.items()
    ])

