
import pandas as pd
import re
import ast
import unicodedata


# 1. Text normalisation
def clean_text(value):

    if pd.isna(value):
        return ""

    text = str(value)

    # Unicode normalisation
    text = unicodedata.normalize("NFKC", text)

    # Remove unnecessary whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# 2. Convert category lists into readable text
def clean_categories(value):

    if pd.isna(value):
        return ""

    text = str(value)

    try:
        categories = ast.literal_eval(text)

        if isinstance(categories, list):
            return ", ".join(
                clean_text(item)
                for item in categories
            )

    except (ValueError, SyntaxError):
        pass

    return clean_text(text)


# 3. Construct NLP-readable documents
def construct_document(row):

    sentences = []

    title = row["Title"]
    publisher = row["Publisher"]
    country = row["Country"]
    subject = row["Best Subject Area"]
    categories = row["Best Categories"]

    sentences.append(
        f"The academic journal {title}."
    )

    if publisher:
        sentences.append(
            f"It is published by {publisher}."
        )

    if country:
        sentences.append(
            f"The journal is based in {country}."
        )

    if subject:
        sentences.append(
            f"Its main research field is {subject}."
        )

    if categories:
        sentences.append(
            f"It covers the following topics: {categories}."
        )

    return " ".join(sentences)


# 4. Main preprocessing pipeline
def preprocess_data(raw_df):

    df = raw_df.copy()

    # Validate required columns
    required_columns = [
        "Title",
        "Publisher",
        "Country",
        "Best Subject Area",
        "Best Categories"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    original_rows = len(df)

    # Record missing values before cleaning
    missing_before = df.isna().sum()

    # Remove exact duplicate records
    df = df.drop_duplicates().copy()

    duplicates_removed = original_rows - len(df)

    # Normalise text columns
    text_columns = [
        "Title",
        "Publisher",
        "Country",
        "Best Subject Area",
        "Best Quartile",
        "ISO Language Code"
    ]

    for column in text_columns:

        if column in df.columns:
            df[column] = df[column].apply(clean_text)

    # Clean category column
    df["Best Categories"] = df[
        "Best Categories"
    ].apply(clean_categories)

    # Remove records with empty titles
    invalid_titles = (df["Title"] == "").sum()

    df = df[df["Title"] != ""].copy()

    # Convert numerical columns
    numeric_columns = [
        "SJR-index",
        "CiteScore",
        "H-index",
        "Rank",
        "Total Docs.",
        "Total Cites 3y"
    ]

    for column in numeric_columns:

        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    df = df.reset_index(drop=True)

    # Generate document identifiers
    df["Document_ID"] = [
        f"JRN-{i + 1:05d}"
        for i in range(len(df))
    ]

    # Construct documents for NLP
    df["Document_Text"] = df.apply(
        construct_document,
        axis=1
    )

    # Count words in each document
    df["Word_Count"] = df[
        "Document_Text"
    ].str.split().str.len()

    # Generate preprocessing statistics
    statistics = {
        "original_rows": original_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "invalid_titles_removed": int(invalid_titles),
        "total_missing_values": int(missing_before.sum()),
        "missing_by_column": missing_before[
            missing_before > 0
        ].to_dict(),
        "average_word_count": round(
            df["Word_Count"].mean(), 2
        )
    }

    return df, statistics
