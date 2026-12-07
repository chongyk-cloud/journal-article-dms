
from pathlib import Path
import streamlit as st
import pandas as pd
import spacy
from spacy import displacy
from modules.preprocessing import preprocess_data
from modules.ner import (
    build_matcher,
    recognize_entities,
    extract_entity_records,
    get_dictionary_statistics,
    ENTITY_COLORS
)

# Page configuration
st.set_page_config(
    page_title="Journal and Article DMS",
    page_icon="📚",
    layout="wide"
)


@st.cache_data
def load_data():

    path = Path(__file__).parent / "data" / "journal.csv"

    raw_df = pd.read_csv(
        path,
        low_memory=False
    )

    cleaned_df, statistics = preprocess_data(raw_df)

    return raw_df, cleaned_df, statistics

# Load NLP model
@st.cache_resource
def load_model():
    return spacy.load("en_core_web_sm")

raw_df, df, preprocessing_stats = load_data()
nlp = load_model()


@st.cache_resource
def load_academic_matcher(_nlp, dataset):

    return build_matcher(_nlp, dataset)


academic_matcher = load_academic_matcher(
    nlp,
    df
)

# Sidebar navigation
st.sidebar.title("📚 Journal and Article DMS")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Journal Library",
        "Data Preprocessing",
        "Named Entity Recognition"
    ]
)

# Dashboard
if page == "Dashboard":
    st.title("Journal and Article DMS")
    st.caption("NLP-based Academic Document Management System")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Journals", f"{len(df):,}")
    col2.metric("Countries", df["Country"].nunique())
    col3.metric("Publishers", df["Publisher"].nunique())

    st.subheader("About the System")

    st.write(
        "An intelligent document management system "
        "that uses Natural Language Processing to "
        "manage, search and retrieve academic documents."
    )

    st.subheader("Top 10 Countries by Journal Count")

    st.bar_chart(
        df["Country"].value_counts().head(10)
    )


# Journal Library
elif page == "Journal Library":

    st.title("Journal Library")

    st.caption(
        "Browse, search and inspect academic journals."
    )

    # ==============================
    # 1. Journal Search
    # ==============================

    st.subheader("Search Journals")

    query = st.text_input(
        "Search journal title",
        placeholder="Enter a journal title..."
    )

    results = df[
        df["Title"].str.contains(
            query,
            case=False,
            na=False,
            regex=False
        )
    ]

    # ==============================
    # 2. Journal Filters
    # ==============================

    col1, col2 = st.columns(2)

    with col1:

        countries = ["All Countries"] + sorted(
            df.loc[
                df["Country"] != "",
                "Country"
            ].unique().tolist()
        )

        selected_country = st.selectbox(
            "Country",
            countries
        )

    with col2:

        quartiles = ["All Quartiles"] + sorted(
            df.loc[
                df["Best Quartile"] != "",
                "Best Quartile"
            ].unique().tolist()
        )

        selected_quartile = st.selectbox(
            "Journal Quartile",
            quartiles
        )

    if selected_country != "All Countries":

        results = results[
            results["Country"] == selected_country
        ]

    if selected_quartile != "All Quartiles":

        results = results[
            results["Best Quartile"] == selected_quartile
        ]

    # ==============================
    # 3. Display Journal Records
    # ==============================

    st.write(f"Found {len(results):,} journals")

    st.dataframe(
        results[
            [
                "Document_ID",
                "Title",
                "Country",
                "Publisher",
                "Best Quartile",
                "SJR-index",
                "CiteScore",
                "H-index"
            ]
        ],
        hide_index=True
    )

    if results.empty:

        st.warning(
            "No journals match your search criteria."
        )

    else:

        st.divider()

        # ==============================
        # 4. Document Viewer
        # ==============================

        st.subheader("Journal Document Viewer")

        selected_index = st.selectbox(
            "Select a journal to view",
            options=results.index.tolist(),
            format_func=lambda i: (
                f"{df.loc[i, 'Title']} "
                f"({df.loc[i, 'Document_ID']})"
            )
        )

        selected = df.loc[selected_index]

        st.markdown(
            f"### {selected['Title']}"
        )

        st.caption(
            f"Document ID: {selected['Document_ID']}"
        )

        tab1, tab2, tab3 = st.tabs(
            [
                "Metadata",
                "Document Text",
                "Named Entities"
            ]
        )

        # ==============================
        # 5. Metadata Tab
        # ==============================

        with tab1:

            st.subheader("Journal Information")

            metadata = {
                "Title": selected["Title"],
                "Publisher": selected["Publisher"],
                "Country": selected["Country"],
                "Research Field": selected[
                    "Best Subject Area"
                ],
                "Categories": selected[
                    "Best Categories"
                ],
                "Language": selected[
                    "ISO Language Code"
                ],
                "Coverage": selected["Coverage"],
                "Quartile": selected["Best Quartile"]
            }

            for label, value in metadata.items():

                if pd.isna(value) or value == "":
                    value = "Not available"

                st.write(f"**{label}:** {value}")

            st.divider()

            st.subheader("Journal Metrics")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "SJR Index",
                selected["SJR-index"]
                if pd.notna(selected["SJR-index"])
                else "N/A"
            )

            metric2.metric(
                "CiteScore",
                selected["CiteScore"]
                if pd.notna(selected["CiteScore"])
                else "N/A"
            )

            metric3.metric(
                "H-index",
                selected["H-index"]
                if pd.notna(selected["H-index"])
                else "N/A"
            )

        # ==============================
        # 6. Document Text Tab
        # ==============================

        with tab2:

            st.subheader("Generated Document Text")

            st.caption(
                "This document is automatically constructed "
                "from cleaned journal metadata."
            )

            st.write(selected["Document_Text"])

            st.divider()

            col1, col2 = st.columns(2)

            col1.metric(
                "Word Count",
                selected["Word_Count"]
            )

            col2.metric(
                "Character Count",
                len(selected["Document_Text"])
            )

            st.download_button(
                label="Download Document",
                data=selected["Document_Text"].encode(
                    "utf-8"
                ),
                file_name=(
                    f"{selected['Document_ID']}.txt"
                ),
                mime="text/plain"
            )

        # ==============================
        # 7. Named Entities Tab
        # ==============================

        with tab3:

            st.subheader("Named Entity Recognition")

            st.caption(
                "Automatically extracted entities using "
                "hybrid statistical and rule-based NER.")

            doc = recognize_entities(
    nlp,
    academic_matcher,
    selected["Document_Text"]
)

            entities = extract_entity_records(
    doc,
    selected["Document_ID"]
)

            col1, col2 = st.columns(2)

            col1.metric(
                "Detected Entities",
                len(entities)
            )

            col2.metric(
                "Entity Types",
                len(set(
                    ent.label_
                    for ent in doc.ents
                ))
            )

            st.subheader("Highlighted Document")

            html = displacy.render(
            doc,
            style="ent",
            options={"colors": ENTITY_COLORS})

            st.components.v1.html(
                html,
                height=300,
                scrolling=True
            )

            st.subheader("Extracted Entities")

            if entities:

                st.dataframe(
                    pd.DataFrame(entities),
                    hide_index=True
                )

            else:

                st.info(
                    "No named entities were detected."
                )



# Named Entity Recognition
elif page == "Named Entity Recognition":

    st.title("Named Entity Recognition")

    st.caption(
        "Academic entity extraction using statistical "
        "and rule-based NLP techniques."
    )

    # ==============================
    # 1. Academic Dictionary
    # ==============================

    st.subheader("Academic Entity Dictionary")

    dictionary_stats = get_dictionary_statistics(df)

    st.dataframe(
        dictionary_stats,
        hide_index=True
    )

    st.metric(
        "Total Dictionary Entries",
        f"{dictionary_stats['Dictionary Entries'].sum():,}"
    )

    st.divider()

    # ==============================
    # 2. Select Input Source
    # ==============================

    st.subheader("Document Input")

    source = st.radio(
        "Input source",
        [
            "Enter Text",
            "Select Journal"
        ],
        horizontal=True
    )

    if source == "Enter Text":

        text = st.text_area(
            "Enter academic text",
            height=200,
            placeholder=(
                "Paste a research abstract or "
                "academic document here..."
            )
        )

    else:

        selected_index = st.selectbox(
            "Select journal",
            options=df.index.tolist(),
            format_func=lambda i: (
                df.loc[i, "Title"]
            )
        )

        text = df.loc[
            selected_index,
            "Document_Text"
        ]

        st.write(text)

    # ==============================
    # 3. Select Recognition Method
    # ==============================

    method = st.radio(
        "NER method",
        [
            "Hybrid Academic NER",
            "Baseline spaCy NER",
            "Compare Both"
        ],
        horizontal=True
    )

    # ==============================
    # 4. Perform NER
    # ==============================

    if st.button(
        "Analyse Document",
        type="primary"
    ):

        if not text.strip():

            st.warning(
                "Please enter or select a document."
            )

        else:

            if method == "Hybrid Academic NER":

                documents = {
                    "Hybrid Academic NER":
                        recognize_entities(
                            nlp,
                            academic_matcher,
                            text
                        )
                }

            elif method == "Baseline spaCy NER":

                documents = {
                    "Baseline spaCy NER":
                        nlp(text)
                }

            else:

                documents = {
                    "Baseline spaCy NER":
                        nlp(text),

                    "Hybrid Academic NER":
                        recognize_entities(
                            nlp,
                            academic_matcher,
                            text
                        )
                }

            # ==============================
            # 5. Display Results
            # ==============================

            result_tabs = st.tabs(
                list(documents.keys())
            )

            for tab, (name, doc) in zip(
                result_tabs,
                documents.items()
            ):

                with tab:

                    records = extract_entity_records(
                        doc
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Detected Entities",
                        len(records)
                    )

                    col2.metric(
                        "Entity Types",
                        len({
                            ent.label_
                            for ent in doc.ents
                        })
                    )

                    st.subheader(
                        "Highlighted Document"
                    )

                    html = displacy.render(
                        doc,
                        style="ent",
                        options={
                            "colors": ENTITY_COLORS
                        }
                    )

                    st.components.v1.html(
                        html,
                        height=300,
                        scrolling=True
                    )

                    st.subheader(
                        "Extracted Entities"
                    )

                    if records:

                        entity_df = pd.DataFrame(
                            records
                        ).drop(
                            columns=["Document_ID"]
                        )

                        st.dataframe(
                            entity_df,
                            hide_index=True
                        )

                        st.subheader(
                            "Entity Distribution"
                        )

                        st.bar_chart(
                            entity_df["Type"]
                            .value_counts()
                        )

                        st.download_button(
                            "Download Extracted Entities",
                            data=entity_df.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="entities.csv",
                            mime="text/csv",
                            key=f"download_{name}"
                        )

                    else:

                        st.info(
                            "No named entities detected."
                        )

            # ==============================
            # 6. Model Comparison
            # ==============================

            if method == "Compare Both":

                st.divider()

                st.subheader(
                    "NER Method Comparison"
                )

                comparison = []

                for name, doc in documents.items():

                    comparison.append({
                        "Method": name,
                        "Total Entities": len(doc.ents),
                        "Unique Entity Types": len({
                            ent.label_
                            for ent in doc.ents
                        }),
                        "Journal Entities": sum(
                            ent.label_ == "JOURNAL"
                            for ent in doc.ents
                        ),
                        "Research Field Entities": sum(
                            ent.label_ == "RESEARCH_FIELD"
                            for ent in doc.ents
                        )
                    })

                st.dataframe(
                    pd.DataFrame(comparison),
                    hide_index=True
                )

                st.info(
                    "Entity counts compare model "
                    "coverage, not recognition accuracy. "
                    "Accuracy requires manually labelled "
                    "ground-truth entities."
                )

# Data Preprocessing Page
elif page == "Data Preprocessing":

    st.title("Data Preprocessing")

    st.caption(
        "Data cleaning and preparation for "
        "Named Entity Recognition."
    )

    stats = preprocessing_stats

    # Preprocessing overview
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Original Records",
        f"{stats['original_rows']:,}"
    )

    col2.metric(
        "Cleaned Records",
        f"{stats['cleaned_rows']:,}"
    )

    col3.metric(
        "Duplicates Removed",
        stats["duplicates_removed"]
    )

    col4.metric(
        "Missing Titles Removed",
        stats["invalid_titles_removed"]
    )

    st.divider()

    # Missing value analysis
    st.subheader("Missing Value Analysis")

    missing_df = pd.DataFrame(
        list(stats["missing_by_column"].items()),
        columns=["Column", "Missing Values"]
    )

    missing_df["Percentage (%)"] = (
        missing_df["Missing Values"]
        / stats["original_rows"] * 100
    ).round(2)

    st.dataframe(
        missing_df,
        hide_index=True
    )

    st.bar_chart(
        missing_df.set_index("Column")[
            "Missing Values"
        ]
    )

    st.info(
        "Missing text fields are excluded from "
        "constructed documents. Missing numerical "
        "values are retained rather than fabricated."
    )

    st.divider()

    # Data comparison
    st.subheader("Before and After Preprocessing")

    tab1, tab2 = st.tabs(
        ["Raw Dataset", "Cleaned Dataset"]
    )

    preview_columns = [
        "Title",
        "Publisher",
        "Country",
        "Best Categories",
        "CiteScore"
    ]

    with tab1:

        st.dataframe(
            raw_df[preview_columns].head(50),
            hide_index=True
        )

    with tab2:

        st.dataframe(
            df[
                ["Document_ID"] + preview_columns
            ].head(50),
            hide_index=True
        )

    st.divider()

  

    # Processed dataset export
    st.subheader("Export Processed Dataset")

    st.download_button(
        label="Download Cleaned Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="journal_cleaned.csv",
        mime="text/csv"
    )

    

