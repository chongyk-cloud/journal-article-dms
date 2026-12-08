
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

from modules.database import (
    init_database,
    get_database_statistics,
    get_entity_distribution,
    get_documents,
    get_entities,
    get_indexed_document_ids
)

from modules.indexing import index_journals

from modules.articles import (
    add_article,
    list_articles,
    get_original_file,
    rename_article,
    delete_article
)

from modules.database import (
    get_document,
    get_document_entities
)

from modules.highlighting import highlight_document

from modules.search import (
    search_documents,
    count_matching_documents,
    get_matching_entities,
    get_search_entity_types,
    ENTITY_NAMES
)

from modules.similarity import suggest_entities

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
init_database()

# Sidebar navigation
st.sidebar.title("📚 Journal and Article DMS")

navigation = [
    "Home",
    "Journal Library",
    "My Articles",
    "Intelligent Search"
]

with st.sidebar.expander("Developer Tools"):

    show_developer_tools = st.checkbox(
        "Show technical pages",
        value=False
    )

if show_developer_tools:

    navigation.extend([
        "Data Preprocessing",
        "Named Entity Recognition",
        "Database Management"
    ])

page = st.sidebar.radio(
    "Navigation",
    navigation
)

# Dashboard
if page == "Home":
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

# Database Management
elif page == "Database Management":

    st.title("Database Management")

    st.caption(
        "Index academic documents and manage "
        "recognised entities in the SQLite database."
    )

    # ==============================
    # 1. Database Overview
    # ==============================

    stats = get_database_statistics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Stored Documents",
        f"{stats['documents']:,}"
    )

    col2.metric(
        "Indexed Journals",
        f"{stats['journals']:,}"
    )

    col3.metric(
        "Stored Articles",
        f"{stats['articles']:,}"
    )

    col4.metric(
        "Extracted Entities",
        f"{stats['entities']:,}"
    )

    st.metric(
        "Unique Entities",
        f"{stats['unique_entities']:,}"
    )

    st.divider()

    # ==============================
    # 2. Indexing Progress
    # ==============================

    st.subheader("Journal Indexing Progress")

    indexed_ids = get_indexed_document_ids()

    total_journals = len(df)

    indexed_journals = int(
        df["Document_ID"].isin(indexed_ids).sum()
    )

    remaining = total_journals - indexed_journals

    percentage = (
        indexed_journals / total_journals
        if total_journals else 0
    )

    st.progress(
        percentage,
        text=(
            f"{indexed_journals:,} / "
            f"{total_journals:,} journals indexed "
            f"({percentage:.2%})"
        )
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Remaining Journals",
        f"{remaining:,}"
    )

    col2.metric(
        "Completion",
        f"{percentage:.2%}"
    )

    st.divider()

    # ==============================
    # 3. Batch Entity Indexing
    # ==============================

    st.subheader("Batch Entity Indexing")

    st.write(
        "Perform Hybrid Academic NER on "
        "unprocessed journals and store "
        "their entities in the database."
    )

    batch_size = st.selectbox(
        "Number of journals to process",
        [10, 50, 100, 500, 1000, 5000, "All Remaining"]
    )

    if batch_size == "All Remaining":

        batch_size = remaining

    if st.button(
        "Start Indexing",
        type="primary",
        disabled=(remaining == 0)
    ):

        progress = st.progress(0.0)

        status = st.empty()

        def update_progress(current, total):

            if total:

                progress.progress(
                    current / total
                )

                status.write(
                    f"Processing {current:,} "
                    f"of {total:,} journals..."
                )

        with st.spinner("Indexing documents..."):

            result = index_journals(
                df,
                nlp,
                academic_matcher,
                batch_size=batch_size,
                progress_callback=update_progress
            )

        st.session_state["indexing_result"] = result

        st.rerun()

    # Display latest indexing result
    if "indexing_result" in st.session_state:

        result = st.session_state[
            "indexing_result"
        ]

        st.success(
            f"Indexed {result['processed']:,} journals "
            f"and extracted "
            f"{result['entities']:,} entities."
        )

        if result["failed"]:

            st.warning(
                f"{result['failed']} documents failed."
            )

            st.dataframe(
                pd.DataFrame(result["errors"]),
                hide_index=True
            )

    if remaining == 0:

        st.success(
            "All journals have been indexed."
        )

    st.divider()

    # ==============================
    # 4. Entity Distribution
    # ==============================

    st.subheader("Stored Entity Distribution")

    distribution = get_entity_distribution()

    if not distribution.empty:

        st.bar_chart(
            distribution.set_index(
                "Entity Type"
            )["Count"]
        )

        st.dataframe(
            distribution,
            hide_index=True
        )

    else:

        st.info(
            "Start indexing to generate "
            "entity statistics."
        )

    st.divider()

    # ==============================
    # 5. Database Preview
    # ==============================

    st.subheader("Database Preview")

    limit = st.selectbox(
        "Preview records",
        [10, 50, 100, 500],
        index=1
    )

    tab1, tab2 = st.tabs(
        [
            "Documents Table",
            "Entities Table"
        ]
    )

    with tab1:

        documents_df = get_documents(limit)

        st.dataframe(
            documents_df,
            hide_index=True
        )

    with tab2:

        entities_df = get_entities(limit)

        st.dataframe(
            entities_df,
            hide_index=True
        )

    st.caption(
        "This database preview shows a limited "
        "number of stored records."
    )

# My Articles
elif page == "My Articles":

    st.title("My Articles")

    st.caption(
        "Upload, organise and explore "
        "your academic document collection."
    )

    # Display messages after an update
    if "article_notice" in st.session_state:

        st.success(
            st.session_state.pop("article_notice")
        )

    # ==============================
    # 1. Article Upload
    # ==============================

    with st.expander(
        "➕ Upload a Research Article",
        expanded=True
    ):

        with st.form(
            "upload_article",
            clear_on_submit=True
        ):

            uploaded_file = st.file_uploader(
                "Choose a document",
                type=["pdf", "txt"],
                help="Maximum file size: 20 MB"
            )

            article_title = st.text_input(
                "Article title (optional)",
                placeholder=(
                    "Leave empty to use the filename"
                )
            )

            submitted = st.form_submit_button(
                "Add to Library",
                type="primary"
            )

        if submitted:

            if uploaded_file is None:

                st.warning(
                    "Please select a document."
                )

            else:

                try:

                    with st.spinner(
                        "Preparing your article..."
                    ):

                        document_id, created = add_article(
                            filename=uploaded_file.name,
                            file_data=uploaded_file.getvalue(),
                            title=article_title,
                            nlp=nlp,
                            matcher=academic_matcher
                        )

                    if created:

                        st.success(
                            "Article added successfully."
                        )

                    else:

                        st.info(
                            "This article already exists "
                            "in your library."
                        )

                except ValueError as error:

                    st.warning(str(error))

                except Exception as error:

                    st.error(
                        "Unable to process the document. "
                        "Please check that the file is valid."
                    )

                    print("Article upload error:", error)

    st.divider()

    # ==============================
    # 2. Article Collection
    # ==============================

    st.subheader("Article Collection")

    all_articles = list_articles()

    st.metric(
        "Stored Articles",
        len(all_articles)
    )

    search_query = st.text_input(
        "Search your articles",
        placeholder="Enter article title or filename..."
    )

    articles = list_articles(search_query)

    st.caption(
        f"{len(articles)} matching articles"
    )

    if not articles:

        if search_query:

            st.info(
                "No articles match your search."
            )

        else:

            st.info(
                "Your article collection is empty. "
                "Upload your first research article above."
            )

    else:

        # Map document IDs to article records
        article_map = {
            article["document_id"]: article
            for article in articles
        }

        selected_id = st.selectbox(
            "Select an article",
            options=list(article_map.keys()),
            format_func=lambda article_id: (
                article_map[article_id]["title"]
                + " — "
                + (
                    article_map[article_id]["file_name"]
                    or "Article"
                )
            )
        )

        article = get_document(selected_id)

        if article is None:

            st.warning(
                "This article is no longer available."
            )

            st.stop()

        stored_entities = get_document_entities(
            selected_id
        )

        original_file = get_original_file(
            selected_id
        )

        st.divider()

        # ==============================
        # 3. Article Viewer
        # ==============================

        st.subheader(article["title"])

        st.caption(
            f"Added: {article['created_at']} (UTC)"
        )

        tab1, tab2, tab3 = st.tabs([
            "Document",
            "Key Entities",
            "Details"
        ])

        # ==============================
        # 4. Document Tab
        # ==============================

        with tab1:

            show_highlights = st.checkbox(
                "Highlight key entities",
                value=True
            )

            entity_records = (
                stored_entities.to_dict("records")
                if show_highlights
                else []
            )

            highlighted_html = highlight_document(
                article["content"],
                entity_records
            )

            st.components.v1.html(
                highlighted_html,
                height=650,
                scrolling=True
            )

            col1, col2 = st.columns(2)

            with col1:

                if original_file:

                    st.download_button(
                        label="Download Original File",
                        data=original_file["file_data"],
                        file_name=original_file["file_name"],
                        mime=original_file["mime_type"]
                    )

            with col2:

                st.download_button(
                    label="Download Extracted Text",
                    data=article["content"].encode("utf-8"),
                    file_name=(
                        f"{article['title']}.txt"
                    ),
                    mime="text/plain"
                )

        # ==============================
        # 5. Key Entities Tab
        # ==============================

        with tab2:

            st.subheader("Key Entities")

            st.caption(
                "Important information automatically "
                "identified in this article."
            )

            if stored_entities.empty:

                st.info(
                    "No named entities were identified."
                )

            else:

                # Combine repeated entities
                entity_summary = (
                    stored_entities
                    .groupby(
                        ["Entity", "Type"],
                        sort=False
                    )
                    .size()
                    .reset_index(
                        name="Occurrences"
                    )
                    .sort_values(
                        "Occurrences",
                        ascending=False
                    )
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Unique Entities",
                    len(entity_summary)
                )

                col2.metric(
                    "Entity Categories",
                    entity_summary["Type"].nunique()
                )

                entity_types = [
                    "All Categories"
                ] + sorted(
                    entity_summary["Type"]
                    .unique()
                    .tolist()
                )

                selected_type = st.selectbox(
                    "Filter entities",
                    entity_types
                )

                if selected_type != "All Categories":

                    entity_summary = entity_summary[
                        entity_summary["Type"]
                        == selected_type
                    ]

                st.dataframe(
                    entity_summary,
                    hide_index=True,
                    use_container_width=True
                )

                st.download_button(
                    "Export Key Entities",
                    data=entity_summary.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="article_entities.csv",
                    mime="text/csv"
                )

        # ==============================
        # 6. Details Tab
        # ==============================

        with tab3:

            st.write(
                "**Article Title:**",
                article["title"]
            )

            st.write(
                "**Document Type:** Research Article"
            )

            if original_file:

                st.write(
                    "**Original Filename:**",
                    original_file["file_name"]
                )

                st.write(
                    "**File Size:**",
                    f"{len(original_file['file_data']) / 1024:.1f} KB"
                )

            st.write(
                "**Word Count:**",
                f"{len(article['content'].split()):,}"
            )

            st.write(
                "**Date Added:**",
                f"{article['created_at']} (UTC)"
            )

            st.divider()

            # Rename article
            with st.form(
                f"rename_{selected_id}"
            ):

                new_title = st.text_input(
                    "Edit article title",
                    value=article["title"]
                )

                rename_submitted = st.form_submit_button(
                    "Save Changes"
                )

            if rename_submitted:

                try:

                    rename_article(
                        selected_id,
                        new_title
                    )

                    st.session_state["article_notice"] = (
                        "Article title updated."
                    )

                    st.rerun()

                except ValueError as error:

                    st.warning(str(error))

            st.divider()

            # Delete article
            with st.expander("Delete Article"):

                st.warning(
                    "Deleting this article will also "
                    "remove its stored file and entities."
                )

                confirm_delete = st.checkbox(
                    "I understand and want to delete this article",
                    key=f"confirm_{selected_id}"
                )

                if st.button(
                    "Delete Article",
                    disabled=not confirm_delete,
                    key=f"delete_{selected_id}"
                ):

                    delete_article(selected_id)

                    st.session_state["article_notice"] = (
                        "Article deleted successfully."
                    )

                    st.rerun()

# Intelligent Search
elif page == "Intelligent Search":

    st.title("Intelligent Search")
    
    # Automatically prepare the journal search index
    indexed_ids = get_indexed_document_ids()

    remaining = int(
        (~df["Document_ID"].isin(indexed_ids)).sum()
    )

    if remaining > 0:

        progress = st.progress(
            0.0,
            text="Preparing academic search library..."
        )

        def update_search_progress(current, total):

            if total > 0:

                progress.progress(
                    current / total,
                    text=(
                        f"Preparing academic library: "
                        f"{current:,} / {total:,}"
                    )
                )

        result = index_journals(
            df,
            nlp,
            academic_matcher,
            batch_size=remaining,
            progress_callback=update_search_progress
        )

        progress.empty()

        if result["failed"] > 0:

            st.warning(
                "Some journals could not be prepared. "
                "Search coverage may be incomplete."
            )
```

No changes are required in:

- `database.py`
- `indexing.py`
- `search.py`
- `similarity.py`
- `requirements.txt`

This is a straightforward automatic indexing solution using the functions we have already implemented.

## 3. How the system will behave afterwards

<box border radius="lg" padding={3} gap={2}>
  <box background="surface-secondary" radius="md" padding={3} align="center">
    **User opens Intelligent Search**
  </box>
  <box align="center"><icon name="arrow-down" color="secondary"/></box>
  <box border radius="md" padding={3} align="center">
    **Check existing search index**
  </box>
  <box align="center"><icon name="arrow-down" color="secondary"/></box>
  <grid columns={2}>
    <grid-item>
      <box border radius="md" padding={3} align="center">
        <icon name="database" size="xl"/>
        **Missing records**
        <caption>Automatically perform NER and indexing</caption>
      </box>
    </grid-item>
    <grid-item>
      <box border radius="md" padding={3} align="center">
        <icon name="check-circle" color="success" size="xl"/>
        **Already indexed**
        <caption>Skip unnecessary processing</caption>
      </box>
    </grid-item>
  </grid>
  <box align="center"><icon name="arrow-down" color="secondary"/></box>
  <box border radius="md" padding={3} align="center">
    <icon name="search" size="xl"/>
    **Intelligent Search ready**
    <caption>Exact · Fuzzy · Abbreviation · Semantic</caption>
  </box>
</box>

## 4. One remaining concern

Automatically processing all 18,013 journals with spaCy may be slow on Streamlit Cloud. Its local SQLite storage may also reset after redeployment.

For our final submission, I would prefer shipping a **pre-built journal entity index** with the application, so that users can search immediately without processing thousands of documents at startup.

The automatic indexing code above is an interim solution and has not been tested on your deployment.

**For now, test indexing 100 journals manually before applying the automatic indexing code.** We need to confirm that our indexing and retrieval algorithms work before processing the entire dataset.

    st.caption(
        "Discover relevant academic documents "
        "through people, organisations, locations "
        "and research fields."
    )

    # ==============================
    # 1. Search Interface
    # ==============================

    with st.form("intelligent_search_form"):

        search_query = st.text_input(
            "What are you looking for?",
            placeholder=(
                "e.g. Malaysia, Nature Portfolio, "
                "Artificial Intelligence"
            )
        )

        col1, col2 = st.columns(2)

        with col1:

            search_scope = st.selectbox(
                "Search in",
                [
                    "All Documents",
                    "Journals",
                    "Articles"
                ]
            )

        with col2:

            available_types = [
                "All Categories"
            ] + get_search_entity_types()

            selected_entity_type = st.selectbox(
                "Entity Category",
                available_types,
                format_func=lambda value: (
                    ENTITY_NAMES.get(value, value)
                )
            )

        submitted = st.form_submit_button(
            "Search",
            type="primary",
            use_container_width=True
        )

    # Save submitted search criteria
    if submitted:

        if not search_query.strip():

            st.session_state.pop(
                "entity_search_criteria",
                None
            )

            st.warning(
                "Please enter an entity to search."
            )

        else:

            st.session_state[
                "entity_search_criteria"
            ] = {
                "query": search_query.strip(),
                "scope": search_scope,
                "entity_type": selected_entity_type
            }

            st.session_state[
                "search_page_number"
            ] = 1

    st.divider()

    # ==============================
    # 2. Initial Search Guidance
    # ==============================

    if "entity_search_criteria" not in st.session_state:

        st.subheader("Explore Academic Documents")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown("#### Research Fields")

            st.write(
                "Find documents related to "
                "specific academic disciplines."
            )

            st.caption(
                "Example: Molecular Biology"
            )

        with col2:

            st.markdown("#### Organisations")

            st.write(
                "Discover publications associated "
                "with publishers and institutions."
            )

            st.caption(
                "Example: Nature Portfolio"
            )

        with col3:

            st.markdown("#### Locations")

            st.write(
                "Find journals and articles "
                "associated with countries or cities."
            )

            st.caption(
                "Example: United Kingdom"
            )

    else:

        # ==============================
        # 3. Retrieve Search Results
        # ==============================

        criteria = st.session_state[
            "entity_search_criteria"
        ]

        query = criteria["query"]

        document_type = {
            "All Documents": None,
            "Journals": "Journal",
            "Articles": "Article"
        }[criteria["scope"]]

        entity_type = (
            None
            if criteria["entity_type"]
            == "All Categories"
            else criteria["entity_type"]
        )

       
        requested_query = query

        total_results = count_matching_documents(
            query,
            entity_type,
            document_type
        )

        # Automatically find related entities
        # when exact matching fails
        if total_results == 0:

            st.info(
                f'No exact matches for "{requested_query}". '
                "Looking for related entities..."
            )

            try:

                with st.spinner(
                    "Finding related academic information..."
                ):

                    suggestions = suggest_entities(
                        query=requested_query,
                        entity_type=entity_type,
                        document_type=document_type,
                        top_k=5
                    )

            except Exception as error:

                suggestions = []

                st.warning(
                    "Related-entity search is temporarily unavailable."
                )

                print("Similarity search error:", error)

            if suggestions:

                st.subheader("Related Entities")

                def reset_result_page():
                    st.session_state["search_page_number"] = 1

                selected_suggestion = st.selectbox(
                    "Explore a related entity",
                    options=list(range(len(suggestions))),
                    format_func=lambda i: (
                        suggestions[i]["Entity"]
                        + " — "
                        + ENTITY_NAMES.get(
                            suggestions[i]["Type"],
                            suggestions[i]["Type"]
                        )
                    ),
                    key=(
                        f"related_{requested_query}_"
                        f"{document_type}_{entity_type}"
                    ),
                    on_change=reset_result_page
                )

                chosen = suggestions[selected_suggestion]

                # Use the related entity for document retrieval
                query = chosen["Entity"]
                entity_type = chosen["Type"]

                st.success(
                    f'Showing documents related to "{query}"'
                )

                st.caption(
                    f'Search method: {chosen["Method"]}'
                )

                total_results = count_matching_documents(
                    query,
                    entity_type,
                    document_type
                )

        # Check journal search coverage
        indexed_ids = get_indexed_document_ids()

        indexed_count = int(
            df["Document_ID"].isin(indexed_ids).sum()
        )

        if (
            document_type != "Article"
            and indexed_count < len(df)
        ):

            st.caption(
                f"Search currently covers "
                f"{indexed_count:,} of {len(df):,} "
                f"journal records."
            )

        st.subheader(f'Search results for "{query}"')

        # ==============================
        # 4. No Exact Match
        # ==============================

        if total_results == 0:

            st.info(
                "No sufficiently relevant documents were found. "
                "Try another query or broaden your filters."
            )

            st.write(
                "Try another entity, check your "
                "spelling or broaden your filters."
            )

        # ==============================
        # 5. Matching Documents
        # ==============================

        else:

            st.success(
                f"Found {total_results:,} "
                f"matching documents."
            )

            page_size = 10

            total_pages = (
                total_results + page_size - 1
            ) // page_size

            # Reset invalid page numbers
            current_page = st.session_state.get(
                "search_page_number",
                1
            )

            if current_page > total_pages:

                st.session_state[
                    "search_page_number"
                ] = 1

            if total_pages > 1:

                page_number = st.number_input(
                    "Results page",
                    min_value=1,
                    max_value=total_pages,
                    step=1,
                    key="search_page_number"
                )

            else:

                page_number = 1

            offset = (
                page_number - 1
            ) * page_size

            results = search_documents(
                query=query,
                entity_type=entity_type,
                document_type=document_type,
                limit=page_size,
                offset=offset
            )

            st.caption(
                f"Showing results "
                f"{offset + 1:,}–"
                f"{offset + len(results):,} "
                f"of {total_results:,}"
            )

            if results.empty:

                st.info(
                    "The document collection has changed. "
                    "Please search again."
                )

            else:

                # User-friendly result table
                display_results = results[
                    [
                        "Title",
                        "Document Type",
                        "Publisher",
                        "Country",
                        "Matches",
                        "Entity Types"
                    ]
                ].copy()

                display_results["Entity Types"] = (
                    display_results["Entity Types"].apply(
                        lambda labels: ", ".join(
                            ENTITY_NAMES.get(label, label)
                            for label in labels.split(",")
                        )
                    )
                )

                st.dataframe(
                    display_results,
                    hide_index=True,
                    use_container_width=True
                )

                st.divider()

                # ==============================
                # 6. Select Matching Document
                # ==============================

                st.subheader("Document Viewer")

                document_map = results.set_index(
                    "Document_ID"
                ).to_dict("index")

                selected_id = st.selectbox(
                    "Select a document to view",
                    options=list(
                        document_map.keys()
                    ),
                    format_func=lambda document_id: (
                        document_map[document_id]["Title"]
                        + " — "
                        + document_map[document_id][
                            "Document Type"
                        ]
                    ),
                    key="search_selected_document"
                )

                document = get_document(selected_id)

                if document is None:

                    st.warning(
                        "This document is no longer available."
                    )

                    st.stop()

                st.subheader(document["title"])

                st.caption(
                    document["document_type"]
                )

                if document["publisher"]:

                    st.write(
                        "**Publisher:**",
                        document["publisher"]
                    )

                if document["country"]:

                    st.write(
                        "**Country:**",
                        document["country"]
                    )

                # ==============================
                # 7. Retrieve Stored Entities
                # ==============================

                matched_entities = get_matching_entities(
                    document_id=selected_id,
                    query=query,
                    entity_type=entity_type
                )

                all_entities = get_document_entities(
                    selected_id
                )

                st.write(
                    f'**"{query}"** appears '
                    f'{len(matched_entities)} time(s) '
                    f'in this document.'
                )

                highlight_mode = st.radio(
                    "Highlight",
                    [
                        "Searched Entity",
                        "All Named Entities",
                        "No Highlighting"
                    ],
                    horizontal=True
                )

                if highlight_mode == "Searched Entity":

                    entities_to_highlight = (
                        matched_entities.to_dict(
                            "records"
                        )
                    )

                elif highlight_mode == "All Named Entities":

                    entities_to_highlight = (
                        all_entities.to_dict(
                            "records"
                        )
                    )

                else:

                    entities_to_highlight = []

                # ==============================
                # 8. Highlight Document
                # ==============================

                if document["document_type"] == "Journal":

                    st.caption(
                        "Journal description generated "
                        "from publication metadata."
                    )

                html = highlight_document(
                    document["content"],
                    entities_to_highlight
                )

                st.components.v1.html(
                    html,
                    height=500,
                    scrolling=True
                )

                # ==============================
                # 9. Document Downloads
                # ==============================

                col1, col2 = st.columns(2)

                with col1:

                    st.download_button(
                        "Download Document Text",
                        data=document["content"].encode(
                            "utf-8"
                        ),
                        file_name=(
                            f"{document['title']}.txt"
                        ),
                        mime="text/plain",
                        key="search_download_text"
                    )

                with col2:

                    if document["document_type"] == "Article":

                        original_file = get_original_file(
                            selected_id
                        )

                        if original_file:

                            st.download_button(
                                "Download Original File",
                                data=original_file[
                                    "file_data"
                                ],
                                file_name=original_file[
                                    "file_name"
                                ],
                                mime=original_file[
                                    "mime_type"
                                ],
                                key="search_download_original"
                            )

                # ==============================
                # 10. Matched Entity Summary
                # ==============================

                st.subheader("Matched Information")

                entity_summary = (
                    matched_entities
                    .groupby(["Entity", "Type"])
                    .size()
                    .reset_index(name="Occurrences")
                )

                entity_summary["Type"] = (
                    entity_summary["Type"]
                    .map(
                        lambda value: ENTITY_NAMES.get(
                            value,
                            value
                        )
                    )
                )

                st.dataframe(
                    entity_summary,
                    hide_index=True
                )

    
