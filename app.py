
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

from modules.similarity import build_search_plan
from modules.search import (count_ranked_documents, search_ranked_documents,
                            get_ranked_matching_entities)
from modules.index_upgrade import refresh_index
from modules.query_parser import interpret_query, eligible_journal_ids
from modules.article_intelligence import analyse_article
from modules.model_switching import (NER_MODELS, SEARCH_METHODS, article_annotations,
                                     selected_search, direct_matching_entities)

# Page configuration
st.set_page_config(
    page_title="Journal and Article DMS",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# V3.3: presentation layer only; use theme-aware colours for light and dark mode.
st.markdown("""
<style>
.block-container {max-width: 1320px; padding-top: 2.4rem; padding-bottom: 4rem;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top: 1rem;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .38rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: .4rem .35rem; border-radius: .55rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: .9rem; padding: .8rem 1rem;}
[data-testid="stMetricValue"] {font-size: 1.85rem;}
[data-testid="stForm"] {border-radius: .9rem;}
.stButton button, .stDownloadButton button {border-radius: .6rem; min-height: 2.5rem;}
.dms-hero {padding: 1.7rem 1.9rem; border-radius: 1.15rem; background: linear-gradient(120deg,#112b43,#175b67); color: #fff; margin-bottom: 1rem;}
.dms-hero h1 {color: #fff !important; font-size: 2.05rem; margin: .35rem 0 .45rem; padding:0; line-height:1.2;}
.dms-hero p {color:#d8ebee; font-size: 1rem; margin:0; max-width: 48rem;}
.dms-kicker {font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; color:#b6e4dc; font-weight:600;}
[data-testid="stTabs"] button[role="tab"] {font-size:.95rem; padding: .5rem .15rem;}
@media (max-width: 650px) {.block-container {padding-top:1.5rem;} .dms-hero {padding:1.15rem;} .dms-hero h1 {font-size:1.55rem;}}
</style>
""", unsafe_allow_html=True)


def go_to_page(target):
    st.session_state["dms_next_page"] = target


def open_home_search(query):
    query = query.strip()
    if query:
        st.session_state["dms_pending_query"] = query
        go_to_page("Intelligent Search")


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
def load_academic_matcher(_nlp, dataset, original_dataset):

    return build_matcher(_nlp, dataset, original_dataset)


academic_matcher = load_academic_matcher(
    nlp,
    df,
    raw_df
)
init_database()

def prepare_search_index(include_journals):
    progress_slot = st.empty()

    def show_progress(current, total):
        if total:
            progress_slot.progress(current / total, text=f"Updating academic library: {current:,} / {total:,}")

    try:
        result = refresh_index(df, nlp, academic_matcher, include_journals, show_progress)
    except Exception as error:
        st.error("The academic library could not be prepared. Check the app logs.")
        print("Index refresh error:", error)
        st.stop()
    finally:
        progress_slot.empty()
    if result["failed"]:
        st.warning("Some documents could not be updated. Search coverage may be incomplete.")
        print("Index refresh errors:", result["errors"][:5])


# Sidebar navigation
st.sidebar.title("Research Workspace")
st.sidebar.caption("Journal & Article DMS · NLP-powered discovery")

navigation = [
    "Home",
    "Intelligent Search",
    "Journal Library",
    "My Articles"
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
        "Database Management",
        "Model Evaluation"
    ])

# Navigation targets are set by recommendation buttons before the next run.
if "dms_next_page" in st.session_state:
    st.session_state["dms_navigation"] = st.session_state.pop("dms_next_page")
if st.session_state.get("dms_navigation") not in navigation:
    st.session_state["dms_navigation"] = "Home"
page = st.sidebar.radio("Workspace", navigation, key="dms_navigation", format_func=lambda name: {
    "Home": "⌂  Home", "Intelligent Search": "⌕  Intelligent Search", "Journal Library": "▤  Journal Library",
    "My Articles": "▧  My Articles"}.get(name, name))
st.sidebar.divider()
st.sidebar.caption("Browse journal metadata, manage uploaded research and discover related academic topics.")

def open_recommended_journal(document_id):
    st.session_state["dms_next_page"] = "Journal Library"
    st.session_state["dms_open_journal"] = document_id

def open_recommended_article(document_id):
    st.session_state["dms_open_article"] = document_id


def open_home_article(document_id):
    open_recommended_article(document_id)
    go_to_page("My Articles")

# Home — research workspace
if page == "Home":
    st.markdown("""<div class="dms-hero"><div class="dms-kicker">Academic research workspace</div>
    <h1>Discover, organise and connect research.</h1>
    <p>Find relevant journals, manage your article collection and explore academic topics with natural language processing.</p></div>""", unsafe_allow_html=True)
    with st.form("home_search"):
        home_query = st.text_input("What would you like to research?", placeholder="e.g. Q1 journals about plants in Japan", max_chars=250)
        home_submit = st.form_submit_button("Search academic documents", type="primary", use_container_width=True)
    if home_submit:
        if home_query.strip():
            open_home_search(home_query)
            st.rerun()
        else:
            st.warning("Enter a research topic or entity.")
    st.caption("Try a topic, institution, country or natural-language request.")
    articles_home = list_articles()
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Available journals", f"{len(df):,}")
    m2.metric("Uploaded articles", f"{len(articles_home):,}")
    m3.metric("Countries", f"{df['Country'].replace('', pd.NA).nunique():,}")
    m4.metric("Publishers", f"{df['Publisher'].replace('', pd.NA).nunique():,}")
    st.subheader("Your research tools")
    a,b,c = st.columns(3)
    with a:
        st.markdown("**Intelligent Search**")
        st.caption("Discover relevant topics and documents, even without an exact keyword match.")
        st.button("Explore research", key="home_search_nav", on_click=go_to_page, args=("Intelligent Search",), use_container_width=True)
    with b:
        st.markdown("**Journal Library**")
        st.caption("Browse academic journals, classifications, publishers and citation metrics.")
        st.button("Browse journals", key="home_journal_nav", on_click=go_to_page, args=("Journal Library",), use_container_width=True)
    with c:
        st.markdown("**My Articles**")
        st.caption("Upload, read and analyse your own PDF or TXT documents.")
        st.button("Manage articles", key="home_article_nav", on_click=go_to_page, args=("My Articles",), use_container_width=True)
    st.divider()
    st.subheader("Explore research fields")
    # Use real subject labels and counts, not a manually defined list of disciplines.
    areas = df["Best Subject Area"].dropna().astype(str).str.strip()
    areas = areas[areas != ""].value_counts().head(6)
    cols=st.columns(3)
    for i,(field,count) in enumerate(areas.items()):
        with cols[i % 3]:
            st.button(str(field), key=f"home_field_{i}", on_click=open_home_search, args=(str(field),), use_container_width=True)
            st.caption(f"{count:,} journal records")
    st.divider()
    st.subheader("Recently added articles")
    if articles_home:
        for item in articles_home[:5]:
            left,right=st.columns([4,1])
            left.text(item["title"])
            right.button("Open", key=f"home_open_{item['document_id']}", on_click=open_home_article, args=(item["document_id"],), use_container_width=True)
    else:
        st.info("Your article collection is empty. Upload your first PDF or TXT to start exploring.")
        st.button("Upload an article", on_click=go_to_page, args=("My Articles",), key="home_upload")
    with st.expander("About the dataset"):
        st.caption("The journal library contains publication metadata, not full journal articles. My Articles contains user-uploaded documents.")
        st.bar_chart(df["Country"].replace("",pd.NA).value_counts().head(10))


# Journal Library
elif page == "Journal Library":

    st.title("Journal Library")

    st.caption(
        "Explore journal metadata, filter by discipline and inspect publication metrics."
    )

    # ==============================
    # 1. Journal Search
    # ==============================

    st.subheader("Search Journals")
    recommended_id = st.session_state.pop("dms_open_journal", None)
    if recommended_id:
        target = df[df["Document_ID"] == recommended_id]
        if not target.empty:
            st.session_state["journal_title_query"] = str(target.iloc[0]["Title"])
            st.session_state["journal_country_filter"] = "All Countries"
            st.session_state["journal_quartile_filter"] = "All Quartiles"
            st.session_state["journal_subject_filter"] = "All Research Fields"
            st.session_state["journal_view_index"] = target.index[0]

    query = st.text_input(
        "Search journal title",
        placeholder="Enter a journal title...",
        key="journal_title_query"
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

    col1, col2, col3 = st.columns(3)

    with col1:

        countries = ["All Countries"] + sorted(
            df.loc[
                df["Country"] != "",
                "Country"
            ].unique().tolist()
        )

        selected_country = st.selectbox(
            "Country",
            countries, key="journal_country_filter"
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
            quartiles, key="journal_quartile_filter"
        )

    with col3:
        subjects = ["All Research Fields"] + sorted({str(x) for x in df["Best Subject Area"].dropna() if str(x).strip()})
        selected_subject = st.selectbox("Research field", subjects, key="journal_subject_filter")
    if selected_subject != "All Research Fields":
        results = results[results["Best Subject Area"] == selected_subject]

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

    st.subheader("Matching journals")
    st.caption(f"{len(results):,} journal records match your filters.")

    st.dataframe(
        results[
            [
                "Title",
                "Country",
                "Publisher",
                "Best Subject Area",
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

        st.subheader("Journal details")

        if st.session_state.get("journal_view_index") not in results.index:
            st.session_state["journal_view_index"] = results.index[0]
        selected_index = st.selectbox(
            "Select a journal to view",
            options=results.index.tolist(),
            key="journal_view_index",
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
                "Overview",
                "Generated description",
                "Key entities"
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
                "Academic entities derived from structured journal metadata.")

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

            html = highlight_document(selected["Document_Text"], entities)

            st.components.v1.html(
                html,
                height=300,
                scrolling=True
            )

            st.subheader("Extracted Entities")

            if entities:

                st.dataframe(
                    pd.DataFrame(entities)[["Entity", "Type", "Description"]],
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

    dictionary_stats = get_dictionary_statistics(df, raw_df)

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
    prepare_search_index(include_journals=False)

    st.caption(
        "Upload, organise and explore "
        "your academic document collection."
    )

    st.caption("Select an article and open Research overview to discover topics, related articles and journals.")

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
        expanded=not bool(list_articles())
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

    recommended_article = st.session_state.pop("dms_open_article", None)
    if recommended_article and any(a["document_id"] == recommended_article for a in all_articles):
        st.session_state["article_title_query"] = ""
        st.session_state["article_view_id"] = recommended_article

    search_query = st.text_input(
        "Search your articles",
        placeholder="Enter article title or filename...",
        key="article_title_query"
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

        if st.session_state.get("article_view_id") not in article_map:
            st.session_state["article_view_id"] = next(iter(article_map))
        selected_id = st.selectbox(
            "Select an article",
            options=list(article_map.keys()),
            key="article_view_id",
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

        # Alternative NER predictions are session-local; the hybrid index is read-only.
        active_model = "Hybrid Academic NER"
        view_entities = stored_entities
        with st.expander("Advanced settings — NER model"):
            chosen_model = st.selectbox("Entity recognition model", NER_MODELS,
                key=f"v35_ner_choice_{selected_id}", help="Compare alternative predictions without changing the search index.")
            result_key = "v35_article_annotations"
            cached = st.session_state.get(result_key)
            if chosen_model == "Hybrid Academic NER":
                st.session_state.pop(result_key, None)
            elif st.button("Apply NER model", key=f"v35_apply_ner_{selected_id}", type="primary"):
                st.session_state.pop(result_key, None)
                try:
                    with st.spinner(f"Analysing article with {chosen_model}..."):
                        alternative = article_annotations(article, nlp, chosen_model)
                    st.session_state[result_key] = (selected_id, chosen_model, alternative)
                except Exception as exc:
                    st.error(f"{chosen_model} could not analyse this article. The stored Hybrid NER remains active.")
                    print("Alternative NER error:", repr(exc))
            cached = st.session_state.get(result_key)
            if cached is not None and cached[0] == selected_id and cached[1] == chosen_model:
                active_model, view_entities = cached[1], cached[2]
            elif chosen_model != "Hybrid Academic NER":
                st.caption("Select Apply NER model to generate the alternative annotations.")
            st.caption("Only the viewer and Key Entities change. Search indexing and recommendations retain Hybrid Academic NER.")
        st.caption(f"Active NER model: {active_model}")
        info1, info2, info3 = st.columns(3)
        info1.metric("Words", f"{len(article['content'].split()):,}")
        info2.metric("Recognised entities", f"{len(view_entities):,}")
        info3.metric("Entity categories", view_entities["Type"].nunique() if not view_entities.empty else 0)
        tab4, tab1, tab2, tab3 = st.tabs([
            "Research overview & recommendations",
            "Read document",
            "Key entities",
            "Manage article"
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
                view_entities.to_dict("records")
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

            if view_entities.empty:

                st.info(
                    "No named entities were identified."
                )

            else:

                # Combine repeated entities
                entity_summary = (
                    view_entities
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

        # Related Research — V3.2
        with tab4:
            st.subheader("Research overview")
            st.caption("Analyse this article to reveal suggested research topics, key concepts, similar uploaded articles and relevant journals.")
            # Session-local results avoid sending article text to a shared application cache.
            # Recompute explicitly when the user wants to refresh the recommendations.
            analysis_key = (selected_id, article["title"], tuple((a["document_id"], a["title"]) for a in all_articles))
            previous = st.session_state.get("article_research_result")
            if st.button("Analyse article & discover recommendations", type="primary", key=f"analyse_research_{selected_id}", use_container_width=True):
                try:
                    with st.spinner("Identifying research topics and related publications..."):
                        result = analyse_article(article, stored_entities.to_dict("records"), df, raw_df)
                    st.session_state["article_research_result"] = (analysis_key, result)
                    previous = st.session_state["article_research_result"]
                except Exception as error:
                    st.session_state.pop("article_research_result", None)
                    previous = None
                    st.error("Research recommendations could not be prepared. Please try again.")
                    print("Article intelligence error:", repr(error))
            if previous is None or previous[0] != analysis_key:
                st.info("Analysis has not been run for this article. Use the button above to generate recommendations.")
                left, right = st.columns(2)
                with left:
                    st.markdown("**Suggested research topics**")
                    st.caption("Academic fields and important concepts identified from the article.")
                with right:
                    st.markdown("**Related articles & journals**")
                    st.caption("Similar uploaded articles and relevant journals from the library.")
            else:
                result = previous[1]
                if result["semantic_error"]:
                    st.caption("The semantic model is unavailable. Topic suggestions use text and recognised entities only.")
                st.markdown("#### Suggested research topics")
                if result["topics"]:
                    st.dataframe(pd.DataFrame(result["topics"])[["Topic", "Evidence"]], hide_index=True, use_container_width=True)
                else:
                    st.info("No sufficiently supported academic topics were identified.")
                st.markdown("#### Key concepts")
                if result["keyphrases"]:
                    st.write(" · ".join(result["keyphrases"]))
                else:
                    st.caption("Not enough repeated terms to identify key concepts.")
                st.divider()
                st.markdown("#### Related articles in your collection")
                if result["articles"]:
                    for item in result["articles"]:
                        st.text(item["Article"])
                        st.caption("Shared concepts: " + item["Shared concepts"])
                        st.button("Open article", key=f"open_related_{item['Document_ID']}", on_click=open_recommended_article, args=(item["Document_ID"],))
                elif not result["compared"]:
                    st.info("Upload more articles to discover connections within your collection.")
                else:
                    st.info("No sufficiently similar articles were found.")
                st.caption(f"Compared with {result['compared']} other articles (up to 200 most recent).")
                st.divider()
                st.markdown("#### Recommended journals")
                st.caption("Based on matching academic classifications in the journal dataset, not publication acceptance or suitability guarantees.")
                if result["journals"]:
                    for item in result["journals"]:
                        st.text(item["Journal"])
                        st.caption(f"{item['Country']} · {item['Quartile']} · Matched fields: {item['Matched fields']}")
                        st.button("View journal", key=f"open_journal_{item['Document_ID']}", on_click=open_recommended_journal, args=(item["Document_ID"],))
                else:
                    st.info("No journals could be recommended from the identified topics.")

# Intelligent Search — V3.1
elif page == "Intelligent Search":
    st.title("Intelligent Search")
    prepare_search_index(include_journals=True)
    st.caption("Search by topic, entity or natural-language request. Include a country, quartile or document type if needed.")

    pending_query = st.session_state.pop("dms_pending_query", None)
    if pending_query:
        st.session_state["v33_search_query"] = pending_query
        st.session_state["v33_search_scope"] = "All Documents"
        st.session_state["v33_search_category"] = "All Categories"
    with st.form("intelligent_search_v3"):
        query_input = st.text_input("What would you like to research?",
            placeholder="e.g. Q1 journals about plants in Japan", max_chars=250, key="v33_search_query")
        c1,c2 = st.columns(2)
        with c1:
            scope = st.selectbox("Search in", ["All Documents","Journals","Articles"], key="v33_search_scope")
        with c2:
            category = st.selectbox("Entity category", ["All Categories"] + get_search_entity_types(),
                format_func=lambda t: ENTITY_NAMES.get(t,t), key="v33_search_category")
        with st.expander("Advanced settings — search method"):
            search_method = st.selectbox("Retrieval method", SEARCH_METHODS, key="v35_search_method",
                help="Compare exact matching, TF-IDF, MiniLM or the combined hybrid approach.")
            st.caption("The selected method is applied when you press Search. Metadata filters apply to every method.")
        submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

    if submitted or pending_query:
        st.session_state.pop("v3_search_plan", None)
        if not query_input.strip():
            st.warning("Please enter a topic or entity.")
        else:
            doc_type = {"All Documents":None,"Journals":"Journal","Articles":"Article"}[scope]
            entity_type = None if category=="All Categories" else category
            try:
                with st.spinner("Discovering related academic information..."):
                    interpreted = interpret_query(query_input, df["Country"].dropna().unique().tolist(), doc_type)
                    doc_type = interpreted["scope"]
                    topic = interpreted["topic"]
                    if not topic and not (doc_type or any(interpreted["filters"].values())):
                        raise ValueError("Enter a research topic, named entity or document filter.")
                    if not topic and entity_type:
                        raise ValueError("Enter a topic or choose All Categories for a filter-only search.")
                    filters = interpreted["filters"]
                    plan, direct_results = selected_search(search_method, topic, entity_type, doc_type,
                        filters["country"], eligible_journal_ids(df, filters["quartile"]), df, raw_df)
                st.session_state["v3_search_plan"] = {"plan":plan,"scope":doc_type,"interpreted":interpreted,
                    "method":search_method,"entity_type":entity_type,"direct_results":direct_results}
                st.session_state["v3_search_run"] = st.session_state.get("v3_search_run",0)+1
            except ValueError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error("Search could not be completed. Please try again.")
                print("Search plan error:",repr(exc))

    saved = st.session_state.get("v3_search_plan")
    if not saved or "interpreted" not in saved:
        st.subheader("Explore your research interests")
        st.write("Search for a research subject, a journal, an institution, or a location. "
                 "Results can include related academic fields even when the exact phrase is absent.")
        st.caption("Try these example queries")
        examples = ["Q1 journals about plants in Japan", "AI journals in Malaysia", "Articles mentioning Google", "United Kingdom"]
        example_cols = st.columns(2)
        for i, example in enumerate(examples):
            with example_cols[i % 2]:
                st.button(example, key=f"search_example_{i}", on_click=open_home_search, args=(example,), use_container_width=True)
    else:
        plan, doc_type = saved["plan"], saved["scope"]
        run = st.session_state.get("v3_search_run",0)
        interpreted = saved["interpreted"]
        filters = interpreted["filters"]
        query = interpreted["original"]
        topic = interpreted["topic"]
        filter_only = not topic
        country = filters["country"]
        quartile = filters["quartile"]
        ids = eligible_journal_ids(df, quartile)
        retrieval = {"country": country, "eligible_ids": ids, "filter_only": filter_only}
        matches = plan["matches"]
        method = saved.get("method", "Hybrid Intelligent Search")
        direct = saved.get("direct_results")
        direct_mode = direct is not None
        st.divider()
        st.subheader(f'Search results for "{query}"')
        st.caption(f"Retrieval method: {method}" if not filter_only else f"Metadata-only search (selected method: {method})")
        # Display what the parser understood, not model internals.
        criteria = []
        if topic:
            criteria.append(f'Topic / entity: {plan["expanded_query"]}')
        if doc_type:
            criteria.append(f'Documents: {doc_type}s')
        if country:
            criteria.append(f'Country: {country}')
        if quartile:
            criteria.append(f'Quartile: {quartile}')
        if criteria:
            st.write("**Understood search:** " + " · ".join(criteria))
        for warning in interpreted["warnings"]:
            st.caption(warning)
        if plan["semantic_error"]:
            st.warning("Semantic matching is unavailable. Exact, spelling and indexed topic relationships are still used.")
        indexed_ids=get_indexed_document_ids()
        indexed_count=int(df["Document_ID"].isin(indexed_ids).sum())
        if doc_type!="Article" and indexed_count<len(df):
            st.caption(f"Search covers {indexed_count:,} of {len(df):,} journal records.")
        if not matches and not filter_only and not direct_mode:
            st.info("No sufficiently relevant indexed entities were found. Try a different topic or broaden your filters.")
        else:
            total_all,exact_all = (len(direct), int(direct["Exact"].sum())) if direct_mode else count_ranked_documents(matches,doc_type,**retrieval)
            if total_all==0:
                st.info("No documents satisfy the interpreted topic and all selected filters. Try a broader query or remove a filter.")
            else:
                if filter_only or direct_mode or method == "MiniLM Semantic Search":
                    st.metric("Matching documents",f"{total_all:,}")
                else:
                    m1,m2,m3=st.columns(3)
                    m1.metric("Matching documents",f"{total_all:,}")
                    m2.metric("Exact matches",f"{exact_all:,}")
                    m3.metric("Related-only matches",f"{total_all-exact_all:,}")
                related=[m for m in matches if not m['Exact']]
                exact=[m for m in matches if m['Exact']]
                if related:
                    with st.expander("Related topics and entities",expanded=True):
                        st.caption("Matched indexed entities using MiniLM cosine similarity." if method == "MiniLM Semantic Search" else "Discovered from academic field names, semantic similarity and shared indexed research classifications. All document results respect your filters; a suggested topic may have no matching documents under those filters.")
                        st.dataframe(pd.DataFrame([
                            {"Topic / Entity":m['Entity'],"Category":ENTITY_NAMES.get(m['Type'],m['Type']),
                             "Why suggested":m['Method']} for m in related
                        ]), hide_index=True,use_container_width=True)
                # Default is the union of all exact and related matches, not one entity at a time.
                modes=["All relevant documents"]
                if exact:
                    modes.append("Exact matches only")
                if related:
                    modes.append("Related entities only")
                mode=st.radio("Show",modes,horizontal=True,key=f"v3_mode_{run}") if len(modes)>1 else modes[0]
                active=exact if mode=="Exact matches only" else related if mode=="Related entities only" else matches
                # Related entities only means matches to related terms; a document can also contain an exact entity.
                if mode=="Related entities only":
                    st.caption("Documents containing related entities, including documents that may also have an exact match.")
                if related and mode!="Exact matches only":
                    chosen_topics=st.multiselect("Narrow to specific related topics (optional)",
                        options=list(range(len(related))),
                        format_func=lambda i:f"{related[i]['Entity']} — {ENTITY_NAMES.get(related[i]['Type'],related[i]['Type'])}",
                        key=f"v3_topics_{run}_{mode}")
                    if chosen_topics:
                        active=([*exact] if mode=="All relevant documents" else [])+[related[i] for i in chosen_topics]
                        st.caption("Exact matches are retained in All relevant documents mode.")
                total = len(direct) if direct_mode else count_ranked_documents(active,doc_type,**retrieval)[0]
                if not total:
                    st.info("No documents match these selections.")
                else:
                    page_size=10
                    pages=(total+page_size-1)//page_size
                    # Changes in search/filter selection use a new widget key, avoiding stale pagination.
                    page_key=f"v3_page_{run}_{mode}_{tuple((m['Entity'],m['Type']) for m in active)}_{pages}"
                    page_number=st.number_input("Results page",min_value=1,max_value=pages,step=1,key=page_key) if pages>1 else 1
                    offset=(int(page_number)-1)*page_size
                    results=direct.iloc[offset:offset+page_size].reset_index(drop=True) if direct_mode else search_ranked_documents(active,doc_type,page_size,offset,**retrieval)
                    st.caption(f"Showing {offset+1:,}–{offset+len(results):,} of {total:,} documents · {'sorted by title' if filter_only else 'ranked by relevance'}")
                    if results.empty:
                        st.info("The collection has changed. Please search again.")
                    else:
                        display=results[["Title","Document Type","Matched entities","Exact"]].copy()
                        display["Match type"]=display.pop("Exact").map({1:"Exact",0:"Related"})
                        if filter_only:
                            display["Match type"]="Metadata / document filter"
                        elif method == "TF-IDF Search":
                            display["Match type"]="Lexical similarity"
                            display["Cosine similarity"]=results["Rank score"].round(3)
                        elif method == "MiniLM Semantic Search":
                            display["Match type"]="Semantic similarity"
                        if doc_type != "Article":
                            metadata=df.set_index("Document_ID")[["Country","Best Quartile"]]
                            display["Country"]=results["Document_ID"].map(metadata["Country"]).fillna("")
                            display["Quartile"]=results["Document_ID"].map(metadata["Best Quartile"]).fillna("")
                        st.subheader("Matching documents")
                        st.dataframe(display,hide_index=True,use_container_width=True)
                        st.divider()
                        st.subheader("Document Viewer")
                        doc_map=results.set_index("Document_ID").to_dict("index")
                        selection=st.selectbox("Open a matching document",list(doc_map),
                            format_func=lambda did:f"{doc_map[did]['Title']} — {doc_map[did]['Document Type']}",
                            key=f"v3_doc_{page_key}_{page_number}")
                        document=get_document(selection)
                        if document is None:
                            st.warning("This document is no longer available.")
                        else:
                            st.subheader(document['title'])
                            st.caption(document['document_type'])
                            if document['publisher']:
                                st.write("**Publisher:**",document['publisher'])
                            if document['country']:
                                st.write("**Country:**",document['country'])
                            found=direct_matching_entities(selection,topic,saved.get("entity_type"),method) if direct_mode else get_ranked_matching_entities(selection,active)
                            if country or quartile:
                                st.caption("Applied filters: " + " · ".join(x for x in [f"Country: {country}" if country else "", f"Quartile: {quartile}" if quartile else ""] if x))
                            if not found.empty:
                                why=(found.groupby(['Entity','Type','Reason'],sort=False).size()
                                     .reset_index(name='Occurrences'))
                                why['Type']=why['Type'].map(lambda t:ENTITY_NAMES.get(t,t))
                                st.markdown("**Why this document matches**")
                                st.dataframe(why,hide_index=True,use_container_width=True)
                            highlight_mode=st.radio("Highlight",["Matched entities","All named entities","No highlighting"],
                                horizontal=True,key=f"v3_highlight_{selection}")
                            if highlight_mode=="Matched entities":
                                highlights=found.to_dict('records')
                            elif highlight_mode=="All named entities":
                                highlights=get_document_entities(selection).to_dict('records')
                            else:
                                highlights=[]
                            if document['document_type']=='Journal':
                                st.caption("Journal description generated from publication metadata, not a full research article.")
                            st.components.v1.html(highlight_document(document['content'],highlights),height=500,scrolling=True)
                            c1,c2=st.columns(2)
                            with c1:
                                st.download_button("Download document text",document['content'].encode('utf-8'),
                                    file_name=f"{document['title']}.txt",mime='text/plain',key='v3_download_text')
                            with c2:
                                if document['document_type']=='Article':
                                    original=get_original_file(selection)
                                    if original:
                                        st.download_button("Download original file",original['file_data'],
                                            file_name=original['file_name'],mime=original['mime_type'],key='v3_download_original')


# Model Evaluation — V3.4
elif page == "Model Evaluation":
    from modules.evaluation import render_evaluation
    render_evaluation(nlp, academic_matcher, df, raw_df, prepare_search_index)
