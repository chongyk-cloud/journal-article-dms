
from pathlib import Path
import streamlit as st
import pandas as pd
import spacy
from spacy import displacy
from modules.preprocessing import preprocess_data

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

    st.write(f"Found {len(results):,} journals")

    st.dataframe(
        results[
            [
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

# Named Entity Recognition
elif page == "Named Entity Recognition":
    st.title("Named Entity Recognition")

    st.write(
        "Extract and highlight named entities "
        "from academic text."
    )

    text = st.text_area(
        "Enter academic text",
        height=200
    )

    if st.button("Analyse Text", type="primary"):

        if not text.strip():
            st.warning("Please enter some text.")

        else:
            doc = nlp(text)

            entities = [
                {
                    "Entity": ent.text,
                    "Type": ent.label_,
                    "Description": spacy.explain(ent.label_)
                }
                for ent in doc.ents
            ]

            st.subheader("Highlighted Entities")

            html = displacy.render(
                doc,
                style="ent"
            )

            st.components.v1.html(
                html,
                height=250,
                scrolling=True
            )

            st.subheader("Extracted Entities")

            if entities:
                st.dataframe(
                    pd.DataFrame(entities),
                    hide_index=True
                )
            else:
                st.info("No named entities found.")
    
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

    # NLP document construction
    st.subheader("Generated NLP Documents")

    selected_index = st.selectbox(
        "Select a journal",
        options=df.index,
        format_func=lambda i: df.loc[i, "Title"]
    )

    selected = df.loc[selected_index]

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Original Metadata")

        st.write("Title:", selected["Title"])
        st.write(
            "Publisher:",
            selected["Publisher"] or "Not available"
        )
        st.write("Country:", selected["Country"])
        st.write(
            "Research Field:",
            selected["Best Subject Area"]
        )
        st.write(
            "Categories:",
            selected["Best Categories"]
        )

    with col2:

        st.markdown("#### NLP-Ready Document")

        st.code(
            selected["Document_Text"],
            language=None,
            wrap_lines=True
        )

        st.write(
            "Document ID:",
            selected["Document_ID"]
        )

        st.write(
            "Word Count:",
            selected["Word_Count"]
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

    

