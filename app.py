
from pathlib import Path
import streamlit as st
import pandas as pd
import spacy
from spacy import displacy

# Page configuration
st.set_page_config(
    page_title="Journal and Article DMS",
    page_icon="📚",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    path = Path(__file__).parent / "data" / "aa.csv"
    return pd.read_csv(path, low_memory=False)

# Load NLP model
@st.cache_resource
def load_model():
    return spacy.load("en_core_web_sm")

df = load_data()
nlp = load_model()

# Sidebar navigation
st.sidebar.title("📚 Journal and Article DMS")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Journal Library",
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

