"""
app.py
-------
Streamlit frontend for the Information Extraction System.

Run with:
    streamlit run app.py

Features:
  - Choose a data source: paste text, upload a .txt file, use the
    bundled sample corpus, or load articles previously extracted from
    the huge Wikipedia dump (data/wiki_extracted/, produced by
    scripts/extract_wiki_articles.py).
  - Runs the full backend pipeline (POS tagging, NER, relation
    extraction, event extraction, temporal ordering).
  - Displays annotated text, entity/relation tables, and an event
    timeline / temporal graph.
  - Lets you download every table as CSV and the annotated text /
    timeline graph image.
"""

import io
import os
import zipfile

import pandas as pd
import streamlit as st

from backend import data_loader
from backend import pipeline as ie_pipeline
from backend import temporal_ordering

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_CORPUS_PATH = os.path.join(BASE_DIR, "data", "sample_corpus.txt")
WIKI_EXTRACTED_DIR = os.path.join(BASE_DIR, "data", "wiki_extracted")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

st.set_page_config(page_title="Information Extraction System", layout="wide")


@st.cache_resource(show_spinner=False)
def _warm_up_model():
    """Force the spaCy model to load / download once per server process."""
    from backend import nlp_engine
    nlp_engine.get_nlp()
    return True


def df_download_button(df: pd.DataFrame, label: str, filename: str, key: str):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label, data=csv, file_name=filename, mime="text/csv", key=key)


def main():
    st.title("🔎 Information Extraction System")
    st.caption(
        "POS tagging • Named Entity Recognition • Relation Extraction • "
        "Event Extraction • Temporal Ordering — built with spaCy / NLTK, "
        "pandas, and NetworkX."
    )

    with st.spinner("Loading NLP model (first run only)..."):
        _warm_up_model()

    # ---------------------------------------------------------------
    # Sidebar: data source + settings
    # ---------------------------------------------------------------
    st.sidebar.header("1. Choose input")
    source = st.sidebar.radio(
        "Data source",
        ["Paste text", "Upload .txt file", "Sample corpus",
         "Extracted Wikipedia corpus (data/wiki_extracted)"],
    )

    text = ""
    if source == "Paste text":
        text = st.sidebar.text_area("Paste text here", height=200,
                                     placeholder="Paste an article, paragraph, or story...")

    elif source == "Upload .txt file":
        uploaded = st.sidebar.file_uploader("Upload a .txt file", type=["txt"])
        if uploaded is not None:
            text = uploaded.read().decode("utf-8", errors="ignore")

    elif source == "Sample corpus":
        text = data_loader.load_sample_corpus(SAMPLE_CORPUS_PATH)
        st.sidebar.success("Loaded bundled sample_corpus.txt")

    else:  # Wikipedia extracted corpus
        st.sidebar.markdown(
            "Run this first (huge dataset, done outside Streamlit):\n\n"
            "```bash\n"
            "python scripts/download_wiki_dump.py\n"
            "python scripts/extract_wiki_articles.py \\\n"
            "    --dump data/enwiki-latest-pages-articles.xml.bz2 \\\n"
            "    --output data/wiki_extracted --max_articles 300\n"
            "```"
        )
        max_docs = st.sidebar.slider("Number of extracted articles to load", 1, 50, 5)
        if os.path.isdir(WIKI_EXTRACTED_DIR) and os.listdir(WIKI_EXTRACTED_DIR):
            docs = data_loader.load_extracted_corpus(WIKI_EXTRACTED_DIR, max_docs=max_docs)
            text = "\n\n".join(docs)
            st.sidebar.success(f"Loaded {len(docs)} extracted Wikipedia article(s).")
        else:
            st.sidebar.warning(
                "No extracted articles found in data/wiki_extracted/. "
                "Run the two scripts above first, or pick another data source."
            )

    st.sidebar.header("2. Settings")
    pos_engine = st.sidebar.selectbox("POS tagging engine", ["spacy", "nltk"], index=0)
    max_chars = st.sidebar.slider(
        "Max characters to process (performance limit for large corpora)",
        1000, 200000, 20000, step=1000,
    )
    run_button = st.sidebar.button("▶ Run extraction pipeline", type="primary")

    if text and len(text) > max_chars:
        st.sidebar.info(f"Text truncated to the first {max_chars} characters.")
        text = text[:max_chars]

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "For the FULL huge dataset (`enwiki-latest-pages-articles.xml.bz2`), "
        "use scripts/download_wiki_dump.py and scripts/extract_wiki_articles.py "
        "from a terminal — they stream-parse the multi-GB XML dump so it never "
        "has to be loaded into memory all at once."
    )

    if not text:
        st.info("Choose a data source in the sidebar, then click **Run extraction pipeline**.")
        return

    with st.expander("Preview input text", expanded=False):
        st.text(text[:3000] + ("..." if len(text) > 3000 else ""))

    if not run_button:
        st.stop()

    # ---------------------------------------------------------------
    # Run pipeline
    # ---------------------------------------------------------------
    with st.spinner("Running POS tagging, NER, relation & event extraction..."):
        result = ie_pipeline.run_pipeline(text, pos_engine=pos_engine)

    tabs = st.tabs([
        "🏷️ POS Tagging", "👤 Named Entities", "🔗 Relations",
        "🕒 Events & Timeline", "📝 Annotated Text", "⬇️ Download All",
    ])

    # --- POS tagging tab ---
    with tabs[0]:
        st.subheader("Part-of-Speech Tags")
        st.dataframe(result.pos_df, use_container_width=True, height=420)
        if not result.pos_df.empty:
            counts = result.pos_df["pos"].value_counts().reset_index()
            counts.columns = ["POS", "count"]
            st.bar_chart(counts.set_index("POS"))
            df_download_button(result.pos_df, "Download POS table (CSV)",
                                "pos_tags.csv", "dl_pos")

    # --- NER tab ---
    with tabs[1]:
        st.subheader("Named Entities")
        st.dataframe(result.entities_df, use_container_width=True, height=380)
        if not result.entity_summary_df.empty:
            st.bar_chart(result.entity_summary_df.set_index("category"))
            df_download_button(result.entities_df, "Download entity table (CSV)",
                                "entities.csv", "dl_ent")

    # --- Relations tab ---
    with tabs[2]:
        st.subheader("Extracted Relations (Subject – Relation – Object)")
        st.dataframe(result.relations_df, use_container_width=True, height=380)
        if not result.relations_df.empty:
            df_download_button(result.relations_df, "Download relation table (CSV)",
                                "relations.csv", "dl_rel")
        else:
            st.caption("No clear subject-verb-object triples were found in this text.")

    # --- Events & Timeline tab ---
    with tabs[3]:
        st.subheader("Detected Events")
        st.dataframe(result.events_df, use_container_width=True, height=300)

        st.subheader("Ordered Timeline")
        if result.ordered_events_df.empty:
            st.caption("No events detected.")
        else:
            display_cols = ["timeline_position", "trigger_lemma", "time_expression",
                             "normalized_date", "sentence"]
            st.dataframe(result.ordered_events_df[display_cols],
                         use_container_width=True, height=300)
            df_download_button(result.ordered_events_df, "Download timeline table (CSV)",
                                "event_timeline.csv", "dl_timeline")

            st.subheader("Temporal Graph")
            graph_png = os.path.join(OUTPUT_DIR, "temporal_graph.png")
            fig = temporal_ordering.draw_temporal_graph(result.temporal_graph, out_path=graph_png)
            st.pyplot(fig)
            with open(graph_png, "rb") as fh:
                st.download_button("Download timeline graph (PNG)", data=fh.read(),
                                    file_name="temporal_graph.png", mime="image/png",
                                    key="dl_graph_png")

    # --- Annotated text tab ---
    with tabs[4]:
        st.subheader("Inline Annotated Text")
        st.text_area("Entities tagged inline as [text|CATEGORY]",
                      value=result.annotated_text, height=350)
        st.download_button("Download annotated text (.txt)",
                            data=result.annotated_text.encode("utf-8"),
                            file_name="annotated_text.txt", mime="text/plain",
                            key="dl_annotated")

        st.subheader("spaCy Visualisation (POS + NER)")
        try:
            from backend.ner import annotate_text_html
            html = annotate_text_html(result.doc)
            st.components.v1.html(html, height=500, scrolling=True)
        except Exception as e:
            st.caption(f"Visualisation unavailable: {e}")

    # --- Download all tab ---
    with tabs[5]:
        st.subheader("Download everything as one ZIP")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("pos_tags.csv", result.pos_df.to_csv(index=False))
            zf.writestr("entities.csv", result.entities_df.to_csv(index=False))
            zf.writestr("relations.csv", result.relations_df.to_csv(index=False))
            zf.writestr("events.csv", result.events_df.to_csv(index=False))
            zf.writestr("event_timeline.csv", result.ordered_events_df.to_csv(index=False))
            zf.writestr("annotated_text.txt", result.annotated_text)
            if result.temporal_graph is not None:
                graph_png = os.path.join(OUTPUT_DIR, "temporal_graph.png")
                if os.path.exists(graph_png):
                    zf.write(graph_png, "temporal_graph.png")
        st.download_button("⬇️ Download results.zip", data=buf.getvalue(),
                            file_name="ie_results.zip", mime="application/zip",
                            key="dl_zip")


if __name__ == "__main__":
    main()
