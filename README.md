# Information Extraction System

An end-to-end Information Extraction pipeline with a **Streamlit** frontend
and a Python **backend** (spaCy / NLTK + pandas + NetworkX) that performs:

- **POS tagging**
- **Named Entity Recognition** (people, organizations, places, dates, times, domain-specific terms)
- **Relation extraction** (subject–relation–object triples via dependency parsing)
- **Event extraction** (event triggers + linked time expressions)
- **Temporal ordering** (chronological timeline + NetworkX temporal graph)

Designed to run on a **huge dataset** — the full English Wikipedia dump
(`enwiki-latest-pages-articles.xml.bz2`) — via memory-safe streaming
extraction, or on any text you paste/upload for quick testing.

---

## 1. Project structure

```
ie_system/
├── app.py                       # Streamlit frontend (the UI)
├── requirements.txt
├── backend/                     # All the "backend" NLP logic
│   ├── nlp_engine.py             # shared spaCy pipeline + domain EntityRuler
│   ├── pos_tagger.py             # POS tagging (spaCy / NLTK)
│   ├── ner.py                    # Named entity recognition + annotation
│   ├── relation_extraction.py    # dependency-parse based relation extraction
│   ├── event_extraction.py       # event trigger + time expression detection
│   ├── temporal_ordering.py      # chronological ordering + NetworkX graph
│   ├── pipeline.py               # orchestrates all the modules above
│   └── data_loader.py            # streaming Wikipedia XML dump parser/cleaner
├── scripts/
│   ├── download_wiki_dump.py     # downloads enwiki-latest-pages-articles.xml.bz2
│   └── extract_wiki_articles.py  # streams the dump into a manageable text corpus
├── data/
│   └── sample_corpus.txt         # small bundled demo corpus (no download needed)
├── outputs/                      # generated CSVs / graph images land here
├── report/
│   └── project_report.md         # short report explaining the pipeline
└── .streamlit/config.toml        # Streamlit theme
```

---

## 2. Setup in VS Code

1. **Open the folder** `ie_system/` in VS Code (`File > Open Folder...`).

2. **Create a virtual environment** (VS Code terminal, `Ctrl+\``):

   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```

   In VS Code, select this interpreter via `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

   (`app.py` will also try to auto-download the spaCy model the first time it runs if you skip this step.)

4. **Run the app:**

   ```bash
   streamlit run app.py
   ```

   VS Code will show a "Open in Browser" prompt, or open the URL Streamlit
   prints (usually `http://localhost:8501`).

5. Pick a data source in the sidebar:
   - **Sample corpus** — instant demo, no download needed.
   - **Paste text** / **Upload .txt file** — analyze your own text.
   - **Extracted Wikipedia corpus** — after running the dump scripts below.

---

## 3. Using the huge dataset (English Wikipedia dump)

The full dump is ~20+ GB compressed / 80-100+ GB uncompressed, so it is
**streamed and never fully loaded into memory** (`backend/data_loader.py`
uses `bz2.open` + `xml.etree.ElementTree.iterparse`, clearing each `<page>`
element as it goes).

From the VS Code terminal (same virtual environment):

```bash
# 1) Download the dump (large — resume-safe alternatives: use wget/curl if you prefer)
python scripts/download_wiki_dump.py --output data/enwiki-latest-pages-articles.xml.bz2

# 2) Stream-extract a manageable, cleaned text corpus from it
python scripts/extract_wiki_articles.py \
    --dump data/enwiki-latest-pages-articles.xml.bz2 \
    --output data/wiki_extracted \
    --max_articles 300
```

This writes cleaned plain-text `.txt` files (MediaWiki markup, templates,
refs, and tables stripped out) into `data/wiki_extracted/`. Back in the
Streamlit app, choose **"Extracted Wikipedia corpus"** as the data source
and select how many extracted articles to load and analyze.

> `--max_articles` caps how much of the (effectively unlimited) dump gets
> pulled into a working corpus — the extraction script itself can stream
> through the entire multi-GB file regardless of this setting, since it
> never loads more than one `<page>` at a time into memory.

---

## 4. What each deliverable maps to

| Deliverable                         | Where to find it in the app / repo                          |
|--------------------------------------|---------------------------------------------------------------|
| Annotated text output                | "📝 Annotated Text" tab (inline tags + spaCy HTML view)       |
| Entity and relation tables           | "👤 Named Entities" and "🔗 Relations" tabs (+ CSV download)   |
| Event timeline / temporal graph      | "🕒 Events & Timeline" tab (table + NetworkX graph image)      |
| Short report on the pipeline         | `report/project_report.md`                                   |

Everything can also be exported at once from the **"⬇️ Download All"** tab
as a single `ie_results.zip`.

---

## 5. Swapping in other tools

The assignment lists several optional tools. The current implementation
uses spaCy as the main engine (fast, includes POS + dependency parse +
NER in one pass) with NLTK offered as an alternate POS-tagging engine in
the sidebar. The modular backend design makes it straightforward to swap
in alternatives:

- **Stanza / Stanford CoreNLP** — replace the model loading in
  `backend/nlp_engine.py` with a Stanza pipeline; the rest of the code
  only depends on token-level attributes (text, POS, lemma, dependency
  label) which Stanza also exposes.
- **Hugging Face Transformers** — swap `ner.py` to call a
  `transformers` NER pipeline (e.g. `dslim/bert-base-NER`) instead of
  spaCy's statistical NER, then merge results back into the same
  entity DataFrame schema used everywhere else.

---

## 6. Troubleshooting

- **`OSError: [E050] Can't find model 'en_core_web_sm'`** — run
  `python -m spacy download en_core_web_sm` manually, or ensure your
  machine has internet access on first run (the app auto-downloads it).
- **Streamlit is slow on huge texts** — use the "Max characters to
  process" slider in the sidebar; the underlying dependency parser is
  the main cost, not I/O.
- **Wikipedia dump download fails / times out** — download it manually
  from `https://dumps.wikimedia.org/enwiki/latest/` with a download
  manager, save it as `data/enwiki-latest-pages-articles.xml.bz2`, then
  just run `scripts/extract_wiki_articles.py`.
