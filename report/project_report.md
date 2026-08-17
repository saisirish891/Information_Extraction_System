# Project Report: Information Extraction System

## 1. Objective

Build an information extraction system that, given raw text (up to and
including a huge corpus such as the English Wikipedia dump), performs:

1. Part-of-speech (POS) tagging
2. Named entity recognition (NER)
3. Relation extraction
4. Event extraction
5. Temporal ordering of events

and produces annotated text, entity/relation tables, and an event
timeline / temporal graph, exposed through a Streamlit frontend backed
by a Python pipeline.

## 2. Architecture

```
 ┌─────────────┐      ┌───────────────────────────────────────────┐
 │  data source │ ---> │           backend/pipeline.py              │
 │  (sample /   │      │  ┌───────────┐ ┌────────┐ ┌─────────────┐ │
 │  upload /    │      │  │nlp_engine │ │pos_tag │ │     ner      │ │
 │  wiki dump)  │      │  │ (spaCy)   │ │(spaCy/ │ │              │ │
 └─────────────┘      │  └─────┬─────┘ │  NLTK) │ └──────┬──────┘ │
                        │        │        └────────┘        │        │
                        │        v                          v        │
                        │  ┌───────────────┐        ┌───────────────┐│
                        │  │relation_extrac│        │event_extraction││
                        │  └───────┬───────┘        └───────┬────────┘│
                        │          │                        v         │
                        │          │              ┌────────────────┐ │
                        │          │              │temporal_ordering│ │
                        │          │              └────────┬────────┘ │
                        └──────────┴───────────────────────┴──────────┘
                                          │
                                          v
                              app.py (Streamlit frontend)
                     tables, charts, annotated text, timeline graph
```

Every backend module operates on a single shared spaCy `Doc` object
(tokens, POS tags, dependency parse, and named entities are all computed
in one pass), which keeps sentence/character offsets consistent across
POS, NER, relation, and event tables.

## 3. Pipeline stages

### 3.1 POS tagging (`backend/pos_tagger.py`)
Uses spaCy's statistical tagger by default (coarse `pos_` + fine-grained
Penn-Treebank `tag_`), reading directly off the shared Doc so it is
computed at the same time as the dependency parse used later for
relation/event extraction. An independent NLTK
(`averaged_perceptron_tagger`) implementation is included as a
selectable alternative engine, satisfying the requirement to support
multiple toolkits.

### 3.2 Named Entity Recognition (`backend/ner.py`)
spaCy's built-in NER model tags PERSON, ORG, GPE/LOC, DATE, TIME, and
other OntoNotes categories. On top of this, a custom **EntityRuler**
(`backend/nlp_engine.py`) adds domain-specific terms (configurable list,
e.g. "machine learning", "neural network", "transformer") so that
vocabulary the generic model wouldn't otherwise recognize is still
captured, tagged with the category `DOMAIN_TERM`. Labels are normalized
into simpler categories (PERSON, ORGANIZATION, PLACE, DATE, TIME,
DOMAIN_TERM, ...) for a cleaner table.

### 3.3 Relation extraction (`backend/relation_extraction.py`)
A transparent, dependency-parse-based Subject–Verb–Object extractor:
for every verb token, its `nsubj`/`nsubjpass` child is treated as the
subject and its `dobj`/`attr`/`pobj` (via a preposition) child as the
object, producing `(subject, relation, object)` triples. Where a
subject or object span overlaps a named entity, the entity's category
is attached, giving entity-to-entity relations (e.g. `PERSON --founded--> ORGANIZATION`)
rather than arbitrary noun phrases. This rule-based approach requires
no additional model, is fully explainable, and can be visualised
directly as a graph with NetworkX.

### 3.4 Event extraction (`backend/event_extraction.py`)
Following a common simplification of ACE-style event extraction, every
non-auxiliary main verb in a sentence is treated as a candidate event
trigger. Each trigger is linked to the nearest DATE/TIME entity in the
same sentence (by character distance). The linked time expression is
normalized to an actual `datetime` using `dateparser`, so it can later
be sorted chronologically.

### 3.5 Temporal ordering (`backend/temporal_ordering.py`)
Events with a successfully parsed date are sorted chronologically first;
events without any resolvable date expression are appended afterwards
in their original document/narrative order (a standard fallback
heuristic in temporal-ordering literature — narrative order is treated
as a reasonable proxy for chronological order when no explicit time
expression exists). The resulting order is exposed both as a flat
timeline table (`timeline_position` column) and as a directed
**NetworkX** graph with `BEFORE` edges between consecutive events,
rendered as an image via matplotlib.

### 3.6 Handling the huge dataset (`backend/data_loader.py`)
The full English Wikipedia dump (`enwiki-latest-pages-articles.xml.bz2`)
is tens of GB compressed. It is never loaded into memory in full:
`bz2.open` streams the compressed bytes and `xml.etree.ElementTree.iterparse`
processes the XML incrementally, one `<page>` element at a time,
clearing each element immediately after use so memory stays flat
regardless of dump size. Raw MediaWiki markup (templates, `[[links]]`,
`<ref>` tags, tables) is stripped by `clean_wikitext()` into plain
readable text. `scripts/download_wiki_dump.py` and
`scripts/extract_wiki_articles.py` let the corpus size fed into the NLP
pipeline be controlled explicitly (`--max_articles`), since running a
full spaCy dependency parse over every Wikipedia article is not
necessary to demonstrate or evaluate the pipeline.

## 4. Frontend (`app.py`, Streamlit)

The Streamlit UI lets the user pick a data source (pasted text, an
uploaded `.txt` file, the bundled sample corpus, or a locally extracted
Wikipedia sub-corpus), choose the POS engine, and run the pipeline. It
displays six tabs: POS tags (table + bar chart), Named Entities (table +
category chart), Relations (table), Events & Timeline (table + NetworkX
graph image), Annotated Text (inline-tagged text + spaCy displaCy HTML
view), and a Download-All tab that bundles every table/image into a
single ZIP.

## 5. Design choices and trade-offs

- **Rule-based relation/event extraction** was chosen over a neural
  relation-extraction model to keep the system fully offline,
  dependency-light, fast enough for large corpora, and easy to explain
  and extend — at the cost of missing more implicit or multi-hop
  relations that a fine-tuned model might catch.
- **Narrative-order fallback** for undated events is a simplification;
  a more advanced system could use a dedicated temporal-relation
  classifier (e.g. TimeML/TempEval-style BEFORE/AFTER/OVERLAPS
  classification) instead of assuming document order.
- **spaCy `en_core_web_sm`** was chosen for speed on large corpora; the
  larger `en_core_web_trf` transformer model (or Stanza/CoreNLP) could
  be swapped in for higher NER/parsing accuracy at the cost of speed.

## 6. Possible extensions

- Swap the NER stage for a Hugging Face Transformers NER pipeline for
  higher recall on rare entity types.
- Add coreference resolution so that "he"/"she"/"it" are linked back to
  their named entity, improving both relation and event extraction.
- Persist extracted tables into a database (e.g. SQLite/Neo4j) to build
  a queryable, corpus-wide knowledge graph rather than per-run tables.
