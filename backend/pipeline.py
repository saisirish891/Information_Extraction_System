"""
pipeline.py
------------
Orchestrates the full information-extraction pipeline:

    text --> spaCy Doc --> POS table
                        --> NER table
                        --> Relation table
                        --> Event table --> ordered timeline --> temporal graph

Also produces the "annotated text output" deliverable (inline-tagged
plain text + optional displaCy HTML).

This module has no Streamlit / UI code in it on purpose, so it can be
reused from the CLI, a notebook, or the Streamlit app.
"""

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from . import nlp_engine
from . import pos_tagger
from . import ner
from . import relation_extraction
from . import event_extraction
from . import temporal_ordering


@dataclass
class PipelineResult:
    text: str
    pos_df: pd.DataFrame
    entities_df: pd.DataFrame
    entity_summary_df: pd.DataFrame
    relations_df: pd.DataFrame
    events_df: pd.DataFrame
    ordered_events_df: pd.DataFrame
    annotated_text: str
    doc: object = field(repr=False, default=None)
    temporal_graph: object = field(repr=False, default=None)


def run_pipeline(text: str, pos_engine: str = "spacy",
                  domain_terms: Optional[list] = None) -> PipelineResult:
    """Run the entire extraction pipeline over a single block of text."""
    doc = nlp_engine.process_text(text, domain_terms=domain_terms)

    pos_df = pos_tagger.run_pos_tagging(text, doc=doc, engine=pos_engine)
    entities_df = ner.extract_entities(doc)
    ent_summary_df = ner.entity_summary(entities_df)
    annotated_text = ner.annotate_text_inline(text, entities_df)

    relations_df = relation_extraction.extract_relations(doc, entities_df)

    events_df = event_extraction.extract_events(doc, entities_df)
    ordered_events_df = temporal_ordering.order_events(events_df)
    temporal_graph = temporal_ordering.build_temporal_graph(ordered_events_df) \
        if not ordered_events_df.empty else None

    return PipelineResult(
        text=text,
        pos_df=pos_df,
        entities_df=entities_df,
        entity_summary_df=ent_summary_df,
        relations_df=relations_df,
        events_df=events_df,
        ordered_events_df=ordered_events_df,
        annotated_text=annotated_text,
        doc=doc,
        temporal_graph=temporal_graph,
    )


def run_pipeline_on_corpus(documents: list, pos_engine: str = "spacy",
                            domain_terms: Optional[list] = None) -> PipelineResult:
    """
    Run the pipeline over a list of documents (e.g. many Wikipedia articles)
    by concatenating them with clear separators, so the same downstream
    tables/timeline logic works whether the input is one article or a
    whole corpus. Sentence/character offsets remain valid because we
    process the concatenated string as a single spaCy Doc.
    """
    combined_text = "\n\n".join(documents)
    return run_pipeline(combined_text, pos_engine=pos_engine, domain_terms=domain_terms)
