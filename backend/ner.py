"""
ner.py
-------
Named Entity Recognition on top of the shared spaCy Doc. Produces:

  * an entity table (pandas DataFrame) with text, label, character
    offsets, sentence id
  * a human-readable label mapping (PERSON, ORG, GPE/LOC, DATE, TIME,
    DOMAIN, etc.)
  * simple annotated text (inline bracket tags) as a lightweight,
    dependency-free alternative to displaCy HTML rendering.
"""

import pandas as pd

# Map spaCy's default OntoNotes labels to the categories requested in the
# assignment (people, organizations, places, dates, domain-specific terms).
LABEL_GROUPS = {
    "PERSON": "PERSON",
    "ORG": "ORGANIZATION",
    "GPE": "PLACE",
    "LOC": "PLACE",
    "FAC": "PLACE",
    "DATE": "DATE",
    "TIME": "TIME",
    "DOMAIN": "DOMAIN_TERM",
    "NORP": "GROUP",
    "EVENT": "EVENT",
    "MONEY": "MONEY",
    "PERCENT": "PERCENT",
    "QUANTITY": "QUANTITY",
    "LAW": "LAW",
    "LANGUAGE": "LANGUAGE",
    "WORK_OF_ART": "WORK_OF_ART",
    "PRODUCT": "PRODUCT",
}


def extract_entities(doc):
    """Return a DataFrame of named entities detected in the spaCy Doc."""
    rows = []
    sent_starts = [sent.start_char for sent in doc.sents]

    def sentence_id_for(char_start):
        sid = 0
        for i, s in enumerate(sent_starts):
            if char_start >= s:
                sid = i
            else:
                break
        return sid

    for ent in doc.ents:
        rows.append({
            "text": ent.text,
            "label": ent.label_,
            "category": LABEL_GROUPS.get(ent.label_, ent.label_),
            "start_char": ent.start_char,
            "end_char": ent.end_char,
            "sentence_id": sentence_id_for(ent.start_char),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def entity_summary(entities_df):
    """Counts of entities per category, useful for a quick dashboard chart."""
    if entities_df.empty:
        return pd.DataFrame(columns=["category", "count"])
    return (
        entities_df.groupby("category")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )


def annotate_text_inline(text, entities_df):
    """
    Produce a plain-text annotated version, e.g.:
    "[Barack Obama|PERSON] was born in [Hawaii|PLACE] in [1961|DATE]."
    Non-overlapping entities are inserted back-to-front so character
    offsets of earlier entities stay valid.
    """
    if entities_df.empty:
        return text
    spans = entities_df.sort_values("start_char", ascending=False)
    annotated = text
    for _, row in spans.iterrows():
        start, end = int(row["start_char"]), int(row["end_char"])
        tag = f"[{annotated[start:end]}|{row['category']}]"
        annotated = annotated[:start] + tag + annotated[end:]
    return annotated


def annotate_text_html(doc):
    """Return spaCy displaCy HTML for POS + NER visualisation."""
    from spacy import displacy
    return displacy.render(doc, style="ent", page=True)
