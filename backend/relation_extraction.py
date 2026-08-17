"""
relation_extraction.py
------------------------
Rule-based relation extraction using spaCy's dependency parse tree.

Approach (a classic, explainable "Subject-Verb-Object" / OpenIE-style
pattern used widely before neural relation extractors):

  1. For every sentence, find the main verb(s) (tokens whose POS is VERB
     or AUX and which are not purely auxiliary helpers).
  2. Walk the verb's children to find a subject (nsubj / nsubjpass) and
     an object (dobj, attr, oprd, or via a following preposition -> pobj).
  3. If the subject and/or object spans overlap a named entity found by
     the NER module, the entity text/label is attached -- this gives us
     entity-to-entity relations, not just arbitrary noun phrases.

This is intentionally transparent and dependency-only (no extra model),
so it works offline and is easy to extend with new patterns.
"""

import pandas as pd

PASSIVE_SUBJ_DEPS = {"nsubjpass", "csubjpass"}
SUBJ_DEPS = {"nsubj", "csubj"} | PASSIVE_SUBJ_DEPS
OBJ_DEPS = {"dobj", "attr", "oprd", "dative"}


def _entity_for_token(token, entities_df):
    """If `token` falls inside a named entity span, return (text, label)."""
    if entities_df.empty:
        return None
    char_idx = token.idx
    match = entities_df[
        (entities_df["start_char"] <= char_idx) & (char_idx < entities_df["end_char"])
    ]
    if not match.empty:
        row = match.iloc[0]
        return row["text"], row["category"]
    return None


def _expand_span_text(token):
    """Expand a token to its full noun-chunk-like subtree text (compound/amod/det)."""
    words = [t for t in token.subtree if t.dep_ in
             ("compound", "amod", "det", "poss", "nummod") or t == token]
    words = sorted(set(words), key=lambda t: t.i)
    return " ".join(t.text for t in words) if words else token.text


def extract_relations(doc, entities_df=None):
    """Return a DataFrame of (subject, relation, object, sentence_id) triples."""
    if entities_df is None:
        entities_df = pd.DataFrame(columns=["text", "category", "start_char", "end_char"])

    rows = []
    for sent_idx, sent in enumerate(doc.sents):
        for token in sent:
            if token.pos_ not in ("VERB", "AUX"):
                continue

            subj_token, obj_token = None, None
            prep_token = None

            for child in token.children:
                if child.dep_ in SUBJ_DEPS and subj_token is None:
                    subj_token = child
                if child.dep_ in OBJ_DEPS and obj_token is None:
                    obj_token = child
                if child.dep_ == "prep" and prep_token is None:
                    prep_token = child

            # object via preposition, e.g. "worked  at  Google"
            relation_label = token.lemma_
            if obj_token is None and prep_token is not None:
                for grandchild in prep_token.children:
                    if grandchild.dep_ == "pobj":
                        obj_token = grandchild
                        relation_label = f"{token.lemma_}_{prep_token.text}"
                        break

            if subj_token is None or obj_token is None:
                continue

            subj_text = _expand_span_text(subj_token)
            obj_text = _expand_span_text(obj_token)

            subj_ent = _entity_for_token(subj_token, entities_df)
            obj_ent = _entity_for_token(obj_token, entities_df)

            if token.dep_ == "ROOT" or token.dep_ in ("relcl", "advcl", "conj", "ccomp", "xcomp"):
                rows.append({
                    "sentence_id": sent_idx,
                    "subject": subj_text,
                    "subject_type": subj_ent[1] if subj_ent else "NOUN_PHRASE",
                    "relation": relation_label,
                    "object": obj_text,
                    "object_type": obj_ent[1] if obj_ent else "NOUN_PHRASE",
                    "sentence": sent.text.strip(),
                })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def relations_to_networkx(relations_df):
    """Build a directed graph (subject -> object) with the relation as an edge label."""
    import networkx as nx
    g = nx.DiGraph()
    for _, row in relations_df.iterrows():
        g.add_node(row["subject"], type=row["subject_type"])
        g.add_node(row["object"], type=row["object_type"])
        g.add_edge(row["subject"], row["object"], label=row["relation"])
    return g
