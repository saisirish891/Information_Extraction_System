"""
pos_tagger.py
--------------
Part-of-speech tagging. Two interchangeable engines are supported:

  * "spacy" (default) - uses the shared spaCy Doc produced by nlp_engine,
     so POS tags are consistent with the tokens used for NER / parsing.
  * "nltk"  - independent NLTK-based tagger (averaged perceptron tagger),
     included because the assignment explicitly lists NLTK as an option
     and it is useful as a lightweight cross-check / alternative engine.
"""

import pandas as pd


def pos_tag_spacy(doc):
    """Build a POS tag table from an already-parsed spaCy Doc."""
    rows = []
    for sent_idx, sent in enumerate(doc.sents):
        for tok in sent:
            if tok.is_space:
                continue
            rows.append({
                "sentence_id": sent_idx,
                "token": tok.text,
                "lemma": tok.lemma_,
                "pos": tok.pos_,          # coarse-grained (universal) tag
                "tag": tok.tag_,          # fine-grained (Penn Treebank) tag
                "dep": tok.dep_,
                "is_stop": tok.is_stop,
            })
    return pd.DataFrame(rows)


def pos_tag_nltk(text):
    """Independent NLTK POS tagging pipeline (sentence + word tokenize + tag)."""
    import nltk

    for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger",
                "averaged_perceptron_tagger_eng"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
        try:
            nltk.data.find(f"taggers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk import pos_tag

    rows = []
    sentences = sent_tokenize(text)
    for sent_idx, sent in enumerate(sentences):
        tokens = word_tokenize(sent)
        tagged = pos_tag(tokens)
        for token, tag in tagged:
            rows.append({
                "sentence_id": sent_idx,
                "token": token,
                "lemma": "",
                "pos": tag,
                "tag": tag,
                "dep": "",
                "is_stop": False,
            })
    return pd.DataFrame(rows)


def run_pos_tagging(text, doc=None, engine="spacy"):
    """
    Convenience entry point used by the pipeline / Streamlit app.
    If engine == 'spacy', a pre-parsed `doc` should be supplied (from
    nlp_engine.process_text) to avoid re-running the parser.
    """
    if engine == "nltk":
        return pos_tag_nltk(text)
    if doc is None:
        from . import nlp_engine
        doc = nlp_engine.process_text(text)
    return pos_tag_spacy(doc)
