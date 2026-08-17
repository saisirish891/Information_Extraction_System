"""
nlp_engine.py
--------------
Central place that loads and configures the spaCy pipeline used by every
other backend module (POS tagging, NER, relation extraction, event
extraction). Keeping a single shared `nlp` object avoids reloading the
model (which is slow) every time a module is used.

A lightweight EntityRuler is attached on top of the statistical NER model
so that domain-specific vocabulary (things the generic model doesn't know
about, e.g. product names, protocol names, custom keywords) can also be
tagged as entities. Edit DOMAIN_TERMS / DOMAIN_PATTERNS below (or load them
from data/domain_terms.txt) to customise this for your corpus.
"""

import os
import subprocess
import sys

import spacy
from spacy.language import Language
from spacy.pipeline import EntityRuler  # noqa: F401  (kept for clarity / type hints)

MODEL_NAME = "en_core_web_sm"

_NLP_CACHE = {}

# ---------------------------------------------------------------------
# Domain-specific vocabulary. Add your own domain terms here or load
# them from a file (see load_domain_terms_from_file below).
# ---------------------------------------------------------------------
DEFAULT_DOMAIN_TERMS = [
    "machine learning", "artificial intelligence", "deep learning",
    "neural network", "natural language processing", "named entity recognition",
    "part-of-speech tagging", "relation extraction", "information extraction",
    "knowledge graph", "transformer", "BERT", "GPT",
]


def load_domain_terms_from_file(path):
    """Read one domain term per line from a plain text file."""
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _ensure_model_downloaded(model_name: str):
    """Download the spaCy model on first run if it is not already present."""
    try:
        spacy.load(model_name)
        return
    except OSError:
        print(f"[nlp_engine] spaCy model '{model_name}' not found locally. Downloading...")
        subprocess.run([sys.executable, "-m", "spacy", "download", model_name], check=True)


def get_nlp(domain_terms=None, model_name: str = MODEL_NAME) -> Language:
    """
    Return a cached spaCy pipeline with sentence boundaries, POS tagging,
    dependency parsing, NER, and a domain EntityRuler enabled.
    """
    cache_key = model_name
    if cache_key in _NLP_CACHE:
        nlp = _NLP_CACHE[cache_key]
    else:
        _ensure_model_downloaded(model_name)
        nlp = spacy.load(model_name)
        _NLP_CACHE[cache_key] = nlp

    terms = domain_terms if domain_terms is not None else DEFAULT_DOMAIN_TERMS

    # (Re)build the domain ruler each call so the caller can pass a custom
    # term list per run without reloading the whole statistical model.
    if "domain_ruler" in nlp.pipe_names:
        nlp.remove_pipe("domain_ruler")

    ruler = nlp.add_pipe("entity_ruler", name="domain_ruler", before="ner"
                          if "ner" in nlp.pipe_names else None)
    patterns = [{"label": "DOMAIN", "pattern": term} for term in terms]
    ruler.add_patterns(patterns)

    return nlp


def process_text(text: str, domain_terms=None, model_name: str = MODEL_NAME):
    """Run the full spaCy pipeline over `text` and return the Doc object."""
    nlp = get_nlp(domain_terms=domain_terms, model_name=model_name)
    # Long Wikipedia articles can exceed spaCy's default max_length; raise it.
    if len(text) > nlp.max_length:
        nlp.max_length = len(text) + 1000
    return nlp(text)
