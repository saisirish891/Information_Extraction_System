"""
data_loader.py
----------------
Utilities for working with the huge English Wikipedia dump
(`enwiki-latest-pages-articles.xml.bz2`, tens of GB compressed / 80-100+
GB uncompressed) without ever loading the whole file into memory.

Key idea: `xml.etree.ElementTree.iterparse` is used together with
`bz2.open` to STREAM the compressed XML file, `<page>` by `<page>`, and
`elem.clear()` is called after each page so memory stays flat and small
regardless of dump size. This is the same streaming approach used by
tools like wikiextractor / gensim's wikicorpus.

Because the raw dump contains MediaWiki markup (templates, [[links]],
refs, tables, etc.), `clean_wikitext()` strips the markup down to
readable plain-text paragraphs suitable for spaCy.

Typical usage:

    from backend.data_loader import extract_articles
    n = extract_articles(
        dump_path="enwiki-latest-pages-articles.xml.bz2",
        output_dir="data/wiki_extracted",
        max_articles=200,
    )

You do NOT need to process the entire multi-GB dump to demonstrate the
pipeline -- `max_articles` / `max_chars_per_article` let you cap how
much is extracted, after which the resulting .txt files behave exactly
like any other corpus fed into backend/pipeline.py.
"""

import bz2
import os
import re
import xml.etree.ElementTree as ET


def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def iter_wiki_pages(dump_path: str):
    """
    Stream-parse a bz2-compressed MediaWiki XML dump.
    Yields (title, raw_wikitext) for every <page> in the file, one at a
    time, without loading the full file into memory.
    """
    with bz2.open(dump_path, "rb") as f:
        title = None
        redirect = False
        for event, elem in ET.iterparse(f, events=("start", "end")):
            tag = _strip_ns(elem.tag)
            if event == "start" and tag == "page":
                title, redirect = None, False
            elif event == "end":
                if tag == "title":
                    title = elem.text
                elif tag == "redirect":
                    redirect = True
                elif tag == "text":
                    raw_text = elem.text or ""
                    if not redirect:
                        yield title, raw_text
                    elem.clear()
                elif tag == "page":
                    elem.clear()


TEMPLATE_RE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
REF_BLOCK_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
REF_SELFCLOSE_RE = re.compile(r"<ref[^/]*/>", re.IGNORECASE)
FILE_LINK_RE = re.compile(r"\[\[(File|Image):.*?\]\]", re.DOTALL | re.IGNORECASE)
PIPED_LINK_RE = re.compile(r"\[\[([^\|\]]*)\|([^\]]*)\]\]")
PLAIN_LINK_RE = re.compile(r"\[\[([^\]]*)\]\]")
EXT_LINK_LABEL_RE = re.compile(r"\[https?://\S+\s+([^\]]*)\]")
EXT_LINK_RE = re.compile(r"\[https?://\S+\]")
HEADING_RE = re.compile(r"=+\s*(.*?)\s*=+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
TABLE_RE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def clean_wikitext(raw: str) -> str:
    """Strip MediaWiki markup down to plain, readable text."""
    text = raw
    text = TABLE_RE.sub("", text)
    text = TEMPLATE_RE.sub("", text)
    text = REF_BLOCK_RE.sub("", text)
    text = REF_SELFCLOSE_RE.sub("", text)
    text = FILE_LINK_RE.sub("", text)
    text = PIPED_LINK_RE.sub(r"\2", text)
    text = PLAIN_LINK_RE.sub(r"\1", text)
    text = EXT_LINK_LABEL_RE.sub(r"\1", text)
    text = EXT_LINK_RE.sub("", text)
    text = HEADING_RE.sub(r"\1", text)
    text = HTML_TAG_RE.sub("", text)
    text = text.replace("'''", "").replace("''", "")
    text = MULTI_NEWLINE_RE.sub("\n\n", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def extract_articles(dump_path: str, output_dir: str, max_articles: int = 200,
                      min_chars: int = 400, max_chars_per_article: int = 20000,
                      progress_every: int = 20) -> int:
    """
    Stream through the dump and write up to `max_articles` cleaned
    plain-text article files into `output_dir`. Returns the number of
    articles actually written.

    This is the recommended way to turn the huge raw dump into a
    manageable corpus for the extraction pipeline -- you control the
    corpus size via max_articles rather than processing all ~6M+
    English Wikipedia articles.
    """
    os.makedirs(output_dir, exist_ok=True)
    count = 0
    for title, raw in iter_wiki_pages(dump_path):
        if not title or raw.strip().startswith("#REDIRECT"):
            continue
        cleaned = clean_wikitext(raw)
        if len(cleaned) < min_chars:
            continue
        cleaned = cleaned[:max_chars_per_article]

        safe_title = re.sub(r"[^A-Za-z0-9_\-]+", "_", title)[:80]
        out_path = os.path.join(output_dir, f"{count:05d}_{safe_title}.txt")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(cleaned)

        count += 1
        if progress_every and count % progress_every == 0:
            print(f"[data_loader] extracted {count} articles...")
        if count >= max_articles:
            break

    print(f"[data_loader] done. wrote {count} article(s) to {output_dir}")
    return count


def load_extracted_corpus(corpus_dir: str, max_docs: int = None) -> list:
    """Load previously-extracted plain-text article files back into memory."""
    if not os.path.isdir(corpus_dir):
        return []
    files = sorted(f for f in os.listdir(corpus_dir) if f.endswith(".txt"))
    if max_docs:
        files = files[:max_docs]
    docs = []
    for fname in files:
        with open(os.path.join(corpus_dir, fname), "r", encoding="utf-8") as fh:
            docs.append(fh.read())
    return docs


def load_sample_corpus(path: str) -> str:
    """Load the small bundled sample_corpus.txt used when no dump is available."""
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()
