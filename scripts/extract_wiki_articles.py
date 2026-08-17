"""
extract_wiki_articles.py
--------------------------
Streams the (huge) enwiki-latest-pages-articles.xml.bz2 dump and writes
a manageable number of cleaned, plain-text article files to
data/wiki_extracted/, which the Streamlit app / pipeline can then load
just like any other corpus.

Usage:
    python scripts/extract_wiki_articles.py \
        --dump data/enwiki-latest-pages-articles.xml.bz2 \
        --output data/wiki_extracted \
        --max_articles 300

Memory-safe: uses streaming XML parsing (see backend/data_loader.py),
so this works even though the source file itself is tens of GB.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.data_loader import extract_articles  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Extract a plain-text corpus from the Wikipedia XML dump."
    )
    parser.add_argument("--dump", required=True,
                         help="Path to enwiki-latest-pages-articles.xml.bz2")
    parser.add_argument("--output", default="data/wiki_extracted",
                         help="Directory to write extracted .txt article files.")
    parser.add_argument("--max_articles", type=int, default=200,
                         help="How many articles to extract (caps runtime/size).")
    parser.add_argument("--min_chars", type=int, default=400,
                         help="Skip stub articles shorter than this many characters.")
    parser.add_argument("--max_chars_per_article", type=int, default=20000,
                         help="Truncate very long articles to this many characters.")
    args = parser.parse_args()

    if not os.path.exists(args.dump):
        print(f"ERROR: dump file not found: {args.dump}")
        sys.exit(1)

    n = extract_articles(
        dump_path=args.dump,
        output_dir=args.output,
        max_articles=args.max_articles,
        min_chars=args.min_chars,
        max_chars_per_article=args.max_chars_per_article,
    )
    print(f"Extracted {n} articles into {args.output}")


if __name__ == "__main__":
    main()
