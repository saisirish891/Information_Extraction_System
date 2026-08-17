"""
download_wiki_dump.py
-----------------------
Downloads the full English Wikipedia dump:
    https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2

WARNING: This file is very large (roughly 20+ GB compressed, and it
expands to 80-100+ GB of raw XML). Make sure you have enough disk space
and a stable connection before running this. It can take a long time
even on a fast connection.

Usage:
    python scripts/download_wiki_dump.py --output data/enwiki-latest-pages-articles.xml.bz2

If you just want to try out the system without downloading the entire
dump, use data/sample_corpus.txt instead (already bundled), or download
one of Wikimedia's smaller partial dumps and point
scripts/extract_wiki_articles.py at that file -- the extraction code
does not care how large the file is.
"""

import argparse
import os
import sys
import urllib.request

DUMP_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"


def _reporthook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 / total_size)
        gb_down = downloaded / (1024 ** 3)
        gb_total = total_size / (1024 ** 3)
        sys.stdout.write(f"\rDownloading... {pct:5.1f}%  ({gb_down:.2f} GB / {gb_total:.2f} GB)")
    else:
        gb_down = downloaded / (1024 ** 3)
        sys.stdout.write(f"\rDownloading... {gb_down:.2f} GB")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="Download the full English Wikipedia XML dump.")
    parser.add_argument("--url", default=DUMP_URL, help="Dump URL to download.")
    parser.add_argument("--output", default="data/enwiki-latest-pages-articles.xml.bz2",
                         help="Where to save the downloaded file.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print(f"About to download:\n  {args.url}\ninto:\n  {args.output}\n")
    print("This file is VERY LARGE (20+ GB). Press Ctrl+C now to cancel.\n")

    urllib.request.urlretrieve(args.url, args.output, _reporthook)
    print(f"\nDone. Saved to {args.output}")


if __name__ == "__main__":
    main()
