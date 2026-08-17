"""
run_cli.py
-----------
Quick command-line way to run the pipeline on a text file and print
summaries, without launching Streamlit. Useful for testing in VS Code
via "Run Python File" or for batch processing.

Usage:
    python run_cli.py --input data/sample_corpus.txt --outdir outputs
"""

import argparse
import os

from backend import pipeline as ie_pipeline
from backend import temporal_ordering


def main():
    parser = argparse.ArgumentParser(description="Run the IE pipeline from the command line.")
    parser.add_argument("--input", required=True, help="Path to a .txt file to process.")
    parser.add_argument("--outdir", default="outputs", help="Directory to write CSV/PNG outputs.")
    parser.add_argument("--pos_engine", default="spacy", choices=["spacy", "nltk"])
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as fh:
        text = fh.read()

    os.makedirs(args.outdir, exist_ok=True)

    print("Running pipeline...")
    result = ie_pipeline.run_pipeline(text, pos_engine=args.pos_engine)

    result.pos_df.to_csv(os.path.join(args.outdir, "pos_tags.csv"), index=False)
    result.entities_df.to_csv(os.path.join(args.outdir, "entities.csv"), index=False)
    result.relations_df.to_csv(os.path.join(args.outdir, "relations.csv"), index=False)
    result.events_df.to_csv(os.path.join(args.outdir, "events.csv"), index=False)
    result.ordered_events_df.to_csv(os.path.join(args.outdir, "event_timeline.csv"), index=False)
    with open(os.path.join(args.outdir, "annotated_text.txt"), "w", encoding="utf-8") as fh:
        fh.write(result.annotated_text)

    if result.temporal_graph is not None:
        temporal_ordering.draw_temporal_graph(
            result.temporal_graph,
            out_path=os.path.join(args.outdir, "temporal_graph.png"),
        )

    print(f"POS tags: {len(result.pos_df)} tokens")
    print(f"Entities: {len(result.entities_df)}")
    print(f"Relations: {len(result.relations_df)}")
    print(f"Events: {len(result.events_df)}")
    print(f"Outputs written to: {args.outdir}")


if __name__ == "__main__":
    main()
