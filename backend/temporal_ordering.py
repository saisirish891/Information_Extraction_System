"""
temporal_ordering.py
----------------------
Orders extracted events into a timeline and represents the ordering as
a directed "temporal graph" (event_i -> event_i+1, labeled BEFORE)
using NetworkX.

Ordering heuristic:
  1. Events that have a normalized_date (parsed successfully by
     event_extraction._normalize_date) are sorted chronologically by
     that date -- this is a genuine temporal order.
  2. Events without any resolvable date are appended afterwards, in
     their original document / narrative order (a standard fallback
     used in temporal-ordering literature when no explicit time
     expression is available: assume narrative order approximates
     chronological order).

The result is a single ordered list mixing both groups, plus a graph
you can visualise or export.
"""

import pandas as pd
import networkx as nx


def order_events(events_df: pd.DataFrame) -> pd.DataFrame:
    """Return events_df sorted into a best-effort chronological order,
    with an added 'timeline_position' column."""
    if events_df.empty:
        return events_df.assign(timeline_position=[])

    dated = events_df[events_df["normalized_date"].notna()].copy()
    undated = events_df[events_df["normalized_date"].isna()].copy()

    dated = dated.sort_values("normalized_date")
    undated = undated.sort_values(["sentence_id", "char_offset"])

    ordered = pd.concat([dated, undated], ignore_index=True)
    ordered["timeline_position"] = range(1, len(ordered) + 1)
    return ordered


def build_temporal_graph(ordered_events: pd.DataFrame) -> nx.DiGraph:
    """Build a directed graph with a BEFORE edge between consecutive events
    in the resolved timeline order."""
    g = nx.DiGraph()
    for _, row in ordered_events.iterrows():
        label = f"E{row['timeline_position']}: {row['trigger_lemma']}"
        date_label = row["normalized_date"].strftime("%Y-%m-%d") \
            if pd.notna(row["normalized_date"]) else (row["time_expression"] or "undated")
        g.add_node(
            row["timeline_position"],
            label=label,
            trigger=row["trigger_lemma"],
            date=date_label,
            sentence=row["sentence"],
        )

    positions = list(ordered_events["timeline_position"])
    for a, b in zip(positions, positions[1:]):
        g.add_edge(a, b, label="BEFORE")

    return g


def draw_temporal_graph(g: nx.DiGraph, out_path: str = None):
    """Render the temporal graph with matplotlib; optionally save to out_path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(8, g.number_of_nodes() * 1.6), 4))
    pos = {n: (i, 0) for i, n in enumerate(g.nodes())}

    labels = {n: f"{d['label']}\n({d['date']})" for n, d in g.nodes(data=True)}
    nx.draw_networkx_nodes(g, pos, node_color="#4C72B0", node_size=1800, ax=ax)
    nx.draw_networkx_edges(g, pos, edge_color="#888888", arrows=True,
                            arrowstyle="-|>", arrowsize=18, ax=ax,
                            connectionstyle="arc3,rad=0.15")
    nx.draw_networkx_labels(g, pos, labels=labels, font_size=8,
                             font_color="white", ax=ax)

    ax.set_title("Event Timeline (temporal graph)")
    ax.axis("off")
    fig.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
