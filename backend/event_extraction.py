"""
event_extraction.py
---------------------
Detects candidate "events" (things that happened) and the time
expressions (DATE / TIME entities) associated with them, per sentence.

Definition used here (a common simplification of ACE-style event
extraction): an event trigger is a main verb (or a deverbal / event
noun caught by NER as label EVENT) in a sentence. The event is linked
to the nearest DATE/TIME entity in the same sentence (by character
distance), if any. Dates are normalised with `dateparser` so that they
can later be sorted chronologically by temporal_ordering.py.
"""

import pandas as pd

EVENT_TRIGGER_POS = {"VERB"}
AUX_LEMMAS_TO_SKIP = {"be", "have", "do", "can", "could", "will", "would",
                       "shall", "should", "may", "might", "must"}


def _nearest_time_entity(token, time_entities):
    """Return the DATE/TIME entity row closest (by char offset) to `token`, if any."""
    if time_entities.empty:
        return None
    distances = (time_entities["start_char"] - token.idx).abs()
    idx = distances.idxmin()
    return time_entities.loc[idx]


def _normalize_date(text):
    """Try to parse a natural-language date/time expression into a datetime."""
    try:
        import dateparser
        dt = dateparser.parse(
            text,
            settings={"PREFER_DAY_OF_MONTH": "first", "REQUIRE_PARTS": []}
        )
        return dt
    except Exception:
        return None


def extract_events(doc, entities_df=None):
    """Return a DataFrame of extracted events with (possibly) a linked date."""
    if entities_df is None or entities_df.empty:
        time_entities = pd.DataFrame(columns=["text", "category", "start_char", "end_char"])
    else:
        time_entities = entities_df[entities_df["category"].isin(["DATE", "TIME"])].copy()

    rows = []
    event_id = 0
    for sent_idx, sent in enumerate(doc.sents):
        sent_time_entities = time_entities[time_entities["sentence_id"] == sent_idx] \
            if "sentence_id" in time_entities.columns else time_entities

        for token in sent:
            if token.pos_ not in EVENT_TRIGGER_POS:
                continue
            if token.lemma_.lower() in AUX_LEMMAS_TO_SKIP:
                continue

            nearest = _nearest_time_entity(token, sent_time_entities)
            time_text = nearest["text"] if nearest is not None else None
            normalized = _normalize_date(time_text) if time_text else None

            rows.append({
                "event_id": event_id,
                "sentence_id": sent_idx,
                "trigger": token.text,
                "trigger_lemma": token.lemma_,
                "sentence": sent.text.strip(),
                "time_expression": time_text,
                "normalized_date": normalized,
                "char_offset": token.idx,
            })
            event_id += 1

    df = pd.DataFrame(rows)
    return df
