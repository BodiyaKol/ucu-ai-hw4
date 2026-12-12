from collections import Counter


def majority_vote(preds):
    """Most common pred; "0" (failure marker) is ignored unless all are "0"; ties -> first seen."""
    candidates = [p for p in preds if p != "0"] or list(preds)
    if not candidates:
        return "0"
    counts = Counter(candidates)
    best = max(counts.values())
    return next(p for p in candidates if counts[p] == best)
