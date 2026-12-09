"""Greedy token choice shared by the constrained decoder and the raw baseline."""

import numpy as np


def top_token(logits):
    """The unconstrained greedy token: highest score, ties to the lower id.

    argmax returns the first maximum, which is the lower id. It would return a NaN's index, whereas
    the full ordering sorts NaNs last, so that case falls back to the ordering (14 ms for a
    152k-token vocabulary, against 0.03 ms for argmax).
    """
    best = int(np.argmax(logits))
    if logits[best] != logits[best]:
        return int(np.lexsort((np.arange(len(logits)), -logits))[0])
    return best
