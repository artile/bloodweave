"""Real checkpoint smoke tests. Run explicitly with a device argument."""

import sys

import numpy as np

from runtime import load_model


def check(result, shape):
    p = result.matrix
    if p is None or p.shape != shape or result.rooms != 1 or result.truncated:
        raise ValueError(f"unexpected room: {result}")
    # Some verbs leave self-relations undefined.
    pairs = p if result.verb == "link" else p[~np.eye(len(p), dtype=bool)]
    if not (np.isfinite(pairs).all() and pairs.min() >= 0 and pairs.max() <= 1):
        raise ValueError(f"invalid probabilities: {result.verb}")
    if result.verb == "stance":
        np.testing.assert_allclose(pairs.sum(axis=-1), 1, atol=1e-5)
    if result.verb == "order":
        np.testing.assert_allclose(p + p.T, 1, atol=1e-6)
    print(result.verb, result.mode, p.shape, "OK", flush=True)


if __name__ == "__main__":
    model = load_model(".weights", sys.argv[1])
    names = ["Acme Inc.", "Acme Incorporated", "Blue Ocean Ltd."]
    check(model.same(names, "The same legal entity"), (3, 3))
    check(model.link(names[1:], ["Blue Ocean", "Acme"], "The same firm"), (2, 2))
    check(model.order(["one", "three", "two"], "A is larger than B"), (3, 3))
    check(model.edge(["The glass broke.", "I dropped the glass."],
                     "A directly caused B", mode="deep"), (2, 2))
    check(model.stance(["We should raise rates.", "Cut rates now.", "I like tea."],
                       "A supports or opposes B"), (3, 3, 3))
