"""Post-run amendment A2. Numerical replay and control discrimination are separate."""
import numpy as np

MIN_RATIO = 2.0


def gate(delta, true, swapped, shifted):
    """Require both incorrect pairings to at least double the correctly paired peak."""
    assert np.isfinite(delta) and 0 <= delta < 1.e-8, delta
    vectors = np.stack([true, swapped, shifted])
    assert vectors.ndim == 2 and np.isfinite(vectors).all() and (vectors >= 0).all()
    peak, swap, shift = map(float, vectors.max(axis=1))
    assert peak > 0
    return dict(replay=float(delta), peak=peak, swap_peak=swap, shift_peak=shift,
                swap_ratio=swap/peak, shift_ratio=shift/peak,
                passed=min(swap, shift)/peak >= MIN_RATIO)


def spatial_controls(model, reference, other):
    """Use the same circular reference swap and positive-time roll as the original jobs."""
    def score(y, r):
        residual = (y-r[1:]).reshape(len(r)-1, -1)
        return np.linalg.norm(residual, axis=1)/np.linalg.norm(r[0].ravel())
    return score(model[1:], other), score(np.roll(model[1:], 1, axis=0), reference)
