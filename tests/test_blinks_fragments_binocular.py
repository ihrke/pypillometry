"""blinks_detect(): fragments far from the pupil size between dropouts."""
import numpy as np
import pytest

import pypillometry as pp
from pypillometry.signal.preproc import _dropouts, detect_blinks

FS = 1000
LEVEL = 1000.0


def flat(n=10000, seed=0):
    return LEVEL + np.random.default_rng(seed).normal(0, 1, n)


def add_blink(y, on, core, fall=40, rise=80, low=400.0):
    """A blink: closing (fall), dropout of `core` samples, reopening (rise)."""
    y[on - fall:on] = np.linspace(LEVEL, low, fall)
    y[on:on + core] = np.nan
    y[on + core:on + core + rise] = np.linspace(low, LEVEL, rise)
    return y


def add_dropout(y, on, off):
    """A dropout without flanks (e.g., loss of tracking)."""
    y[on:off] = np.nan
    return y


def blinks(d, eye):
    return d.get_blinks(units="samples")[f"{eye}_pupil"].intervals


def covered(ivs, *samples):
    return all(any(a <= s < b for a, b in ivs) for s in samples)


# --- fragments between dropouts -------------------------------------------

def runs(missing, ratio, **kw):
    missing = np.asarray(missing, bool)
    return [(rs, re_) for rs, re_, _, _ in _dropouts(missing, missing, ratio, **kw)]


@pytest.fixture
def two_dropouts():
    missing = np.zeros(60, bool)
    missing[10:20] = missing[25:35] = True        # fragment of 5 samples between
    return missing


@pytest.mark.parametrize("value, joined", [(0.2, True), (1.6, True), (0.7, False),
                                           (1.0, False)])
def test_fragment_joins_if_far_from_the_pupil_size(two_dropouts, value, joined):
    ratio = np.ones(60)
    ratio[20:25] = value
    out = runs(two_dropouts, ratio, max_fragment=10, max_dev=0.4)
    assert out == ([(10, 34)] if joined else [(10, 19), (25, 34)])


def test_fragment_longer_than_max_fragment_is_not_joined(two_dropouts):
    ratio = np.ones(60)
    ratio[20:25] = 0.2
    assert runs(two_dropouts, ratio, max_fragment=4) == [(10, 19), (25, 34)]
    assert runs(two_dropouts, None, max_fragment=10) == [(10, 19), (25, 34)]


def test_far_out_fragments_are_part_of_the_blink():
    y = add_blink(flat(), 3000, 400)
    frags = [(3100, 3110), (3200, 3215), (3300, 3305)]
    for a, b in frags:
        y[a:b] = 250.0                            # a "pupil" at 25 % during the closure
    d = pp.EyeData(left_pupil=y, sampling_rate=FS, inplace=False)
    new = blinks(d.pupil.blinks_detect(), "left")
    assert len(new) == 1 and covered(new, 2970, *[a for a, _ in frags], 3470)
    # without joining, the dropouts in the middle have no flanks
    old = blinks(d.pupil.blinks_detect(max_fragment=0), "left")
    assert not covered(old, 3200)


def test_dropout_without_flanks_is_a_candidate():
    y = add_dropout(flat(), 3000, 3200)
    blinks_, other, cands = detect_blinks(y, 45, 0, 1.0, 10, method="excess", noise=1.0,
                                          candidates=True)
    assert len(blinks_) == 0 and other.tolist() == [[3000, 3199]]
    assert cands.tolist() == [[3000, 3199, 3000, 3199]]
    # too long: no candidate
    _, other, cands = detect_blinks(y, 45, 0, 1.0, 10, max_len=100, method="excess",
                                    noise=1.0, candidates=True)
    assert len(other) == 1 and len(cands) == 0
