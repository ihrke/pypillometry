"""EyeData.mask_signal: masking the data where a quality signal is out of range."""
import numpy as np
import pytest

import pypillometry as pp

N = 100


@pytest.fixture
def data():
    """Two eyes at 100 Hz with pupil and gaze, aux channels of each eye
    (distance) and one without an eye (env_temp)."""
    rng = np.random.default_rng(1)
    dist_l = np.full(N, 600.)
    dist_l[20:25] = 900.             # too far
    dist_l[60] = np.nan              # unknown: not masked
    dist_r = np.full(N, 600.)
    dist_r[40:42] = 300.             # too close
    temp = np.zeros(N)
    temp[80:85] = 50.
    return pp.EyeData(left_pupil=5 + rng.normal(0, .1, N), right_pupil=5 + rng.normal(0, .1, N),
                      left_x=np.ones(N), left_y=np.ones(N),
                      right_x=np.ones(N), right_y=np.ones(N), sampling_rate=100, name="d",
                      aux={"left_distance": dist_l, "right_distance": dist_r,
                           "env_temp": temp}, inplace=False)


def idx(m):
    return list(np.flatnonzero(m))


def layer(d, key, name):
    return idx(d.data.get_layer(key, name))


class TestMaskSignal:
    def test_aux_channel_of_each_eye(self, data):
        d = data.mask_signal("distance", lower=450, upper=750)
        assert layer(d, "left_pupil", "distance") == list(range(20, 25))
        assert layer(d, "left_x", "distance") == list(range(20, 25))    # all variables
        assert layer(d, "right_pupil", "distance") == [40, 41]
        # masked under the default policy, NaN in the signal is not masked
        assert idx(d.mask("left", "pupil")) == list(range(20, 25))
        assert not data.data.layer_names or "distance" not in data.data.layer_names  # a copy
        assert not d.clear_layer("distance", inplace=False).mask("left", "pupil").any()

    def test_replaces_its_layer(self, data):
        d = data.mask_signal("distance", upper=750).mask_signal("distance", lower=450)
        assert layer(d, "left_pupil", "distance") == []
        assert layer(d, "right_pupil", "distance") == [40, 41]
        # other layers are kept
        d = d.mask_signal("distance", upper=750, layer="far")
        assert layer(d, "right_pupil", "distance") == [40, 41]
        assert layer(d, "left_pupil", "far") == list(range(20, 25))

    def test_eyes_variables_margin(self, data):
        d = data.mask_signal("distance", upper=750, eyes="left", variables="pupil",
                             margin=(20, 30))
        assert layer(d, "left_pupil", "distance") == list(range(18, 28))
        assert layer(d, "left_x", "distance") == []
        assert "distance" not in d.data.layer_names or layer(d, "right_pupil", "distance") == []
        d = data.mask_signal("distance", upper=750, margin=10, eyes="left")
        assert layer(d, "left_pupil", "distance") == list(range(19, 26))

    def test_channel_without_eye(self, data):
        d = data.mask_signal("env_temp", upper=10, variables="pupil", store_as="env_copy")
        assert layer(d, "left_pupil", "env_temp") == list(range(80, 85))
        assert layer(d, "right_pupil", "env_temp") == list(range(80, 85))
        np.testing.assert_array_equal(d.aux["env_copy"], data.aux["env_temp"])

    def test_variable_and_callable_and_array(self, data):
        d = data.mask_signal("pupil", method="mad", lower=-10, upper=10)
        assert layer(d, "left_pupil", "pupil") == []
        ratio = lambda d, eye: d.data[f"{eye}_pupil"] / d.aux[f"{eye}_distance"]
        d = data.mask_signal(ratio, method="mad", lower=-5, upper=5, layer="ratio",
                             store_as="ratio")
        assert layer(d, "left_pupil", "ratio") == list(range(20, 25))
        np.testing.assert_allclose(d.aux["left_ratio"], ratio(data, "left"))
        # None: the eye is not checked
        d = data.mask_signal(lambda d, eye: d.aux["left_distance"] if eye == "left" else None,
                             upper=750, layer="dist")
        assert layer(d, "left_pupil", "dist") == list(range(20, 25))
        assert layer(d, "right_pupil", "dist") == []
        sig = np.zeros(N)
        sig[5] = 1
        d = data.mask_signal(sig, upper=.5, layer="arr")
        assert layer(d, "right_x", "arr") == [5]
        d = data.mask_signal({"right": sig}, upper=.5, layer="arr")
        assert layer(d, "right_x", "arr") == [5] and layer(d, "left_x", "arr") == []

    def test_percentile_and_jump(self, data):
        sig = np.arange(N, dtype=float)
        d = data.mask_signal(sig, upper=.9, percentile=True, layer="p")
        assert layer(d, "left_pupil", "p") == list(range(90, 100))
        # jump: both samples of a jump are masked (change per second)
        sig = np.zeros(N)
        sig[50:] = 1.               # 1 per 10 ms = 100 per second
        d = data.mask_signal(sig, method="jump", upper=50, layer="j")
        assert layer(d, "left_pupil", "j") == [49, 50]
        d = data.mask_signal(sig, method="jump", upper=150, layer="j")
        assert layer(d, "left_pupil", "j") == []

    def test_ignore_existing_mask(self, data):
        d = data.copy()
        d.data.set_layer("left_pupil", "user", np.isin(np.arange(N), [21, 22]))
        d = d.mask_signal("distance", upper=750, variables="pupil", ignore_existing_mask=False)
        assert layer(d, "left_pupil", "distance") == [20, 23, 24]
        # the layer itself does not count: running it again gives the same
        d = d.mask_signal("distance", upper=750, variables="pupil", ignore_existing_mask=False)
        assert layer(d, "left_pupil", "distance") == [20, 23, 24]

    def test_history_note(self, data):
        d = data.mask_signal(np.arange(N, dtype=float), upper=.9, percentile=True, layer="p")
        ev = d.history[-1]
        assert ev["funcname"] == "mask_signal"
        assert "left: upper=89.1" in ev["note"] and "10.0% masked" in ev["note"]
        assert not hasattr(d, "_history_note")

    def test_pipeline_step(self, data):
        d = data | pp.mask_signal("distance", upper=750)
        assert layer(d, "left_pupil", "distance") == list(range(20, 25))

    def test_errors(self, data):
        with pytest.raises(ValueError, match="at least one"):
            data.mask_signal("distance")
        with pytest.raises(ValueError, match="method"):
            data.mask_signal("distance", upper=1, method="sd")
        with pytest.raises(ValueError, match="between 0 and 1"):
            data.mask_signal("distance", upper=750, percentile=True)
        with pytest.raises(ValueError, match="layer is needed"):
            data.mask_signal(np.zeros(N), upper=1)
        with pytest.raises(ValueError, match="not allowed"):
            data.mask_signal("distance", upper=1, layer="interpolated")
        with pytest.raises(ValueError, match="no variable or aux channel 'nothing'"):
            data.mask_signal("nothing", upper=1)
        with pytest.raises(ValueError, match="one value per sample"):
            data.mask_signal(np.zeros(N - 1), upper=1, layer="x1")
        d = data.copy()
        d._set_aux("env_distance", np.zeros(N))
        d._set_aux("room_distance", np.zeros(N))
        with pytest.raises(ValueError, match="several channels"):
            d.mask_signal("distance", upper=1)
