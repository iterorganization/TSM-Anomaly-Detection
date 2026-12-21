import numpy as np
import pytest

# Skip this module, instead of failing on the imports below, when the ech_collector extra is not installed
pytest.importorskip("tsfel")

from tsmadkit import AnomalyResult
from tsmadkit.io import write_hdf5_input_data
from tsmadkit.signals import SignalSet
from tsmadalg.algorithms.ech_collector import ECHCollector


FREQUENCY = 10
# Enough reference pulses for DBSCAN to form a cluster with min_samples=10
NUM_HISTORY_PULSES = 12


def make_data(rng, duration):
    """
    Build a 10 s pulse whose cathode voltage is on for `duration` seconds from t=2 s.

    The thermocouple signals are noisy sines whose offset and amplitude are drawn
    independently of the pulse duration, so their features are not all removed as
    duration-correlated.
    """
    time = np.arange(10 * FREQUENCY) / FREQUENCY
    vk = np.where((time >= 2.0) & (time < 2.0 + duration), 50.0, 0.0)
    values = {"Vk": vk}
    for name in ("TC1", "TC2"):
        offset, amplitude = rng.uniform(20.0, 30.0), rng.uniform(1.0, 5.0)
        values[name] = offset + amplitude * np.sin(time) + rng.normal(0.0, 0.1, time.size)
    return {"time": time, "values": values}


@pytest.fixture
def config(tmp_path):
    """ECHCollector configuration with two thermocouples and a reference state in `tmp_path`."""
    return {
        "name": "ech_collector",
        "parameters": {
            "Vk_signal": "Vk",
            "Vk_threshold": 10.0,
            "frequency": FREQUENCY,
            "domain": ["statistical"],
            "spearman_threshold": 0.9,
            "var_threshold": 0.01,
            "min_explained_var": 0.9,
            "eps": 15,
            "min_samples": 10,
        },
        "signals": {"targets": ["TC1", "TC2"], "context": ["Vk"]},
        "reference_state": {"path": str(tmp_path / "reference_state.json"), "check": "fast"},
    }


@pytest.fixture
def detector(config):
    """ECHCollector built from `config`, not set up yet."""
    return ECHCollector(config)


@pytest.fixture
def history(tmp_path):
    """Write NUM_HISTORY_PULSES pulses of random duration into `tmp_path/history`."""
    rng = np.random.default_rng(0)
    history_dir = tmp_path / "history"
    history_dir.mkdir()
    for i in range(NUM_HISTORY_PULSES):
        # Durations must vary, otherwise detect() cannot correlate features with duration and drops them all
        write_hdf5_input_data(make_data(rng, duration=rng.uniform(2.0, 6.0)), history_dir / f"{i}.h5")
    return history_dir


def test_transform_returns_duration_and_features(detector):
    """transform() returns the pulse duration and a finite 1D feature vector for both thermocouples."""
    data = SignalSet(make_data(np.random.default_rng(1), duration=3.0), signal_spec=detector.signal_spec)

    transformed = detector.transform(data)

    # The window spans from the first to the last sample above threshold
    assert transformed["duration"] == pytest.approx(3.0 - 1 / FREQUENCY)
    assert transformed["features"].ndim == 1
    # The same TSFEL features are extracted from each of the two thermocouples
    assert transformed["features"].size % 2 == 0
    assert np.all(np.isfinite(transformed["features"]))


def test_transform_raises_when_no_pulse(detector):
    """transform() raises a clear error when the cathode voltage never exceeds its threshold."""
    pulse = make_data(np.random.default_rng(1), duration=0.0)
    data = SignalSet(pulse, signal_spec=detector.signal_spec)

    with pytest.raises(ValueError, match="No pulse found: 'Vk' never exceeds Vk_threshold=10.0"):
        detector.transform(data)


def test_detect_after_setup(detector, history):
    """detect() returns a well-formed result once setup() has built the reference cache from the history."""
    detector.setup()
    data = SignalSet(make_data(np.random.default_rng(1), duration=4.0), signal_spec=detector.signal_spec)

    result = detector.detect(data)

    assert isinstance(result, AnomalyResult)
    assert isinstance(result.is_anomaly, bool)
    assert result.scores["dbscan_isolation_score"] >= 0.0


def test_detect_flags_abnormal_pulse(detector, history):
    """detect() flags a pulse whose thermocouples carry a large square wave, but not the same pulse without it."""
    detector.setup()
    normal = make_data(np.random.default_rng(1), duration=4.0)
    abnormal = make_data(np.random.default_rng(1), duration=4.0)
    # Distort both thermocouples with a ±50 square wave, far larger than the history pulses' 1-5 sine amplitude
    for name in ("TC1", "TC2"):
        abnormal["values"][name] = abnormal["values"][name] + 50.0 * np.sign(np.sin(5.0 * abnormal["time"]))

    normal_result = detector.detect(SignalSet(normal, signal_spec=detector.signal_spec))
    abnormal_result = detector.detect(SignalSet(abnormal, signal_spec=detector.signal_spec))

    assert not normal_result.is_anomaly
    assert abnormal_result.is_anomaly
