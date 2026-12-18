import numpy as np
import pytest

from tsmadkit.io import read_json, write_json
from tsmadkit.signals import SignalSpec
from tsmadkit.state import HistoryState, file_sha256


def test_history_state_read_accepts_signal_spec_override(reference_history):
    history = HistoryState(reference_history / "manifest.json")
    history.update()

    sample = history.read(
        "1234.h5",
        signal_spec=SignalSpec(
            targets=("sensor_0", "sensor_1"),
            context=("sensor_2",),
        ),
    )

    assert sample.target_names.tolist() == ["sensor_0", "sensor_1"]
    assert sample.context_names.tolist() == ["sensor_2"]


def test_setup_bootstraps_reference_state_and_cache(
    reference_detector_class,
    reference_state_config_path,
    reference_history,
):
    detector = reference_detector_class(reference_state_config_path)

    detector.setup()

    assert detector.reference_state.path.is_file()
    assert detector.reference_state.history.path.is_file()
    assert detector.reference_state.cache.path.is_file()
    assert detector.reference_state.hash == file_sha256(detector.reference_state.path)

    cache_data = detector.cache_data
    assert set(cache_data) == {"sensor_0_mean", "sensor_1_last"}
    np.testing.assert_allclose(cache_data["sensor_0_mean"], [0.4, 1.4])
    np.testing.assert_allclose(cache_data["sensor_1_last"], [0.6, 1.6])


def test_setup_names_the_history_file_that_fails_to_transform(
    reference_detector_class,
    reference_state_config_path,
    reference_history,
):
    """
    Check that an error raised by transform() during setup() names the history
    file that failed, and chains the original error.

    transform() is made to fail on the second history file, ``5678.h5``, and
    not the first, so the test shows that the error names the file that
    actually failed, not simply the first one processed.
    """
    class FailingDetector(reference_detector_class):
        def transform(self, signals):
            # Arbitrary condition, only met by the second history file (5678.h5), so that transform() fails on it
            if signals.value_of("sensor_0").mean() > 1.0:
                raise ValueError("invalid sample")
            return super().transform(signals)

    detector = FailingDetector(reference_state_config_path)

    with pytest.raises(RuntimeError, match="'5678.h5': invalid sample") as exc_info:
        detector.setup()
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_setup_requires_transform_with_reference_state(
    dummy_detector_class,
    reference_state_config_path,
    reference_history,
):
    detector = dummy_detector_class(reference_state_config_path)

    with pytest.raises(NotImplementedError, match=r"must implement transform\(\)"):
        detector.setup()
    assert not detector.reference_state.path.exists()


def test_setup_accepts_configuration_dict(
    reference_detector_class,
    reference_state_config,
    reference_state_config_path,
    reference_history,
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    detector = reference_detector_class(reference_state_config)
    detector.setup()

    state = read_json(detector.reference_state.path)
    assert state["config_hash"] == detector.config_hash

    # The same configuration read from a file reuses the cache
    cache_files = sorted((reference_history.parent / "cache").glob("*.npz"))
    before = {file.name: file.stat().st_mtime_ns for file in cache_files}

    detector = reference_detector_class(reference_state_config_path)
    detector.setup()

    after = {file.name: file.stat().st_mtime_ns for file in cache_files}
    assert after == before


def test_setup_rebuilds_cache_without_reference_state_file(
    reference_detector_class,
    reference_state_config_path,
    reference_history,
):
    """
    Check that setup() rebuilds every cache file when the cache exists but
    reference_state.json does not, since nothing then records which algorithm
    version built the cache.
    """
    detector = reference_detector_class(reference_state_config_path)
    detector.setup()
    detector.reference_state.path.unlink()

    class UpdatedDetector(reference_detector_class):
        __version__ = "0.0.2"

        def transform(self, signals):
            return {key: value + 10.0 for key, value in super().transform(signals).items()}

    detector = UpdatedDetector(reference_state_config_path)
    detector.setup()

    np.testing.assert_allclose(detector.cache_data["sensor_0_mean"], [10.4, 11.4])


def test_changing_check_mode_does_not_rewrite_cache_files(
    reference_detector_class,
    reference_state_config_path,
    reference_history,
):
    detector = reference_detector_class(reference_state_config_path)
    detector.setup()

    cache_files = sorted((reference_history.parent / "cache").glob("*.npz"))
    before = {file.name: file.stat().st_mtime_ns for file in cache_files}

    config = read_json(reference_state_config_path)
    config["reference_state"]["check"] = "full"
    write_json(config, reference_state_config_path)

    detector = reference_detector_class(reference_state_config_path)
    detector.setup()

    after = {file.name: file.stat().st_mtime_ns for file in cache_files}
    assert after == before


def test_full_check_does_not_rewrite_up_to_date_cache_files(
    reference_detector_class,
    reference_state_config_path,
    reference_history,
):
    config = read_json(reference_state_config_path)
    config["reference_state"]["check"] = "full"
    write_json(config, reference_state_config_path)

    detector = reference_detector_class(reference_state_config_path)
    detector.setup()

    cache_files = sorted((reference_history.parent / "cache").glob("*.npz"))
    before = {file.name: file_sha256(file) for file in cache_files}

    detector = reference_detector_class(reference_state_config_path)
    detector.setup()

    after = {file.name: file_sha256(file) for file in cache_files}
    assert after == before


def test_full_check_rejects_empty_history_without_writing(
    reference_detector_class,
    reference_state_config_path,
    reference_history,
):
    config = read_json(reference_state_config_path)
    config["reference_state"]["check"] = "full"
    write_json(config, reference_state_config_path)

    detector = reference_detector_class(reference_state_config_path)
    detector.setup()

    # Snapshot the reference state files, then remove every history sample
    state_files = [
        detector.reference_state.path,
        detector.reference_state.history.path,
        detector.reference_state.cache.path,
    ]
    before = {file: file.read_bytes() for file in state_files}
    for file in reference_history.glob("*.h5"):
        file.unlink()

    detector = reference_detector_class(reference_state_config_path)
    with pytest.raises(FileNotFoundError, match="contains no \\*.h5 files"):
        detector.setup()

    assert {file: file.read_bytes() for file in state_files} == before


def test_fast_check_rejects_empty_history_manifest(
    reference_detector_class,
    reference_state_config_path,
    reference_history,
):
    write_json({}, reference_history / "manifest.json")

    detector = reference_detector_class(reference_state_config_path)
    with pytest.raises(FileNotFoundError, match='lists no \\*.h5 files.*check="full"'):
        detector.setup()

    assert not detector.reference_state.path.exists()
    assert not detector.reference_state.cache.path.exists()
