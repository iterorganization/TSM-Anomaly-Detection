import numpy as np
import pytest

# Skip this module, instead of failing on the imports below, when the mag_power_supply extra is not installed
torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
pytest.importorskip("FrEIA")

from tsmadkit import AnomalyResult
from tsmadkit.signals import SignalSet
from tsmadalg.algorithms.mag_power_supply import MAGPowerSupply
from tsmadalg.algorithms.mag_power_supply.src.mag_ps_cinn.model import PsCINN


WINDOW_SIZE = 10
# MAGPowerSupply.setup() hardcodes 12 power supplies
POWER_SUPPLIES = [f"PS{i}" for i in range(12)]
TARGETS = [f"{ps}_out" for ps in POWER_SUPPLIES]
# detect() takes the first 12 context signals as commands and the next 12 as simulated voltages
CONTEXT = [f"{ps}_in" for ps in POWER_SUPPLIES] + [f"{ps}_sim" for ps in POWER_SUPPLIES]


def make_data(rng):
    """Build a window of WINDOW_SIZE random samples for every target and context signal."""
    return {
        "time": np.arange(WINDOW_SIZE, dtype=float),
        "values": {name: rng.normal(size=WINDOW_SIZE) for name in TARGETS + CONTEXT},
    }


@pytest.fixture
def model_files(tmp_path):
    """Write an untrained cINN checkpoint and identity normalization constants, and return their paths."""
    norms_path = tmp_path / "norms.npz"
    n = len(POWER_SUPPLIES)
    np.savez(
        norms_path,
        input_scale=np.ones(n),
        input_offset=np.zeros(n),
        output_scale=np.ones(n),
        output_offset=np.zeros(n),
    )

    torch.manual_seed(0)
    model = PsCINN(
        window_size=WINDOW_SIZE,
        num_coupling_blocks=1,
        hidden_layer_width=8,
        norm_file=str(norms_path),
    )
    # Store a relative path, like trained checkpoints do, so setup() must use the configured artifact instead
    model.hparams.norm_file = "norms.npz"

    # load_from_checkpoint() requires the Lightning version that wrote the checkpoint, to migrate older formats
    checkpoint_path = tmp_path / "cinn.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        },
        checkpoint_path,
    )
    return checkpoint_path, norms_path


@pytest.fixture
def config(model_files):
    """MAGPowerSupply configuration for the untrained cINN of `model_files`."""
    checkpoint_path, norms_path = model_files
    return {
        "name": "mag_power_supply",
        "model": {"source": "custom", "path": str(checkpoint_path)},
        "artifacts": [str(norms_path)],
        "parameters": {"device": "cpu", "nll_thresholds": [0.0] * len(TARGETS)},
        "signals": {"targets": TARGETS, "context": CONTEXT},
    }


@pytest.fixture
def detector(config):
    """MAGPowerSupply built from `config`, not set up yet."""
    return MAGPowerSupply(config)


def test_detect_after_setup(detector):
    """detect() returns a well-formed result once setup() has loaded the cINN."""
    detector.setup()
    # The cINN weights are float32, so the input signals must be too
    data = SignalSet(make_data(np.random.default_rng(0)), signal_spec=detector.signal_spec, dtype=np.float32)

    result = detector.detect(data)

    assert isinstance(result, AnomalyResult)
    assert isinstance(result.is_anomaly, bool)
    assert np.isfinite(result.scores["max_nll"])


def test_detect_flags_no_source_below_every_threshold(config):
    """detect() flags no anomaly and no source when every NLL threshold is infinite."""
    # No finite NLL exceeds +inf, so the outcome does not depend on what the untrained cINN computes
    config["parameters"]["nll_thresholds"] = [float("inf")] * len(TARGETS)
    detector = MAGPowerSupply(config)
    detector.setup()
    data = SignalSet(make_data(np.random.default_rng(0)), signal_spec=detector.signal_spec, dtype=np.float32)

    result = detector.detect(data)

    assert not result.is_anomaly
    assert result.sources is None


def test_detect_flags_every_source_above_every_threshold(config):
    """detect() flags an anomaly from every target signal when every NLL threshold is minus infinity."""
    # Every finite NLL exceeds -inf, whatever the untrained cINN computes
    config["parameters"]["nll_thresholds"] = [-float("inf")] * len(TARGETS)
    detector = MAGPowerSupply(config)
    detector.setup()
    data = SignalSet(make_data(np.random.default_rng(0)), signal_spec=detector.signal_spec, dtype=np.float32)

    result = detector.detect(data)

    assert result.is_anomaly
    assert result.sources == TARGETS
