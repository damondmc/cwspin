from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import lalpulsar as _lalpulsar
import numpy as np
import pytest
from pydantic import ValidationError

from cwspin import Config, Signal, read_params, sample_signals, write_params

from .conftest import make_generator

lalpulsar: Any = _lalpulsar


def test_sft_label_checked(config_dict: dict[str, Any]) -> None:
    config_dict["output"]["sft_label"] = "sim_{idx}"  # underscore is not allowed in SFT descriptions
    with pytest.raises(ValidationError, match="alphanumeric"):
        Config.model_validate(config_dict)
    config_dict["output"]["sft_label"] = "simCW"  # no index with several signals
    with pytest.raises(ValidationError, match="idx"):
        Config.model_validate(config_dict)


def test_healing_factor_range_checked(config_dict: dict[str, Any]) -> None:
    config_dict["glitch"]["healing_factor"] = [0.0, 2.0]
    with pytest.raises(ValidationError, match="healing_factor"):
        Config.model_validate(config_dict)


@pytest.mark.parametrize(
    ("section", "name", "value", "match"),
    [
        ("source", "h0", [0.0, 1e-25], "h0"),
        ("wandering", "sigma", [0.0, 1e-9], "sigma"),
        ("source", "cosi", [0.0, 1.5], "cosi"),
        ("source", "f1dot", [-1e-9, -1e-8], "lo <= hi"),
        ("glitch", "tau", [2.0, 1.0], "lo <= hi"),
        ("glitch", "dnu_nu", [-1e-6, 1e-6], "dnu_nu"),
    ],
)
def test_ranges_checked(config_dict: dict[str, Any], section: str, name: str, value: list[float], match: str) -> None:
    config_dict[section][name] = value
    with pytest.raises(ValidationError, match=match):
        Config.model_validate(config_dict)


def test_each_signal_gets_its_own_walk(config: Config) -> None:
    walks = [s.wandering for s in sample_signals(config, np.random.default_rng(0)) if s.wandering]
    assert len({w.seed for w in walks}) == config.source.n_signals
    for w in walks:
        assert config.wandering.gamma[0] <= w.gamma <= config.wandering.gamma[1]
        assert config.wandering.sigma[0] <= w.sigma <= config.wandering.sigma[1]


def test_h0_and_sigma_are_log_uniform(config_dict: dict[str, Any]) -> None:
    config_dict["source"] |= {"n_signals": 2000, "h0": [1e-26, 1e-24]}
    config_dict["wandering"]["sigma"] = [1e-11, 1e-9]
    signals = sample_signals(Config.model_validate(config_dict), np.random.default_rng(0))
    for log_values, low in (
        (np.log10([s.h0 for s in signals]), -26),
        (np.log10([s.wandering.sigma for s in signals if s.wandering]), -11),
    ):
        counts, _ = np.histogram(log_values, bins=4, range=(low, low + 2))
        assert counts.sum() == 2000
        assert np.allclose(counts, 500, atol=100)  # five standard deviations


@pytest.mark.parametrize("sigma", [0.0, 3e-10])
def test_equal_ends_fix_the_value(config_dict: dict[str, Any], sigma: float) -> None:
    config_dict["source"]["h0"] = [3e-26, 3e-26]
    config_dict["wandering"]["sigma"] = [sigma, sigma]
    for s in sample_signals(Config.model_validate(config_dict), np.random.default_rng(0)):
        assert s.h0 == 3e-26
        assert s.wandering is not None and s.wandering.sigma == sigma


def test_sampling_is_reproducible_and_round_trips(config: Config, tmp_path: Path) -> None:
    a = sample_signals(config, np.random.default_rng(config.seed))
    b = sample_signals(config, np.random.default_rng(config.seed))
    assert a == b
    assert len(a) == config.source.n_signals
    assert all(len(s.glitches) == 1 for s in a)
    path = tmp_path / "p.json"
    write_params(a, path)
    assert read_params(path) == a


def test_evenly_spaced_tglitch(config_dict: dict[str, Any]) -> None:
    config_dict["glitch"]["tglitch"] = [0.0, 1.0]
    config_dict["glitch"]["evenly_spaced_tglitch"] = True
    config_dict["glitch"]["n_per_signal"] = 3
    signals = sample_signals(Config.model_validate(config_dict), np.random.default_rng(0))
    epochs = [[g.tglitch for g in s.glitches] for s in signals]
    assert np.allclose(epochs, [[0.0, 0.5, 1.0]] * len(signals))


@pytest.mark.parametrize(
    ("header", "configured", "expect"),
    [
        (("tukey", 0.001), ("tukey", 0.001), nullcontext()),
        (("tukey", 0.0003), ("tukey", 0.0003), nullcontext()),  # header stores window_param to 1/5000
        (("tukey", 0.001), ("hann", 0.0), pytest.raises(ValidationError, match="window")),
        (("unknown", 0.0), ("tukey", 0.001), pytest.raises(ValidationError, match="set_sft_window")),
    ],
)
def test_real_data_window_checked(
    config_dict: dict[str, Any],
    signal: Signal,
    timestamps: np.ndarray,
    tmp_path: Path,
    header: tuple[str, float],
    configured: tuple[str, float],
    expect: AbstractContextManager[Any],
) -> None:
    generator, _, _, _ = make_generator(signal, timestamps)
    spec = lalpulsar.SFTFilenameSpec()
    spec.path = str(tmp_path)
    spec.window_type, spec.window_param = header
    lalpulsar.WriteSFTVector2StandardFile(
        generator.sft_vector(timestamps, 1e-22, np.random.default_rng(0)), spec, "x", True
    )
    obs = config_dict["observation"]
    obs["ifos"], obs["noise"] = ["H1"], {"kind": "real", "sft_glob": str(tmp_path / "*.sft")}
    obs["window_type"], obs["window_param"] = configured
    with expect:
        Config.model_validate(config_dict)
