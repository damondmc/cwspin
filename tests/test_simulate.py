import json
from pathlib import Path
from typing import Any

import lalpulsar as _lalpulsar
import numpy as np
import pytest

from cwspin import Config, Signal, sample_signals, write_params
from cwspin.simulate import load_timestamps, run_simulation

from .conftest import TREF, TSFT, make_generator

lalpulsar: Any = _lalpulsar


def test_timestamps_required_per_ifo(config: Config, tmp_path: Path) -> None:
    (tmp_path / "timestamps.json").write_text(json.dumps({"H1": [TREF]}))
    with pytest.raises(ValueError, match="L1"):
        load_timestamps(config)


@pytest.mark.parametrize("bins", [[], [0, 2, 1], [0, 1, 1], [0, 1.0001]])
def test_start_times_checked(config: Config, tmp_path: Path, bins: list[float]) -> None:
    stamps = [TREF + TSFT * b for b in bins]
    (tmp_path / "timestamps.json").write_text(json.dumps({"H1": stamps, "L1": stamps}))
    with pytest.raises(ValueError, match="strictly increasing|valid integer"):
        load_timestamps(config)


def test_run_simulation_writes_one_merged_file_per_ifo(config: Config, tmp_path: Path) -> None:
    h1_timestamps = TREF + TSFT * np.arange(4)
    l1_timestamps = TREF + TSFT * np.arange(3)
    timestamps_json = {"H1": h1_timestamps.tolist(), "L1": l1_timestamps.tolist()}
    (tmp_path / "timestamps.json").write_text(json.dumps(timestamps_json))
    signals = sample_signals(config, np.random.default_rng(config.seed))
    write_params(signals, config.params_file)

    run_simulation(config)

    for signal in signals:
        sft_dir = config.sft_dir(signal.idx)
        assert [f.name[:5] for f in sorted(sft_dir.glob("*.sft"))] == ["H-4_H", "L-3_L"]
        sfts = lalpulsar.LoadSFTs(lalpulsar.SFTdataFind(str(sft_dir / "H-*.sft"), None), -1, -1)
        assert sfts.length == 4
        assert [float(sfts.data[k].epoch) for k in range(4)] == list(h1_timestamps)
        first = sfts.data[0]
        band_max = first.f0 + first.deltaF * first.data.length
        for t in (h1_timestamps[0], h1_timestamps[-1] + TSFT):
            observed = signal.f0 + signal.f1dot * (t - TREF)
            assert first.f0 < observed < band_max

    with pytest.raises(FileExistsError, match="already has SFTs"):
        run_simulation(config)


@pytest.mark.parametrize("band_edges", [[98.0, 103.0], [98.0, 100.0, 103.0]])  # one file, split into two bands
def test_injection_adds_signal_to_real_data(
    config_dict: dict[str, Any], signal: Signal, timestamps: np.ndarray, tmp_path: Path, band_edges: list[float]
) -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(scale=1e-24, size=(len(timestamps), 5 * 1800, 2)) @ [1, 1j]
    for low, high in zip(band_edges[:-1], band_edges[1:], strict=True):
        first, last = round((low - 98) * TSFT), round((high - 98) * TSFT)
        sfts = lalpulsar.CreateSFTVector(len(timestamps), last - first)
        for k, timestamp in enumerate(timestamps):
            sft = sfts.data[k]
            sft.name, sft.epoch, sft.f0, sft.deltaF = "H1", timestamp, low, 1 / TSFT
            sft.data.data = data[k, first:last].astype(np.complex64)
        spec = lalpulsar.SFTFilenameSpec()
        spec.path, spec.window_type, spec.window_param = str(tmp_path), "tukey", 0.001
        spec.privMisc = f"from{low:.0f}"
        lalpulsar.WriteSFTVector2StandardFile(sfts, spec, "x", True)
    obs = config_dict["observation"]
    obs["ifos"], obs["noise"] = ["H1"], {"kind": "real", "sft_glob": str(tmp_path / "*.sft")}
    config = Config.model_validate(config_dict)
    signal.h0 = 3e-25
    write_params([signal], config.params_file)

    run_simulation(config)

    output = lalpulsar.LoadSFTs(lalpulsar.SFTdataFind(str(config.sft_dir(0) / "*.sft"), None), -1, -1)
    generator, fmin, fmax, _ = make_generator(signal, timestamps)
    signal_sfts = generator.sft_vector(timestamps, 0.0, np.random.default_rng(0))
    first, last = round((fmin - 98) * TSFT), round((fmax - 98) * TSFT)
    assert output.length == len(timestamps)
    for k in range(output.length):
        expected = data[k, first:last] + signal_sfts.data[k].data.data[:-1]
        assert np.allclose(output.data[k].data.data, expected, rtol=0, atol=1e-6 * np.abs(expected).max())
