import re
from pathlib import Path
from typing import Annotated, Any, Literal

import lalpulsar as _lalpulsar
import numpy as np
import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

lalpulsar: Any = _lalpulsar


def _check_order(value: tuple[float, float]) -> tuple[float, float]:
    if not value[0] <= value[1]:
        raise ValueError("range must satisfy lo <= hi.")
    return value


Range = Annotated[tuple[float, float], AfterValidator(_check_order)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceConfig(Strict):
    n_signals: int = Field(gt=0)
    h0: Range  # persistent strain, drawn log-uniformly
    distance_kpc: float = Field(gt=0)
    moment_of_inertia: float = Field(gt=0)  # kg m^2
    freq: Range
    f1dot: Range
    f2dot: Range
    f3dot: Range
    f4dot: Range
    phi0: Range
    psi: Range
    cosi: Range
    alpha: float
    delta: float

    @model_validator(mode="after")
    def _check(self) -> "SourceConfig":
        if self.h0[0] <= 0:
            raise ValueError("'h0' must be positive.")
        if self.cosi[0] < -1 or self.cosi[1] > 1:
            raise ValueError("'cosi' range must be within [-1, 1].")
        return self


class GlitchConfig(Strict):
    n_per_signal: int = Field(ge=0)
    tglitch: tuple[float, float]  # fraction of the observation span
    dnu_nu: Range
    dnu1_nu1: Range
    healing_factor: tuple[float, float]
    tau: Range  # seconds
    evenly_spaced_tglitch: bool

    @model_validator(mode="after")
    def _check(self) -> "GlitchConfig":
        for name in ("tglitch", "healing_factor"):
            lo, hi = getattr(self, name)
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(f"'{name}' range must satisfy 0 <= lo <= hi <= 1.")
        if self.tau[0] <= 0:
            raise ValueError("'tau' must be positive.")
        if self.dnu_nu[0] < 0 and self.healing_factor[1] > 0:
            raise ValueError("'dnu_nu' must be >= 0 when 'healing_factor' > 0.")
        return self


class WanderingConfig(Strict):
    gamma: tuple[float, float]  # 1/s
    sigma: tuple[float, float]  # Hz s^-1/2, drawn log-uniformly
    t_step: float = Field(gt=0)  # seconds

    @model_validator(mode="after")
    def _check(self) -> "WanderingConfig":
        if not 0 < self.gamma[0] <= self.gamma[1]:
            raise ValueError("'gamma' range must satisfy 0 < lo <= hi.")
        if self.sigma != (0, 0) and not 0 < self.sigma[0] <= self.sigma[1]:
            raise ValueError("'sigma' range must satisfy 0 < lo <= hi, or be [0, 0] for no wandering.")
        return self


class GaussianNoise(Strict):
    kind: Literal["gaussian"]
    sqrtSX: float = Field(gt=0)
    timestamps: Path  # {"H1": [GPS start times], "L1": [...]}


class RealData(Strict):
    kind: Literal["real"]
    sft_glob: str  # SFT files to inject into; IFO is selected from the SFT headers, timestamps come from them


class ObservationConfig(Strict):
    ifos: list[str] = Field(min_length=1)
    tref: float
    Tsft: float = Field(gt=0)
    noise: GaussianNoise | RealData = Field(discriminator="kind")
    dt_wf: float = Field(gt=0)
    window_type: str  # for real data: the data's window
    window_param: float

    @model_validator(mode="after")
    def _check_real_data(self) -> "ObservationConfig":
        if self.noise.kind == "real":
            for ifo in self.ifos:
                check_real_sfts(self.noise.sft_glob, ifo, self)
        return self


def real_sft_catalog(sft_glob: str, ifo: str) -> Any:
    constraints = lalpulsar.SFTConstraints()
    constraints.detector = ifo
    catalog = lalpulsar.SFTdataFind(sft_glob, constraints)
    if catalog.length == 0:
        raise ValueError(f"No {ifo} SFTs match {sft_glob}.")
    return catalog


def check_real_sfts(sft_glob: str, ifo: str, obs: ObservationConfig) -> None:
    """Tsft and window must be the data's: LAL normalises SFTs by the window RMS, so a signal injected with another
    window than the data's is mis-calibrated (by up to ~20%)."""
    catalog = real_sft_catalog(sft_glob, ifo)
    tsft = 1.0 / catalog.data[0].header.deltaF
    if tsft != obs.Tsft:
        raise ValueError(f"{ifo} SFTs have Tsft={tsft} s but config says {obs.Tsft} s.")
    windows = {(d.window_type, d.window_param) for d in catalog.data}
    # the header stores window_param to 1/5000
    if any(t != obs.window_type or not np.isclose(p, obs.window_param, rtol=0, atol=2e-4) for t, p in windows):
        raise ValueError(
            f"{ifo} SFTs have windows {sorted(windows)} but config says {obs.window_type}({obs.window_param}). "
            "Record the window of SFTs without one (e.g. from SFDB) with scripts/set_sft_window.py."
        )


class OutputConfig(Strict):
    dir: Path
    params_file: str
    sft_label: str


class Config(Strict):
    output: OutputConfig
    seed: int
    n_cpu: int = Field(gt=0)
    source: SourceConfig
    glitch: GlitchConfig
    wandering: WanderingConfig
    observation: ObservationConfig

    @model_validator(mode="after")
    def _check(self) -> "Config":
        label = self.output.sft_label
        if self.source.n_signals > 1 and "{idx}" not in label:
            raise ValueError("'sft_label' must contain {idx} when n_signals > 1.")
        if not re.fullmatch(r"[A-Za-z0-9]+", label.format(idx=0)):
            raise ValueError("'sft_label' must be alphanumeric: LAL SFT file descriptions allow only A-Za-z0-9.")
        return self

    @property
    def params_file(self) -> Path:
        return self.output.dir / self.output.params_file

    def sft_label(self, idx: int) -> str:
        return self.output.sft_label.format(idx=idx)

    def sft_dir(self, idx: int) -> Path:
        return self.output.dir / self.sft_label(idx)


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        return Config.model_validate(yaml.safe_load(f))
