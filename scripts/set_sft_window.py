"""Record the window in the headers of SFTs that lack one, e.g. those from lalpulsar_WriteSFTsfromSFDBs.

cwspin injects with the data's window and reads it from the SFT headers. The given window is first checked against
the data: neighbouring SFT bins of noise are correlated by an amount set by the window shape.

    python scripts/set_sft_window.py '/path/to/*.sft' /path/to/out --window-type tukey --window-param 0.5
"""

import argparse
from pathlib import Path
from typing import Any

import lal as _lal
import lalpulsar as _lalpulsar
import numpy as np

lal: Any = _lal
lalpulsar: Any = _lalpulsar


def adjacent_bin_correlation(sfts: list) -> float:
    x = np.array([sft.data.data for sft in sfts])
    return float(np.vdot(x[:, 1:], x[:, :-1]).real / np.vdot(x, x).real)


def expected_correlation(window_type: str, window_param: float, n: int = 4096) -> float:
    w2 = np.array(lal.CreateNamedREAL8Window(window_type, window_param, n).data.data) ** 2
    return float(np.sum(w2 * np.cos(2 * np.pi * np.arange(n) / n)) / np.sum(w2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sft_glob")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--window-type", required=True)
    parser.add_argument("--window-param", type=float, default=0.0)
    parser.add_argument("--label", default="windowed", help="SFT file description, A-Za-z0-9 only")
    parser.add_argument("--force", action="store_true", help="write even if the noise disagrees with the window")
    args = parser.parse_args()

    catalog = lalpulsar.SFTdataFind(args.sft_glob, None)
    multi = lalpulsar.LoadMultiSFTs(catalog, -1, -1)
    expected = expected_correlation(args.window_type, args.window_param)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sfts in multi.data:
        ifo = sfts.data[0].name
        measured = adjacent_bin_correlation([sfts.data[k] for k in range(min(sfts.length, 16))])
        print(f"{ifo}: {sfts.length} SFTs, adjacent-bin correlation {measured:+.3f}, window predicts {expected:+.3f}")
        if abs(measured - expected) > 0.02 and not args.force:  # strong lines in the band can bias this
            raise SystemExit(f"{ifo}: noise does not look {args.window_type}({args.window_param})-windowed.")
        spec = lalpulsar.SFTFilenameSpec()
        spec.path = str(args.out_dir)
        spec.window_type = args.window_type
        spec.window_param = args.window_param
        spec.privMisc = args.label
        lalpulsar.WriteSFTVector2StandardFile(sfts, spec, f"window set by set_sft_window.py from {args.sft_glob}", True)


if __name__ == "__main__":
    main()
