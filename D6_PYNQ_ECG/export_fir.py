"""Generate the 360 Hz FIR coefficients for the shared C++/HLS detector."""
from pathlib import Path

import numpy as np
from scipy.signal import firwin


def main():
    target = Path(__file__).resolve().parent / "hls" / "qrs_coeffs.hpp"
    coefficients = firwin(65, [6, 20], pass_zero=False, fs=360, window="hamming")
    integers = np.rint(coefficients * (1 << 15)).astype(int)
    rows = [", ".join(map(str, integers[i:i + 10])) for i in range(0, len(integers), 10)]
    target.write_text(
        "#ifndef D6_QRS_COEFFS_HPP\n#define D6_QRS_COEFFS_HPP\n\n"
        "static constexpr int kFirQ15[65] = {\n    "
        + ",\n    ".join(rows)
        + "\n};\n\n#endif\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
