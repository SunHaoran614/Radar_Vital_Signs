"""First-point-compatible frontend for the second research point.

The frontend keeps the published signal-processing idea explicit while making
the cross-domain representation deterministic.  It accepts a slow-time
complex ROI with shape ``(frames, cells)``.  MTI is applied before EDACM,
then HR-AdaVMD produces matched time and frequency inputs for a deep reader.
No labels or target-domain references are accepted by this module.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from src.features.edacm import edacm_phase, zscore_1d
from src.features.hr_adavmd import hr_adavmd_decompose


def mti_two_pulse(roi: np.ndarray) -> np.ndarray:
    """Apply the two-pulse slow-time MTI canceller to a complex ROI."""

    x = np.asarray(roi, dtype=np.complex64)
    if x.ndim != 2:
        raise ValueError("roi must have shape (frames, cells)")
    if x.shape[0] < 2:
        return np.zeros_like(x)
    return np.concatenate((np.zeros_like(x[:1]), np.diff(x, axis=0)), axis=0)


def _frequency_features(modes: np.ndarray, sampling_rate_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    n = modes.shape[-1]
    window = np.hanning(n).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(modes * window[None, :], axis=-1)).astype(np.float32)
    features = np.stack([zscore_1d(row) for row in np.log1p(spectrum)], axis=0)
    return features, np.fft.rfftfreq(n, d=1.0 / sampling_rate_hz).astype(np.float32)


def build_integrated_features(
    roi: np.ndarray,
    sampling_rate_hz: float,
    *,
    apply_mti: bool = True,
    mode_count: int = 7,
    hr_band_hz: Tuple[float, float] = (0.75, 2.5),
    vmd_init_profile: str = "legacy",
) -> Dict[str, Any]:
    """Build time/frequency inputs for the cross-domain deep reader.

    Cells are averaged only after EDACM.  This preserves the first-point phase
    construction while making the tensor shape independent of cell count.
    """

    x = np.asarray(roi, dtype=np.complex64)
    if x.ndim != 2 or x.shape[0] < 8 or x.shape[1] < 1:
        raise ValueError("roi must be (frames, cells) with at least eight frames")
    if not np.iscomplexobj(roi) or not np.isfinite(x).all():
        raise ValueError("finite complex ROI required")
    if not 0 < hr_band_hz[0] < hr_band_hz[1] <= sampling_rate_hz / 2:
        raise ValueError("heart-rate band must lie below Nyquist")
    filtered = mti_two_pulse(x) if apply_mti else x
    phase = np.stack([edacm_phase(filtered[:, i]) for i in range(filtered.shape[1])], axis=0)
    fused = zscore_1d(np.mean(phase, axis=0))
    modes, vmd_meta = hr_adavmd_decompose(
        fused, k=mode_count, sampling_rate_hz=sampling_rate_hz,
        hr_band_hz=hr_band_hz, init_profile=vmd_init_profile,
    )
    frequency, freq_hz = _frequency_features(modes, sampling_rate_hz)
    return {
        "x": modes,
        "x_time": modes.astype(np.float32),
        "x_freq": frequency.astype(np.float32),
        "freq_hz": freq_hz,
        "meta": {
            "frontend": "MTI -> EDACM -> cell mean -> HR-AdaVMD -> time/frequency",
            "sampling_rate_hz": float(sampling_rate_hz),
            "apply_mti": bool(apply_mti),
            "cell_count": int(x.shape[1]),
            "mode_count": int(mode_count),
            **vmd_meta,
        },
    }
