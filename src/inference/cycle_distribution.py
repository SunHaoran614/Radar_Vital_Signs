"""Window-level BPM inference using the 12.8-second integrated complex-ROI protocol."""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import resample_poly

from src.features.integrated_frontend import build_integrated_features
from src.models.cycle_distribution import CycleDistribution


def complex_window_inputs(roi: np.ndarray, native_rate_hz: float) -> dict:
    """Map a native 10, 20 or 30 Hz ROI to seven 10 Hz modes and their spectra."""
    roi = np.asarray(roi)
    if native_rate_hz not in (10, 20, 30):
        raise ValueError("expected 10, 20 or 30 Hz")
    if roi.ndim != 2 or len(roi) != round(12.8 * native_rate_hz):
        raise ValueError("expected a 12.8-second frame-by-cell ROI")
    if not np.iscomplexobj(roi):
        raise ValueError("expected complex radar cells")
    if native_rate_hz != 10:
        roi = resample_poly(roi, 1, int(native_rate_hz // 10), axis=0)
    return build_integrated_features(roi, sampling_rate_hz=10)


@torch.inference_mode()
def predict_complex_window(model: CycleDistribution, roi: np.ndarray, native_rate_hz: float) -> float:
    inputs = complex_window_inputs(roi, native_rate_hz)
    device = model.grid.device
    model.eval()
    time = torch.from_numpy(inputs["x_time"]).unsqueeze(0).to(device)
    frequency = torch.from_numpy(inputs["x_freq"]).unsqueeze(0).to(device)
    return model(time, frequency).item()
