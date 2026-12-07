import numpy as np

from src.features.integrated_frontend import build_integrated_features, mti_two_pulse


def test_mti_keeps_shape_and_removes_constant_component():
    t = np.arange(32, dtype=np.float32)
    roi = np.ones((32, 2), dtype=np.complex64) * (2.0 + 1.0j)
    roi[:, 0] += 0.1j * np.sin(t)
    out = mti_two_pulse(roi)
    assert out.shape == roi.shape
    assert np.allclose(out[1:, 1], 0.0)


def test_integrated_frontend_has_matched_time_frequency_outputs():
    rng = np.random.default_rng(4)
    t = np.arange(128, dtype=np.float32) / 20.0
    base = np.exp(1j * (0.25 * np.sin(2 * np.pi * 1.2 * t)))
    roi = np.stack([base * (1 + 0.02 * rng.normal(size=t.size)) for _ in range(3)], axis=1)
    bundle = build_integrated_features(roi, sampling_rate_hz=20.0)
    assert bundle["x_time"].shape == (7, 128)
    assert bundle["x_freq"].shape == (7, 65)
    assert np.isfinite(bundle["x_time"]).all()
    assert np.isfinite(bundle["x_freq"]).all()
    assert bundle["meta"]["frontend"].startswith("MTI -> EDACM")


def test_real_phase_cannot_be_used_as_complex_roi():
    import pytest
    with pytest.raises(ValueError, match="complex"):
        build_integrated_features(np.ones((128, 2)), sampling_rate_hz=10)


def test_complex_window_inference_uses_the_native_time_axis():
    import pytest
    torch = pytest.importorskip("torch")
    from src.inference.cycle_distribution import complex_window_inputs, predict_complex_window
    from src.models.cycle_distribution import CycleDistribution
    roi = np.ones((384, 2), dtype=np.complex64)
    bundle = complex_window_inputs(roi, 30)
    assert bundle["x_time"].shape == (7, 128)
    assert bundle["freq_hz"][-1] == 5
    with pytest.raises(ValueError, match="12.8-second"):
        complex_window_inputs(roi, 20)
    model = CycleDistribution()
    result = predict_complex_window(model, roi, 30)
    assert torch.min(model.grid).item() <= result <= torch.max(model.grid).item()
