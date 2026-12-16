"""The CUDA SOS kernel is a drop-in for scipy.signal.sosfilt on CuPy arrays.

Skipped unless CuPy and a CUDA device are available. The kernel runs scipy's
DF-II-T recurrence in scipy's order with FMA contraction off, so every
comparison here is exact, not approximate.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.signal as sps

from ezmsg.sigproc.adaptive_lnc import design_lnc_sos


@pytest.fixture(scope="module")
def cp():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:  # noqa: BLE001 - no driver
        pytest.skip("no CUDA device")
    return cupy


@pytest.fixture(scope="module")
def sosfilt_cupy(cp):
    from ezmsg.sigproc.util.sosfilt_cupy_cuda import sosfilt_cupy

    return sosfilt_cupy


def _lnc_sos(n_harm: int, fs: float = 10000.0) -> np.ndarray:
    return design_lnc_sos(2 * np.pi * 60.01 / fs, 2 / (0.3 * fs), n_harm)


@pytest.mark.parametrize("in_dtype", [np.float32, np.float64])
def test_lnc_cascade_bit_identical(cp, sosfilt_cupy, in_dtype):
    """85 near-unit-circle notches (poles at radius ~0.9997), with a non-zero zi."""
    rng = np.random.default_rng(0)
    sos = _lnc_sos(85)
    x = (30 * rng.standard_normal((4000, 37))).astype(in_dtype)
    zi = rng.standard_normal((85, 2, 37))
    y_ref, zf_ref = sps.sosfilt(sos, x, axis=0, zi=zi)
    y, zf = sosfilt_cupy(cp.asarray(sos), cp.asarray(x), axis=0, zi=cp.asarray(zi))
    assert isinstance(y, cp.ndarray) and y.dtype == cp.float64
    np.testing.assert_array_equal(cp.asnumpy(y), y_ref)
    np.testing.assert_array_equal(cp.asnumpy(zf), zf_ref)


@pytest.mark.parametrize("n_sections", [1, 2, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 64, 100])
def test_section_counts_across_lane_boundaries(cp, sosfilt_cupy, n_sections):
    """Sections are split over a group of 1-32 lanes, several channels to a warp when they are few; any count gives
    scipy's result. 37 channels leave the last warp partly empty for every group size."""
    rng = np.random.default_rng(n_sections)
    sos = np.tile(_lnc_sos(3), (n_sections // 3 + 1, 1))[:n_sections]
    x = rng.standard_normal((1500, 37))
    zi = rng.standard_normal((n_sections, 2, 37))
    y_ref, zf_ref = sps.sosfilt(sos, x, axis=0, zi=zi)
    y, zf = sosfilt_cupy(sos, cp.asarray(x), axis=0, zi=zi)
    np.testing.assert_array_equal(cp.asnumpy(y), y_ref)
    np.testing.assert_array_equal(cp.asnumpy(zf), zf_ref)


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_any_axis_nd(cp, sosfilt_cupy, axis):
    rng = np.random.default_rng(1)
    sos = sps.butter(4, [300, 3000], "bandpass", fs=30000, output="sos")
    x = rng.standard_normal((6, 2000, 3))
    zshape = list(x.shape)
    zshape[axis] = 2
    zi = rng.standard_normal((sos.shape[0],) + tuple(zshape))
    y_ref, zf_ref = sps.sosfilt(sos, x, axis=axis, zi=zi)
    y, zf = sosfilt_cupy(sos, cp.asarray(x), axis=axis, zi=cp.asarray(zi))
    np.testing.assert_array_equal(cp.asnumpy(y), y_ref)
    np.testing.assert_array_equal(cp.asnumpy(zf), zf_ref)


def test_without_zi_returns_only_y(cp, sosfilt_cupy):
    x = np.random.default_rng(2).standard_normal(3000)
    sos = sps.butter(2, 100, fs=1000, output="sos")
    y = sosfilt_cupy(sos, cp.asarray(x))
    np.testing.assert_array_equal(cp.asnumpy(y), sps.sosfilt(sos, x))


def test_streaming_matches_one_shot_and_leaves_zi_alone(cp, sosfilt_cupy):
    """State carried across chunks of any size gives the one-shot result; the caller's zi is not modified."""
    rng = np.random.default_rng(3)
    sos = _lnc_sos(10)
    x = cp.asarray(rng.standard_normal((5000, 8)))
    zi0 = cp.zeros((10, 2, 8))
    y_all, _ = sosfilt_cupy(sos, x, axis=0, zi=zi0)
    z, outs, start = zi0, [], 0
    for size in [1, 7, 174, 1000, 3818]:
        y, z = sosfilt_cupy(sos, x[start : start + size], axis=0, zi=z)
        outs.append(y)
        start += size
    np.testing.assert_array_equal(cp.asnumpy(cp.concatenate(outs)), cp.asnumpy(y_all))
    assert not cp.any(zi0)


def test_rejects_bad_zi_shape(cp, sosfilt_cupy):
    with pytest.raises(ValueError, match="zi must have shape"):
        sosfilt_cupy(_lnc_sos(2), cp.zeros((100, 4)), axis=0, zi=cp.zeros((2, 4, 2)))
