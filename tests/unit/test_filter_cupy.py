"""SOS filtering of CuPy (CUDA) arrays: Butterworth and Butterworth zero-phase.

Skipped unless CuPy and a CUDA device are available. SOS cascades on CuPy run
in :func:`~ezmsg.sigproc.util.sosfilt_cupy_cuda.sosfilt_cupy`, which is
bit-identical to scipy in float64; float32 input comes back as float32, as on
the other device backends.
"""

from __future__ import annotations

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray, LinearAxis

from ezmsg.sigproc.butterworthfilter import ButterworthFilterSettings, ButterworthFilterTransformer
from ezmsg.sigproc.butterworthzerophase import ButterworthZeroPhaseSettings, ButterworthZeroPhaseTransformer
from ezmsg.sigproc.filter import FilterSettings, FilterTransformer

FS = 1000.0


@pytest.fixture(scope="module")
def cp():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:  # noqa: BLE001 - no driver
        pytest.skip("no CUDA device")
    return cupy


def _signal(dtype, n: int = 5000, n_ch: int = 6) -> np.ndarray:
    # A DC offset, so the edge-scaled start-up state is exercised.
    return (10 * np.random.default_rng(0).standard_normal((n, n_ch)) + 3).astype(dtype)


def _stream(proc, x, xp, chunk: int = 700) -> list:
    outs = []
    for s in range(0, len(x), chunk):
        msg = AxisArray(
            data=xp.asarray(x[s : s + chunk]),
            dims=["time", "ch"],
            axes={"time": LinearAxis(offset=s / FS, gain=1 / FS)},
            key="test_filter_cupy",
        )
        outs.append(proc(msg).data)
    return outs


BUTTER = [
    dict(order=4, cuton=1.0, cutoff=300.0, coef_type="sos"),
    dict(order=8, cutoff=50.0, coef_type="sos"),
    dict(order=2, cuton=5.0, coef_type="sos"),
]


@pytest.mark.parametrize("kw", BUTTER)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_butterworth_cupy_matches_numpy(cp, kw, dtype):
    x = _signal(dtype)
    y_np = np.concatenate(_stream(ButterworthFilterTransformer(ButterworthFilterSettings(**kw)), x, np))
    proc = ButterworthFilterTransformer(ButterworthFilterSettings(**kw))
    outs = _stream(proc, x, cp)
    assert all(isinstance(o, cp.ndarray) and o.dtype == dtype for o in outs)
    assert isinstance(proc.state.filter.state.zi, cp.ndarray)
    # numpy promotes to float64; the CuPy path computes in float64 and returns the input's dtype.
    np.testing.assert_array_equal(np.concatenate([cp.asnumpy(o) for o in outs]), y_np.astype(dtype))


def test_sos_coefficient_swap_takes_effect_on_cupy(cp):
    """A same-shape coefficient update keeps the state but must filter with the new coefficients."""
    import scipy.signal as sps

    sos_a = sps.butter(4, 50, fs=FS, output="sos")
    sos_b = sps.butter(4, 200, fs=FS, output="sos")
    x = _signal(np.float64, n=2000)

    def run(xp):
        f = FilterTransformer(FilterSettings(coefs=sos_a, coef_type="sos"))
        first = _stream(f, x[:1000], xp, chunk=1000)
        f.update_coefficients(sos_b)
        return first + _stream(f, x[1000:], xp, chunk=1000)

    y_np = np.concatenate(run(np))
    y_cp = np.concatenate([cp.asnumpy(o) for o in run(cp)])
    np.testing.assert_array_equal(y_cp, y_np)


@pytest.mark.parametrize("kw", BUTTER)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_butterworth_zero_phase_cupy_matches_numpy(cp, kw, dtype):
    x = _signal(dtype)
    y_np = np.concatenate(_stream(ButterworthZeroPhaseTransformer(ButterworthZeroPhaseSettings(**kw)), x, np))
    outs = _stream(ButterworthZeroPhaseTransformer(ButterworthZeroPhaseSettings(**kw)), x, cp)
    assert all(isinstance(o, cp.ndarray) and o.dtype == dtype for o in outs)
    y_cp = np.concatenate([cp.asnumpy(o) for o in outs])
    if dtype == np.float64:
        np.testing.assert_array_equal(y_cp, y_np)
    else:
        # The forward pass hands float32 to the backward pass, where numpy keeps float64.
        np.testing.assert_allclose(y_cp, y_np, rtol=0, atol=1e-6 * np.abs(y_np).max())
