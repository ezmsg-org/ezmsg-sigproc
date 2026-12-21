from dataclasses import replace as dc_replace

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray

from ezmsg.sigproc.ewma import (
    EWMASettings,
    EWMATransformer,
    _alpha_from_tau,
    _tau_from_alpha,
    ewma_step,
)
from tests.helpers.empty_time import check_empty_result, check_state_not_corrupted, make_empty_msg, make_msg
from tests.helpers.util import requires_mlx


def test_tc_from_alpha():
    # np.log(1-0.6) = -dt / tau
    alpha = 0.6
    dt = 0.01
    tau = 0.010913566679372915
    assert np.isclose(_tau_from_alpha(alpha, dt), tau)
    assert np.isclose(_alpha_from_tau(tau, dt), alpha)


def test_ewma():
    time_constant = 0.010913566679372915
    fs = 100.0
    alpha = _alpha_from_tau(time_constant, 1 / fs)
    n_times = 100
    n_ch = 32
    n_feat = 4
    data = np.arange(1, n_times * n_ch * n_feat + 1, dtype=float).reshape(n_times, n_ch, n_feat)
    msg = AxisArray(
        data=data,
        dims=["time", "ch", "feat"],
        axes={
            "time": AxisArray.TimeAxis(fs=fs),
            "ch": AxisArray.CoordinateAxis(data=np.arange(n_ch).astype(str), dims=["ch"]),
            "feat": AxisArray.CoordinateAxis(data=np.arange(n_feat), dims=["feat"]),
        },
    )

    # Expected: bias-corrected EWMA (zero-init recursion divided by
    # 1-(1-alpha)^t), i.e. the exact exponentially-weighted average of the
    # samples seen so far. The first output equals the first sample.
    raw = np.zeros_like(data)
    prev = np.zeros_like(data[0])
    for ix, dat in enumerate(data):
        prev = ewma_step(dat, prev, alpha)
        raw[ix] = prev
    t = np.arange(1, n_times + 1).reshape(-1, 1, 1)
    expected = raw / (1.0 - (1.0 - alpha) ** t)

    ewma = EWMATransformer(time_constant=time_constant, axis="time", accumulate=True)
    res = ewma(msg)
    assert np.allclose(res.data, expected)
    assert np.allclose(res.data[0], data[0])  # first output is exactly the first sample


@requires_mlx
def test_ewma_mlx_matches_numpy_and_stays_mlx():
    mx = pytest.importorskip("mlx.core")

    fs = 30_000.0
    time_constant = 0.25
    rng = np.random.default_rng(0)
    data = rng.normal(size=(257, 8)).astype(np.float32)

    msg_np = AxisArray(
        data=data,
        dims=["time", "ch"],
        axes={"time": AxisArray.TimeAxis(fs=fs)},
    )
    msg_mx = AxisArray(
        data=mx.array(data),
        dims=["time", "ch"],
        axes={"time": AxisArray.TimeAxis(fs=fs)},
    )

    ewma_np = EWMATransformer(time_constant=time_constant, axis="time", accumulate=True)
    ewma_mx = EWMATransformer(time_constant=time_constant, axis="time", accumulate=True)

    out_np = ewma_np(msg_np)
    out_mx = ewma_mx(msg_mx)

    assert isinstance(out_mx.data, mx.array)
    assert isinstance(ewma_mx._state.zi, mx.array)
    np.testing.assert_allclose(np.asarray(out_mx.data), out_np.data, rtol=1e-4, atol=1e-5)

    next_data = rng.normal(size=(129, 8)).astype(np.float32)
    next_np = replace_axisarray_data(msg_np, next_data)
    next_mx = replace_axisarray_data(msg_mx, mx.array(next_data))

    out_np = ewma_np(next_np)
    out_mx = ewma_mx(next_mx)

    assert isinstance(out_mx.data, mx.array)
    np.testing.assert_allclose(np.asarray(out_mx.data), out_np.data, rtol=1e-4, atol=1e-5)


@requires_mlx
def test_ewma_numpy_to_mlx_switch_resets_state():
    mx = pytest.importorskip("mlx.core")

    fs = 30_000.0
    time_constant = 0.25
    rng = np.random.default_rng(2)
    data1 = rng.normal(size=(64, 4)).astype(np.float32)
    data2 = rng.normal(size=(129, 4)).astype(np.float32)

    msg1_np = AxisArray(data=data1, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})
    msg2_mx = AxisArray(data=mx.array(data2), dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})

    # A backend switch is a configuration change: the mlx chunk starts from scratch.
    ref = EWMATransformer(time_constant=time_constant, axis="time", accumulate=True)
    proc = EWMATransformer(time_constant=time_constant, axis="time", accumulate=True)

    expected = ref(msg2_mx)

    _ = proc(msg1_np)
    assert isinstance(proc._state.zi, np.ndarray)
    actual = proc(msg2_mx)

    assert isinstance(actual.data, mx.array)
    assert isinstance(proc._state.zi, mx.array)
    np.testing.assert_allclose(np.asarray(actual.data), np.asarray(expected.data), rtol=1e-4, atol=1e-5)


@requires_mlx
def test_ewma_mlx_dispatches_component_chunk_sizes(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    import ezmsg.sigproc.util.ewma_mlx_metal as ewma_metal_module

    fs = 30_000.0
    time_constant = 0.25
    rng = np.random.default_rng(3)
    settings = EWMASettings(
        time_constant=time_constant,
        axis="time",
        mlx_metal_chunk_sizes=(32, 128),
    )
    proc_np = EWMATransformer(settings=settings)
    proc_mx = EWMATransformer(settings=settings)

    launches = []
    original_launch = ewma_metal_module._launch_kernel

    def recording_launch(x_chunk, coef, state, n_channels, cs, valid_length):
        launches.append((cs, int(valid_length.item())))
        return original_launch(x_chunk, coef, state, n_channels, cs, valid_length)

    monkeypatch.setattr(ewma_metal_module, "_launch_kernel", recording_launch)
    for n_samples in (30, 300):
        data = rng.normal(size=(n_samples, 8)).astype(np.float32)
        msg_np = AxisArray(data=data, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})
        msg_mx = replace_axisarray_data(msg_np, mx.array(data))
        expected = proc_np(msg_np)
        actual = proc_mx(msg_mx)
        np.testing.assert_allclose(np.asarray(actual.data), expected.data, rtol=1e-4, atol=1e-5)

    assert launches == [(32, 30), (128, 128), (128, 128), (128, 44)]


def replace_axisarray_data(message: AxisArray, data) -> AxisArray:
    return AxisArray(data=data, dims=message.dims, axes=message.axes, key=message.key)


def _make_ewma_test_msg(data: np.ndarray, fs: float = 1000.0) -> AxisArray:
    """Helper to create test AxisArray messages."""
    return AxisArray(
        data=data,
        dims=["time", "ch"],
        axes={"time": AxisArray.TimeAxis(fs=fs)},
    )


def test_ewma_accumulate_true_updates_state():
    """Test that accumulate=True (default) updates EWMA state."""
    ewma = EWMATransformer(settings=EWMASettings(time_constant=0.1, accumulate=True))

    # First message
    msg1 = _make_ewma_test_msg(np.ones((10, 2)))
    _ = ewma(msg1)
    state_after_first = ewma._state.zi.copy()

    # Second message with different values
    msg2 = _make_ewma_test_msg(np.ones((10, 2)) * 5.0)
    _ = ewma(msg2)
    state_after_second = ewma._state.zi.copy()

    # State should have changed
    assert not np.allclose(state_after_first, state_after_second)


def test_ewma_accumulate_false_preserves_state():
    """Test that accumulate=False does not update EWMA state."""
    ewma = EWMATransformer(settings=EWMASettings(time_constant=0.1, accumulate=True))

    # First message to initialize state
    msg1 = _make_ewma_test_msg(np.ones((10, 2)))
    _ = ewma(msg1)
    state_after_first = ewma._state.zi.copy()

    # Switch to accumulate=False
    ewma.settings = dc_replace(ewma.settings, accumulate=False)

    # Second message with very different values
    msg2 = _make_ewma_test_msg(np.ones((10, 2)) * 100.0)
    _ = ewma(msg2)
    state_after_second = ewma._state.zi.copy()

    # State should be unchanged
    assert np.allclose(state_after_first, state_after_second)


def test_ewma_accumulate_false_still_produces_output():
    """Test that accumulate=False still produces valid output."""
    ewma = EWMATransformer(settings=EWMASettings(time_constant=0.1, accumulate=True))

    # Initialize with some data
    msg1 = _make_ewma_test_msg(np.ones((50, 2)) * 10.0)
    _ = ewma(msg1)

    # Switch to accumulate=False
    ewma.settings = dc_replace(ewma.settings, accumulate=False)

    # Process more data
    msg2 = _make_ewma_test_msg(np.ones((10, 2)) * 10.0)
    out2 = ewma(msg2)

    # Output should not be empty or all zeros
    assert out2.data.shape == msg2.data.shape
    assert not np.allclose(out2.data, 0.0)


def test_ewma_accumulate_toggle():
    """Test toggling accumulate between True and False."""
    ewma = EWMATransformer(settings=EWMASettings(time_constant=0.1, accumulate=True))

    # Initialize state
    msg1 = _make_ewma_test_msg(np.ones((10, 2)))
    _ = ewma(msg1)

    # Process with accumulate=True
    msg2 = _make_ewma_test_msg(np.ones((10, 2)) * 2.0)
    _ = ewma(msg2)
    state_after_accumulate = ewma._state.zi.copy()

    # Switch to accumulate=False
    ewma.settings = dc_replace(ewma.settings, accumulate=False)

    # Process - state should not change
    msg3 = _make_ewma_test_msg(np.ones((10, 2)) * 100.0)
    _ = ewma(msg3)
    state_after_frozen = ewma._state.zi.copy()
    assert np.allclose(state_after_accumulate, state_after_frozen)

    # Switch back to accumulate=True
    ewma.settings = dc_replace(ewma.settings, accumulate=True)

    # Process - state should change again
    msg4 = _make_ewma_test_msg(np.ones((10, 2)) * 100.0)
    _ = ewma(msg4)
    state_after_resume = ewma._state.zi.copy()
    assert not np.allclose(state_after_frozen, state_after_resume)


def test_ewma_settings_default_accumulate():
    """Test that EWMASettings defaults to accumulate=True."""
    settings = EWMASettings(time_constant=1.0)
    assert settings.accumulate is True
    assert settings.mlx_metal_chunk_sizes == (32, 1024)


def test_ewma_settings_accumulate_false():
    """Test that EWMASettings can be created with accumulate=False."""
    settings = EWMASettings(time_constant=1.0, accumulate=False)
    assert settings.accumulate is False


def test_ewma_empty_after_init():
    proc = EWMATransformer(settings=EWMASettings(time_constant=0.1, axis="time"))
    normal = make_msg()
    empty = make_empty_msg()
    _ = proc(normal)
    result = proc(empty)
    check_empty_result(result)
    check_state_not_corrupted(proc, normal)


def test_ewma_empty_accumulate_false():
    proc = EWMATransformer(settings=EWMASettings(time_constant=0.1, axis="time", accumulate=False))
    normal = make_msg()
    empty = make_empty_msg()
    _ = proc(normal)
    result = proc(empty)
    check_empty_result(result)
    check_state_not_corrupted(proc, normal)


def test_ewma_empty_first():
    """Empty message as first input triggers _reset_state on empty data."""
    proc = EWMATransformer(settings=EWMASettings(time_constant=0.1, axis="time"))
    empty = make_empty_msg()
    normal = make_msg()
    result = proc(empty)
    check_empty_result(result)
    check_state_not_corrupted(proc, normal)


def test_ewma_passthrough_identity():
    """passthrough=True returns the input message unchanged."""
    ewma = EWMATransformer(settings=EWMASettings(time_constant=0.1, passthrough=True))

    msg = _make_ewma_test_msg(np.arange(20, dtype=float).reshape(10, 2))
    out = ewma(msg)

    assert out is msg
    # No state was ever initialized — the EWMA was skipped entirely.
    assert ewma._state.zi is None


def test_ewma_passthrough_toggle_preserves_state():
    """Toggling passthrough does not reset state; processing resumes from prior zi."""
    proc_toggled = EWMATransformer(settings=EWMASettings(time_constant=0.1))
    proc_ref = EWMATransformer(settings=EWMASettings(time_constant=0.1))

    msg1 = _make_ewma_test_msg(np.ones((10, 2)))
    _ = proc_toggled(msg1)
    _ = proc_ref(msg1)
    zi_before = proc_toggled._state.zi.copy()

    # Passthrough: input returned as-is, state untouched.
    proc_toggled.settings = dc_replace(proc_toggled.settings, passthrough=True)
    msg2 = _make_ewma_test_msg(np.ones((10, 2)) * 100.0)
    out2 = proc_toggled(msg2)
    assert out2 is msg2
    assert np.allclose(proc_toggled._state.zi, zi_before)

    # Resume: continues from the preserved state, matching the reference
    # that never went through passthrough.
    proc_toggled.settings = dc_replace(proc_toggled.settings, passthrough=False)
    msg3 = _make_ewma_test_msg(np.ones((10, 2)) * 2.0)
    out_toggled = proc_toggled(msg3)
    out_ref = proc_ref(msg3)
    assert np.allclose(out_toggled.data, out_ref.data)


def test_ewma_reset_on_resume_discards_state():
    """reset_on_resume=True rebuilds from the first message after the gap."""
    proc_toggled = EWMATransformer(settings=EWMASettings(time_constant=0.1, reset_on_resume=True))
    proc_fresh = EWMATransformer(settings=EWMASettings(time_constant=0.1, reset_on_resume=True))

    msg1 = _make_ewma_test_msg(np.ones((10, 2)))
    _ = proc_toggled(msg1)
    zi_before = proc_toggled._state.zi.copy()

    # During the gap the state is left alone -- only the hash is invalidated, so
    # the rebuild happens on the next real message rather than eagerly here.
    proc_toggled.settings = dc_replace(proc_toggled.settings, passthrough=True)
    msg2 = _make_ewma_test_msg(np.ones((10, 2)) * 100.0)
    assert proc_toggled(msg2) is msg2
    assert np.allclose(proc_toggled._state.zi, zi_before)
    assert proc_toggled._hash == -1

    # Resume: output matches a transformer that has never seen anything, not one
    # that carries msg1's estimate.
    proc_toggled.settings = dc_replace(proc_toggled.settings, passthrough=False)
    msg3 = _make_ewma_test_msg(np.ones((10, 2)) * 2.0)
    assert np.allclose(proc_toggled(msg3).data, proc_fresh(msg3).data)


def test_ewma_reset_on_resume_via_update_settings():
    """The reset is driven from __call__, so update_settings works too.

    `passthrough` and `reset_on_resume` are both in NONRESET_SETTINGS_FIELDS --
    toggling either queues no reset by itself, which is correct: a toggle with no
    messages in between leaves no gap.
    """
    proc = EWMATransformer(settings=EWMASettings(time_constant=0.1, reset_on_resume=True))

    _ = proc(_make_ewma_test_msg(np.ones((10, 2))))
    hash_before = proc._hash

    proc.update_settings(EWMASettings(time_constant=0.1, reset_on_resume=True, passthrough=True))
    assert proc._hash == hash_before

    msg = _make_ewma_test_msg(np.ones((10, 2)) * 100.0)
    assert proc(msg) is msg
    assert proc._hash == -1


def test_ewma_reset_on_resume_ignores_empty_messages():
    """An empty chunk is not a gap -- it passes no samples, so it cannot invalidate zi.

    This is the one case the passthrough and empty short-circuits must not share.
    """
    proc = EWMATransformer(settings=EWMASettings(time_constant=0.1, reset_on_resume=True))

    _ = proc(make_msg())
    hash_before = proc._hash
    zi_before = proc._state.zi.copy()

    check_empty_result(proc(make_empty_msg()))
    assert proc._hash == hash_before
    assert np.allclose(proc._state.zi, zi_before)

    # ... and an empty chunk *during* passthrough is not a gap either.
    proc.settings = dc_replace(proc.settings, passthrough=True)
    assert proc(make_empty_msg()) is not None
    assert proc._hash == hash_before


class TestEWMAUpdateSettings:
    """Live settings updates via BaseProcessor.update_settings."""

    def test_mlx_chunk_size_update_preserves_state(self):
        proc = EWMATransformer(settings=EWMASettings(time_constant=0.1))
        _ = proc(_make_ewma_test_msg(np.ones((10, 2))))
        zi_before = proc._state.zi.copy()

        proc.update_settings(EWMASettings(time_constant=0.1, mlx_metal_chunk_sizes=(64, 512)))

        assert proc._hash != -1
        assert np.array_equal(proc._state.zi, zi_before)
        assert proc.settings.mlx_metal_chunk_sizes == (64, 512)

    def test_accumulate_toggle_preserves_state(self):
        proc = EWMATransformer(settings=EWMASettings(time_constant=0.1, accumulate=True))

        _ = proc(_make_ewma_test_msg(np.ones((10, 2))))
        _ = proc(_make_ewma_test_msg(np.ones((10, 2)) * 2.0))
        zi_before = proc._state.zi.copy()
        alpha_before = proc._state.alpha

        # `accumulate` is in NONRESET_SETTINGS_FIELDS — no reset queued.
        proc.update_settings(EWMASettings(time_constant=0.1, accumulate=False))
        assert proc._hash != -1
        assert np.allclose(proc._state.zi, zi_before)
        assert proc._state.alpha == alpha_before

        # accumulate=False must now gate state updates inside _process.
        _ = proc(_make_ewma_test_msg(np.ones((10, 2)) * 100.0))
        assert np.allclose(proc._state.zi, zi_before)

    def test_passthrough_toggle_preserves_state(self):
        proc = EWMATransformer(settings=EWMASettings(time_constant=0.1))

        _ = proc(_make_ewma_test_msg(np.ones((10, 2))))
        zi_before = proc._state.zi.copy()

        # `passthrough` is in NONRESET_SETTINGS_FIELDS — no reset queued.
        proc.update_settings(EWMASettings(time_constant=0.1, passthrough=True))
        assert proc._hash != -1
        assert np.allclose(proc._state.zi, zi_before)

        msg = _make_ewma_test_msg(np.ones((10, 2)) * 100.0)
        assert proc(msg) is msg
        assert np.allclose(proc._state.zi, zi_before)

    def test_time_constant_change_recomputes_alpha(self):
        proc = EWMATransformer(settings=EWMASettings(time_constant=0.1, accumulate=True))

        msg = _make_ewma_test_msg(np.ones((10, 2)))
        _ = proc(msg)
        alpha_before = proc._state.alpha

        # `time_constant` is NOT in NONRESET_SETTINGS_FIELDS — reset queued.
        proc.update_settings(EWMASettings(time_constant=0.5, accumulate=True))
        assert proc._hash == -1

        # Next message triggers _reset_state, which recomputes alpha from the new time_constant.
        _ = proc(msg)
        alpha_after = proc._state.alpha
        assert alpha_after != alpha_before
        assert np.isclose(alpha_after, _alpha_from_tau(0.5, 1 / 1000.0))


def test_ewma_bias_correction_first_output_is_first_sample():
    """The bias-corrected EWMA has no phantom initial value: the first output is
    exactly the first sample (independent of time_constant)."""
    fs = 100.0
    for tau in (0.05, 1.0, 30.0):
        data = np.arange(1, 51, dtype=float).reshape(50, 1) * np.array([[1.0, -3.0]])
        msg = AxisArray(data=data, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})
        out = EWMATransformer(time_constant=tau, axis="time", accumulate=True)(msg)
        np.testing.assert_allclose(out.data[0], data[0])


def test_ewma_bias_correction_matches_windowed_average():
    """The bias-corrected EWMA equals the exact normalized exponentially-
    weighted average of the samples seen so far (adjust=True), with no warmup."""
    fs = 100.0
    tau = 0.3
    alpha = _alpha_from_tau(tau, 1 / fs)
    rng = np.random.default_rng(0)
    data = rng.normal(5.0, 2.0, size=(80, 4))
    msg = AxisArray(data=data, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})

    out = EWMATransformer(time_constant=tau, axis="time", accumulate=True)(msg)

    # Reference: exact windowed weighted average at each t.
    expected = np.empty_like(data)
    for t in range(1, len(data) + 1):
        k = np.arange(1, t + 1)
        w = alpha * (1 - alpha) ** (t - k)
        expected[t - 1] = (w[:, None] * data[:t]).sum(axis=0) / w.sum()
    np.testing.assert_allclose(out.data, expected, rtol=1e-10, atol=1e-10)


def test_ewma_bias_correction_survives_chunking():
    """Bias-correction uses a cumulative sample count carried in state, so a
    chunked stream produces the same output as a single pass."""
    fs = 100.0
    tau = 0.3
    rng = np.random.default_rng(1)
    data = rng.normal(0.0, 1.0, size=(97, 3))

    def mk(d, offset):
        return AxisArray(data=d, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs, offset=offset / fs)})

    single = EWMATransformer(time_constant=tau, axis="time", accumulate=True)(mk(data, 0)).data

    chunked = EWMATransformer(time_constant=tau, axis="time", accumulate=True)
    parts, n = [], 0
    for c in np.array_split(data, 7, axis=0):
        parts.append(chunked(mk(c, n)).data)
        n += c.shape[0]
    np.testing.assert_allclose(np.concatenate(parts, axis=0), single, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("n_dim", [2, 3])
def test_ewma_result_is_independent_of_filter_axis_position(n_dim):
    """Hoisting the filter axis to last must not change the result.

    ``_process`` moves the filter axis to the end before handing scipy the
    recurrence, because scipy's IIR loop strides by the trailing dimension
    otherwise and degrades superlinearly with it. That is purely a memory-layout
    optimization, so filtering axis 0 of ``(time, ch)`` and axis -1 of the
    transposed array must agree exactly -- and keep agreeing across chunks, since
    ``zi`` rides through the same hoist.
    """
    fs = 1000.0
    n_times, n_ch = 137, 24
    rng = np.random.default_rng(7)
    shape = (n_times, n_ch) if n_dim == 2 else (n_times, n_ch, 3)
    data = rng.standard_normal(shape).astype(np.float32)
    dims = ["time", "ch"] if n_dim == 2 else ["time", "ch", "feat"]

    def run(transpose: bool, chunks: list[int]) -> np.ndarray:
        proc = EWMATransformer(time_constant=0.5, axis="time", accumulate=True)
        outs, start = [], 0
        for n in chunks:
            block = data[start : start + n]
            if transpose:
                block = np.ascontiguousarray(np.moveaxis(block, 0, -1))
            msg = AxisArray(
                data=block,
                dims=(dims[1:] + ["time"]) if transpose else dims,
                axes={"time": AxisArray.TimeAxis(fs=fs, offset=start / fs)},
            )
            out = proc(msg)
            arr = out.data
            outs.append(np.moveaxis(arr, -1, 0) if transpose else arr)
            start += n
        return np.concatenate(outs, axis=0)

    # Ragged chunks so the hoisted `zi` has to carry correctly across boundaries.
    chunks = [1, 13, 40, 3, 80]
    np.testing.assert_array_equal(run(False, chunks), run(True, chunks))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ewma_bias_correction_settles_without_changing_output(dtype):
    """Dropping the settled bias correction must be exactly a no-op.

    ``_bias_correct`` stops dividing once ``1 - (1-alpha)**t`` rounds to exactly
    1 in the output dtype. That threshold has to be conservative: crossing it
    early would silently leave a real correction unapplied.
    """
    fs, n_ch, chunk = 1000.0, 3, 50
    tau = 0.02  # settles quickly enough to exercise both sides in one stream
    rng = np.random.default_rng(0)
    src = rng.standard_normal((6000, n_ch)).astype(dtype)

    proc = EWMATransformer(time_constant=tau, axis="time")
    outs = []
    for start in range(0, src.shape[0], chunk):
        msg = AxisArray(
            src[start : start + chunk],
            dims=["time", "ch"],
            axes={"time": AxisArray.TimeAxis(fs=fs, offset=start / fs)},
            key="ewma",
        )
        outs.append(proc(msg).data)
    got = np.concatenate(outs)

    assert np.isfinite(proc.state.bias_settle_n)
    assert proc.state.n_seen > proc.state.bias_settle_n, "stream too short to reach the settled path"

    # Reference: the correction applied for every sample, never dropped.
    import scipy.signal as sps

    alpha = _alpha_from_tau(tau, 1.0 / fs)
    y, _ = sps.lfilter([alpha], [1.0, alpha - 1.0], src.astype(np.float64), axis=0, zi=np.zeros((1, n_ch)))
    t = np.arange(1, src.shape[0] + 1)[:, None]
    ref = (y / (1.0 - (1.0 - alpha) ** t)).astype(dtype)

    assert np.allclose(got, ref, rtol=10 * np.finfo(dtype).eps, atol=10 * np.finfo(dtype).eps)


def test_ewma_bias_correction_reused_when_not_accumulating():
    """With ``accumulate=False`` the divisor is frozen, so it is built once."""
    fs, n_ch, chunk = 1000.0, 3, 50
    rng = np.random.default_rng(0)
    src = rng.standard_normal((500, n_ch)).astype(np.float32)

    proc = EWMATransformer(time_constant=1.0, axis="time", accumulate=False)
    for start in range(0, src.shape[0], chunk):
        msg = AxisArray(
            src[start : start + chunk],
            dims=["time", "ch"],
            axes={"time": AxisArray.TimeAxis(fs=fs, offset=start / fs)},
            key="ewma",
        )
        proc(msg)

    assert proc.state.n_seen == 0
    assert proc.state.bias_corr_for == (0, chunk)


# --------------------------------------------------------------------------- #
# CuPy (CUDA)                                                                 #
# --------------------------------------------------------------------------- #
def _cupy():
    """CuPy, or skip when it or a CUDA device is missing."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:  # noqa: BLE001 - no driver
        pytest.skip("no CUDA device")
    return cp


def _stream(proc, chunks, fs, wrap):
    outs, start = [], 0
    for c in chunks:
        msg = AxisArray(
            data=wrap(c),
            dims=["time", "ch"],
            axes={"time": AxisArray.TimeAxis(fs=fs, offset=start / fs)},
            key="test_ewma_cupy",
        )
        outs.append(proc(msg))
        start += c.shape[0]
    return outs


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("accumulate", [True, False])
def test_ewma_cupy_matches_numpy_bitwise(dtype, accumulate):
    """On CuPy the recurrence is one first-order section of ``sosfilt_cupy``: the same arithmetic as
    scipy's ``lfilter`` in the same order, so the output, its dtype (float64, as scipy promotes
    float32) and the state match numpy to the bit, across odd chunk sizes and the bias correction."""
    cp = _cupy()
    rng = np.random.default_rng(3)
    chunks = [(rng.standard_normal((n, 37)) * 20 + 3).astype(dtype) for n in (1000, 1, 999, 7, 2500)]

    def make():
        return EWMATransformer(settings=EWMASettings(time_constant=0.05, accumulate=accumulate))

    p_np, p_cp = make(), make()
    out_np = _stream(p_np, chunks, 1000.0, lambda c: c)
    out_cp = _stream(p_cp, chunks, 1000.0, cp.asarray)
    assert all(isinstance(o.data, cp.ndarray) for o in out_cp)
    y_np = np.concatenate([o.data for o in out_np])
    y_cp = np.concatenate([cp.asnumpy(o.data) for o in out_cp])
    assert y_cp.dtype == y_np.dtype
    np.testing.assert_array_equal(y_cp, y_np)
    np.testing.assert_array_equal(cp.asnumpy(p_cp.state.zi), np.asarray(p_np.state.zi))


def test_adaptive_standard_scaler_cupy_matches_numpy_bitwise():
    """The adaptive z-score (two EWMAs and elementwise arithmetic) is bit-identical on CuPy."""
    cp = _cupy()
    from ezmsg.sigproc.scaler import AdaptiveStandardScalerSettings, AdaptiveStandardScalerTransformer

    rng = np.random.default_rng(4)
    chunks = [rng.standard_normal((n, 24)) * 50 for n in (3000, 2999, 1, 3001)]

    def make():
        return AdaptiveStandardScalerTransformer(settings=AdaptiveStandardScalerSettings(time_constant=0.5))

    y_np = np.concatenate([o.data for o in _stream(make(), chunks, 3000.0, lambda c: c)])
    y_cp = np.concatenate([cp.asnumpy(o.data) for o in _stream(make(), chunks, 3000.0, cp.asarray)])
    np.testing.assert_array_equal(y_cp, y_np)
