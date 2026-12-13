import asyncio

import numpy as np
import pytest
import scipy.signal
from ezmsg.util.messages.axisarray import AxisArray, replace
from frozendict import frozendict

from ezmsg.sigproc.butterworthzerophase import (
    ButterworthBackwardFilterTransformer,
    ButterworthZeroPhaseSettings,
    ButterworthZeroPhaseTransformer,
)
from tests.helpers.empty_time import check_empty_result, check_state_not_corrupted, make_empty_msg, make_msg
from tests.helpers.util import requires_mlx


def _compute_pad_length(
    order: int,
    coef_type: str,
    fs: float,
    cutoff: float | None = None,
    cuton: float | None = None,
    settle_cutoff: float = 0.01,
    max_pad_duration: float | None = None,
) -> int:
    """Helper to compute expected pad_length using impulse response settling."""
    settings = ButterworthZeroPhaseSettings(
        order=order,
        coef_type=coef_type,
        cutoff=cutoff,
        cuton=cuton,
        settle_cutoff=settle_cutoff,
        max_pad_duration=max_pad_duration,
    )
    backward = ButterworthBackwardFilterTransformer(settings)
    return backward._compute_pad_length(fs)


@pytest.mark.parametrize(
    "cutoff, cuton",
    [
        (30.0, None),  # lowpass
        (None, 30.0),  # highpass
        (45.0, 30.0),  # bandpass
        (30.0, 45.0),  # bandstop
    ],
)
@pytest.mark.parametrize("order", [2, 4, 8])
def test_butterworth_zp_filter_specs(cutoff, cuton, order):
    """Zero-phase settings inherit filter_specs logic from ButterworthFilterSettings."""
    btype, Wn = ButterworthZeroPhaseSettings(order=order, cuton=cuton, cutoff=cutoff).filter_specs()
    if cuton is None:
        assert btype == "lowpass" and Wn == cutoff
    elif cutoff is None:
        assert btype == "highpass" and Wn == cuton
    elif cuton <= cutoff:
        assert btype == "bandpass" and Wn == (cuton, cutoff)
    else:
        assert btype == "bandstop" and Wn == (cutoff, cuton)


@pytest.mark.parametrize("order", [2, 4, 8])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_pad_length_computation(order, coef_type):
    """Verify pad_length is computed based on impulse response settling."""
    fs = 1000.0  # Use a moderate fs for this test
    settings = ButterworthZeroPhaseSettings(order=order, cutoff=30.0, coef_type=coef_type)
    backward = ButterworthBackwardFilterTransformer(settings)
    pad_length = backward._compute_pad_length(fs)

    # Verify pad_length is at least the scipy heuristic minimum
    if coef_type == "ba":
        min_length = 3 * (order + 1)
    else:
        n_sections = (order + 1) // 2
        min_length = 3 * n_sections * 2
    assert pad_length >= min_length

    # Verify pad_length is reasonable (not excessively large for this filter)
    # At fs=1000, cutoff=30 Hz gives normalized freq = 0.06, should settle quickly
    assert pad_length < 500  # Sanity check


def test_settle_cutoff_affects_pad_length():
    """Larger settle_cutoff should result in shorter pad_length."""
    fs = 1000.0
    order = 4
    cutoff = 30.0

    # Default settle_cutoff = 0.01
    settings_default = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff, settle_cutoff=0.01)
    backward_default = ButterworthBackwardFilterTransformer(settings_default)
    pad_default = backward_default._compute_pad_length(fs)

    # Larger settle_cutoff = 0.1 (10% of peak instead of 1%)
    settings_larger = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff, settle_cutoff=0.1)
    backward_larger = ButterworthBackwardFilterTransformer(settings_larger)
    pad_larger = backward_larger._compute_pad_length(fs)

    # Smaller settle_cutoff = 0.001 (0.1% of peak)
    settings_smaller = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff, settle_cutoff=0.001)
    backward_smaller = ButterworthBackwardFilterTransformer(settings_smaller)
    pad_smaller = backward_smaller._compute_pad_length(fs)

    # Larger cutoff threshold should give shorter pad length
    assert pad_larger < pad_default
    # Smaller cutoff threshold should give longer pad length
    assert pad_smaller > pad_default


def test_max_pad_duration_caps_pad_length():
    """max_pad_duration should cap the pad_length."""
    fs = 1000.0
    order = 4
    cutoff = 1.0  # 1 Hz lowpass - very long impulse response (~2292 samples)

    # Without cap
    settings_uncapped = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff)
    backward_uncapped = ButterworthBackwardFilterTransformer(settings_uncapped)
    pad_uncapped = backward_uncapped._compute_pad_length(fs)

    # With cap of 0.5 seconds = 500 samples at 1 kHz
    max_duration = 0.5
    settings_capped = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff, max_pad_duration=max_duration)
    backward_capped = ButterworthBackwardFilterTransformer(settings_capped)
    pad_capped = backward_capped._compute_pad_length(fs)

    expected_max = int(max_duration * fs)

    # Uncapped should be longer than the cap
    assert pad_uncapped > expected_max, f"Expected uncapped {pad_uncapped} > {expected_max}"
    # Capped should be at most the expected max
    assert pad_capped <= expected_max
    # Capped should be exactly the max (since uncapped exceeds it)
    assert pad_capped == expected_max


def test_max_pad_duration_no_effect_when_not_limiting():
    """max_pad_duration should have no effect when pad_length is already shorter."""
    fs = 1000.0
    order = 4
    cutoff = 100.0  # Higher cutoff = faster settling

    # Get natural pad length (should be short)
    settings_natural = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff)
    backward_natural = ButterworthBackwardFilterTransformer(settings_natural)
    pad_natural = backward_natural._compute_pad_length(fs)

    # With generous cap of 1 second = 1000 samples
    settings_with_cap = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff, max_pad_duration=1.0)
    backward_with_cap = ButterworthBackwardFilterTransformer(settings_with_cap)
    pad_with_cap = backward_with_cap._compute_pad_length(fs)

    # Both should be equal since natural pad is well under 1 second
    assert pad_natural == pad_with_cap


def _make_message(data, dims, fs, time_axis_name="time", backend="numpy"):
    """Helper to create AxisArray messages with frozendict axes to detect mutation.

    ``backend="mlx"`` wraps the data in an ``mlx.core.array`` before attaching
    to the message.
    """
    if backend == "mlx":
        import mlx.core as mx

        data = mx.array(np.asarray(data, dtype=np.float32))
    axes = {}
    for i, dim in enumerate(dims):
        if dim == time_axis_name:
            axes[dim] = AxisArray.TimeAxis(fs=fs, offset=0.0)
        elif dim == "ch":
            axes[dim] = AxisArray.CoordinateAxis(data=np.arange(data.shape[i]).astype(str), dims=[dim])
        else:
            axes[dim] = AxisArray.LinearAxis(unit="", offset=0.0, gain=1.0)
    return AxisArray(data=data, dims=dims, axes=frozendict(axes), key="test")


@pytest.mark.parametrize(
    "cutoff, cuton",
    [
        (500.0, None),  # lowpass
        (None, 250.0),  # highpass
        (7500.0, 300.0),  # bandpass
        (3000.0, 6000.0),  # bandstop
    ],
)
@pytest.mark.parametrize("order", [4, 8])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_single_chunk_matches_reference(cutoff, cuton, order, coef_type):
    """
    Single large chunk output should be highly correlated with scipy filtfilt.

    Note: The streaming implementation initializes zi differently than scipy's
    filtfilt, so exact numerical match is not expected. Instead, we verify:
    1. Output shape is correct
    2. Output is highly correlated with reference
    3. Values are all finite
    """
    fs = 30000.0
    n_times = int(2.0 * fs)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n_times, 3))

    msg = _make_message(x, ["time", "ch"], fs)

    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(
            axis="time",
            order=order,
            cuton=cuton,
            cutoff=cutoff,
            coef_type=coef_type,
        )
    )

    result = transformer(msg)
    pad_length = _compute_pad_length(order, coef_type, fs, cutoff=cutoff, cuton=cuton)

    # Output should be n_times - pad_length samples
    assert result.data.shape[0] == n_times - pad_length
    assert result.data.shape[1] == 3

    # All values should be finite
    assert np.isfinite(result.data).all()

    # Compute reference using scipy filtfilt on the same data (no padding)
    btype, Wn = ButterworthZeroPhaseSettings(order=order, cuton=cuton, cutoff=cutoff).filter_specs()
    if coef_type == "ba":
        b, a = scipy.signal.butter(order, Wn, btype=btype, fs=fs, output="ba")
        ref = scipy.signal.filtfilt(b, a, x, axis=0, padtype=None, padlen=0)
    else:
        sos = scipy.signal.butter(order, Wn, btype=btype, fs=fs, output="sos")
        ref = scipy.signal.sosfiltfilt(sos, x, axis=0, padtype=None, padlen=0)

    # Trim reference to match output length
    ref_trimmed = ref[: n_times - pad_length]

    # Outputs should be highly correlated (r > 0.99)
    for ch in range(result.data.shape[1]):
        # Note: Skip first pad_length samples to account for differences in initialization
        r = np.corrcoef(result.data[pad_length:, ch], ref_trimmed[pad_length:, ch])[0, 1]
        assert r > 0.999, f"Correlation {r} too low for channel {ch}"


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_streaming_chunked_processing(order, coef_type):
    """
    Verify streaming chunked processing produces valid output.

    Note: Chunked processing won't produce exactly identical results to
    single-chunk processing because the backward filter sees different amounts
    of future context at chunk boundaries. This test verifies:
    1. Output shape is correct
    2. All values are finite
    3. Output is reasonably correlated with single-chunk output
    """
    fs = 30000.0
    cuton = 300.0
    cutoff = None
    n_times = int(2.0 * fs)
    chunk_size = 48
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n_times, 3))

    # Single chunk processing (reference)
    single_transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=order, cuton=cuton, cutoff=cutoff, coef_type=coef_type)
    )
    single_msg = _make_message(x, ["time", "ch"], fs)
    single_result = single_transformer(single_msg)

    # Chunked processing
    chunked_transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=order, cuton=cuton, cutoff=cutoff, coef_type=coef_type)
    )

    outputs = []
    for i in range(0, n_times, chunk_size):
        chunk = x[i : i + chunk_size]
        msg = _make_message(chunk, ["time", "ch"], fs)
        result = chunked_transformer(msg)
        if result.data.size > 0:
            outputs.append(result.data)

    chunked_output = np.concatenate(outputs, axis=0)

    # Both should have the same output length
    assert chunked_output.shape == single_result.data.shape

    # All values should be finite
    assert np.isfinite(chunked_output).all()

    # Outputs should be highly correlated (r > 0.98)
    # Note: Correlation may be slightly lower for low-order filters with small chunks
    for ch in range(chunked_output.shape[1]):
        r = np.corrcoef(chunked_output[:, ch], single_result.data[:, ch])[0, 1]
        assert r > 0.98, f"Correlation {r} too low for channel {ch}"


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_warmup_returns_empty(order, coef_type):
    """During warmup (< pad_length samples), output should be empty."""
    fs = 200.0
    cutoff = 30.0
    pad_length = _compute_pad_length(order, coef_type, fs, cutoff=cutoff)

    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=order, cutoff=cutoff, coef_type=coef_type)
    )

    # Send chunks smaller than pad_length
    chunk_size = max(1, pad_length // 3)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((chunk_size, 2))
    msg = _make_message(x, ["time", "ch"], fs)

    # First chunk - should return empty but preserve non-time dimensions
    result1 = transformer(msg)
    assert result1.data.shape[0] == 0
    assert result1.data.shape[1] == 2  # Channel dimension preserved

    # Second chunk - still in warmup, non-time dimensions still preserved
    result2 = transformer(msg)
    assert result2.data.shape[0] == 0
    assert result2.data.shape[1] == 2  # Channel dimension preserved

    # After enough chunks, should start outputting
    total_sent = 2 * chunk_size
    while total_sent <= pad_length:
        result = transformer(msg)
        total_sent += chunk_size
        if total_sent <= pad_length:
            assert result.data.shape[0] == 0

    # Next chunk should produce output
    result = transformer(msg)
    assert result.data.shape[0] > 0


def test_empty_message():
    """Empty input should return empty output."""
    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=4, cutoff=30.0, coef_type="sos")
    )
    msg = AxisArray(
        data=np.zeros((0, 2)),
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=100.0, offset=0.0),
            "ch": AxisArray.CoordinateAxis(data=np.array(["0", "1"]), dims=["ch"]),
        },
        key="empty",
    )
    result = transformer(msg)
    assert result.data.size == 0


def test_order_zero_passthrough():
    """Order 0 should pass data through unchanged and return same object."""
    fs = 200.0
    rng = np.random.default_rng(42)
    x = rng.standard_normal((100, 3))

    transformer = ButterworthZeroPhaseTransformer(ButterworthZeroPhaseSettings(axis="time", order=0, cutoff=30.0))
    msg = _make_message(x, ["time", "ch"], fs)
    result = transformer(msg)

    assert result is msg


@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_zero_phase_property(coef_type):
    """
    Zero-phase filter should not introduce phase delay for sinusoids
    in the passband.
    """
    fs = 1000.0
    duration = 2.0
    n_times = int(duration * fs)
    t = np.arange(n_times) / fs
    f0 = 20.0  # Test frequency in passband

    # Pure sinusoid
    x = np.sin(2 * np.pi * f0 * t)

    order = 4
    cuton = 5.0
    cutoff = 50.0
    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(
            axis="time",
            order=order,
            cuton=cuton,
            cutoff=cutoff,  # Bandpass 5-50 Hz
            coef_type=coef_type,
        )
    )
    pad_length = _compute_pad_length(order, coef_type, fs, cutoff=cutoff, cuton=cuton)

    msg = _make_message(x.reshape(-1, 1), ["time", "ch"], fs)
    result = transformer(msg)
    y = result.data.flatten()

    # Compare in the interior region where both signals are valid
    edge = 100
    n_output = n_times - pad_length
    xi = x[edge : n_output - edge]
    yi = y[edge : n_output - edge]

    # Cross-correlation to find lag
    corr = np.correlate(yi, xi, mode="full")
    lag = np.argmax(corr) - (len(xi) - 1)

    # Zero-phase means zero lag (within 1 sample tolerance)
    assert abs(lag) <= 1


@pytest.mark.parametrize("n_dims, time_ax", [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_different_axis_positions(n_dims, time_ax, coef_type):
    """Filter should work correctly with time axis in different positions."""
    fs = 200.0
    n_times = 200
    order = 4
    rng = np.random.default_rng(42)

    if n_dims == 1:
        shape = [n_times]
        dims = ["time"]
        axis_name = None
    elif n_dims == 2:
        shape = [3, 5]
        shape[time_ax] = n_times
        dims = ["ch", "freq"]
        dims[time_ax] = "time"
        axis_name = "time"
    else:
        shape = [3, 5, 7]
        shape[time_ax] = n_times
        dims = ["ch", "freq", "other"]
        dims[time_ax] = "time"
        axis_name = "time"

    x = rng.standard_normal(shape)
    msg = _make_message(x, dims, fs)

    cutoff = 30.0
    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis=axis_name, order=order, cutoff=cutoff, coef_type=coef_type)
    )
    pad_length = _compute_pad_length(order, coef_type, fs, cutoff=cutoff)

    result = transformer(msg)

    # Check output shape
    expected_shape = list(shape)
    expected_shape[time_ax] = n_times - pad_length
    assert list(result.data.shape) == expected_shape

    # Dimension order is preserved -- the filter no longer permutes to time-first.
    assert result.dims == dims

    # Check output is finite
    assert np.isfinite(result.data).all()

    # Value equivalence: the same data with time at axis 0 must give the same
    # numbers, just laid out differently. This is what makes the layout change
    # safe -- shape and finiteness alone would not catch a mis-indexed filter.
    x_tf = np.moveaxis(x, time_ax, 0)
    dims_tf = ["time"] + [d for d in dims if d != "time"]
    ref = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=order, cutoff=cutoff, coef_type=coef_type)
    )(_make_message(x_tf, dims_tf, fs))
    np.testing.assert_allclose(np.moveaxis(result.data, time_ax, 0), ref.data, rtol=1e-9, atol=1e-9)
    assert result.axes["time"].offset == ref.axes["time"].offset


@pytest.mark.parametrize("coef_type", ["ba", "sos"])
@pytest.mark.parametrize("chunk_size", [37, 200, 1000])
def test_streaming_time_last_matches_time_first(coef_type, chunk_size):
    """Chunked time-last streaming must match chunked time-first exactly.

    The backward stage carries a ``pad_length`` tail across chunks; a seam bug
    would show up here and nowhere else. Chunk sizes straddle pad_length so the
    warmup path (chunk < pad_length) and the steady-state path are both covered.
    """
    fs = 500.0
    n_times = 3000
    order = 4
    cutoff = 40.0
    rng = np.random.default_rng(7)
    x = rng.standard_normal((n_times, 4))

    def run(time_last: bool):
        tf = ButterworthZeroPhaseTransformer(
            ButterworthZeroPhaseSettings(axis="time", order=order, cutoff=cutoff, coef_type=coef_type)
        )
        dims = ["ch", "time"] if time_last else ["time", "ch"]
        outs = []
        for i in range(0, n_times, chunk_size):
            block = x[i : i + chunk_size]
            data = np.ascontiguousarray(block.T) if time_last else block
            result = tf(_make_message(data, dims, fs))
            if result.data.size > 0:
                assert result.dims == dims
                outs.append(np.asarray(result.data).T if time_last else np.asarray(result.data))
        return np.concatenate(outs, axis=0)

    y_tf = run(time_last=False)
    y_tl = run(time_last=True)

    assert y_tf.shape == y_tl.shape
    assert np.isfinite(y_tl).all()
    np.testing.assert_allclose(y_tl, y_tf, rtol=1e-9, atol=1e-9)


def test_carry_over_tail_does_not_retain_the_whole_chunk():
    """The retained tail must be a copy, not a view onto a file-sized chunk."""
    fs = 1000.0
    order = 4
    cutoff = 50.0
    pad_length = _compute_pad_length(order, "sos", fs, cutoff=cutoff)

    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=order, cutoff=cutoff, coef_type="sos")
    )
    rng = np.random.default_rng(3)
    big = rng.standard_normal((50_000, 8))
    transformer(_make_message(big, ["time", "ch"], fs))

    tail = transformer._procs["backward"]._tail
    assert tail.shape[0] == pad_length
    # `.base` is None for an owned array; a view would point back at the 50k chunk.
    assert tail.base is None, "tail is a view -- it pins the entire input chunk in memory"
    assert tail.nbytes < big.nbytes / 100


def test_offset_accumulates_correctly():
    """Time axis offset should be handled correctly across chunks."""
    fs = 100.0
    chunk_size = 50
    n_chunks = 5
    order = 2
    coef_type = "ba"
    cutoff = 20.0
    pad_length = _compute_pad_length(order, coef_type, fs, cutoff=cutoff)

    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=order, cutoff=cutoff, coef_type=coef_type)
    )

    rng = np.random.default_rng(42)
    total_output_samples = 0

    for i in range(n_chunks):
        x = rng.standard_normal((chunk_size, 2))
        msg = AxisArray(
            data=x,
            dims=["time", "ch"],
            axes={
                "time": AxisArray.TimeAxis(fs=fs, offset=i * chunk_size / fs),
                "ch": AxisArray.CoordinateAxis(data=np.array(["0", "1"]), dims=["ch"]),
            },
            key="test",
        )
        result = transformer(msg)

        if result.data.shape[0] > 0:
            total_output_samples += result.data.shape[0]

    # After all chunks, total output should be total_input - pad_length
    expected_output = n_chunks * chunk_size - pad_length
    assert total_output_samples == expected_output


def test_output_offset_follows_input_across_a_drop():
    """A drop inside a segment moves the output offset with the input, not by a sample count."""
    fs, chunk, drop = 1000.0, 20, 7
    transformer = ButterworthZeroPhaseTransformer(ButterworthZeroPhaseSettings(axis="time", order=2, cutoff=100.0))
    rng = np.random.default_rng(0)
    t_next, outputs = 0.0, []
    for i in range(30):
        if i == 15:
            t_next += drop / fs  # samples lost upstream; same segment
        msg = AxisArray(
            data=rng.standard_normal((chunk, 2)),
            dims=["time", "ch"],
            axes={"time": AxisArray.TimeAxis(fs=fs, offset=t_next)},
            key="test",
        )
        t_next += chunk / fs
        out = transformer(msg)
        if out.data.shape[0]:
            outputs.append((i, out.axes["time"].offset, out.data.shape[0]))
    # The last output ends where the last input's held tail begins.
    i, offset, n = outputs[-1]
    pad = transformer._procs["backward"]._pad_length
    assert offset + n / fs == pytest.approx(t_next - pad / fs)


@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_filter_actually_filters(coef_type):
    """Verify the filter actually attenuates out-of-band frequencies."""
    fs = 1000.0
    duration = 2.0
    n_times = int(duration * fs)
    t = np.arange(n_times) / fs

    # Signal: 10 Hz (in passband) + 200 Hz (out of passband for LP at 50 Hz)
    x = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 200 * t)

    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=4, cutoff=50.0, coef_type=coef_type)
    )

    msg = _make_message(x.reshape(-1, 1), ["time", "ch"], fs)
    result = transformer(msg)
    y = result.data.flatten()

    # Check power spectrum
    fft_in = np.abs(np.fft.rfft(x))
    fft_out = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    freqs_out = np.fft.rfftfreq(len(y), 1 / fs)

    idx_10_in = np.argmin(np.abs(freqs - 10))
    idx_200_in = np.argmin(np.abs(freqs - 200))
    idx_10_out = np.argmin(np.abs(freqs_out - 10))
    idx_200_out = np.argmin(np.abs(freqs_out - 200))

    # 10 Hz should be mostly preserved
    assert fft_out[idx_10_out] > 0.5 * fft_in[idx_10_in]

    # 200 Hz should be heavily attenuated (order 4 = 80 dB/decade)
    assert fft_out[idx_200_out] < 0.01 * fft_in[idx_200_in]


def test_composite_structure():
    """Verify the composite processor has the expected structure."""
    transformer = ButterworthZeroPhaseTransformer(ButterworthZeroPhaseSettings(axis="time", order=4, cutoff=30.0))

    # Should have forward and backward processors
    assert "forward" in transformer._procs
    assert "backward" in transformer._procs

    # Forward should be ButterworthFilterTransformer
    from ezmsg.sigproc.butterworthfilter import ButterworthFilterTransformer

    assert isinstance(transformer._procs["forward"], ButterworthFilterTransformer)

    # Backward should be ButterworthBackwardFilterTransformer
    assert isinstance(transformer._procs["backward"], ButterworthBackwardFilterTransformer)


def test_bwzp_empty_after_init():
    from ezmsg.sigproc.butterworthzerophase import ButterworthZeroPhaseSettings, ButterworthZeroPhaseTransformer

    proc = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(order=2, cuton=1.0, cutoff=10.0, axis="time", max_pad_duration=0.01)
    )
    normal = make_msg(n_time=200)
    empty = make_empty_msg()
    _ = proc(normal)
    result = proc(empty)
    check_empty_result(result)
    check_state_not_corrupted(proc, normal)


def test_bwzp_empty_first():
    from ezmsg.sigproc.butterworthzerophase import ButterworthZeroPhaseSettings, ButterworthZeroPhaseTransformer

    proc = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(order=2, cuton=1.0, cutoff=10.0, axis="time", max_pad_duration=0.01)
    )
    empty = make_empty_msg()
    normal = make_msg(n_time=200)
    result = proc(empty)
    check_empty_result(result)
    check_state_not_corrupted(proc, normal)


# ---------------------------------------------------------------------------
# MLX input coverage
# ---------------------------------------------------------------------------
#
# These mirror the correctness tests above but feed ``mlx.core.array`` data
# into the transformer. Today the backward stage internally falls back to
# numpy (via ``np.flip``/``np.moveaxis``), so output values should still be
# bit-close to the numpy path. These tests lock that behavior in so that a
# future on-device port of the backward filter can preserve correctness.


@requires_mlx
@pytest.mark.parametrize(
    "cutoff, cuton",
    [
        (500.0, None),  # lowpass
        (7500.0, 300.0),  # bandpass
    ],
)
@pytest.mark.parametrize("order", [4])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_zerophase_single_chunk_mlx_matches_numpy(cutoff, cuton, order, coef_type):
    """Feeding MLX data through ButterworthZeroPhase produces values that match
    the numpy-input path (both should agree with scipy.filtfilt within tight
    tolerance in the settled interior)."""
    fs = 30000.0
    n_times = int(2.0 * fs)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n_times, 3)).astype(np.float32)

    settings = ButterworthZeroPhaseSettings(axis="time", order=order, cuton=cuton, cutoff=cutoff, coef_type=coef_type)

    # Numpy reference path.
    tf_np = ButterworthZeroPhaseTransformer(settings)
    y_np = np.asarray(tf_np(_make_message(x, ["time", "ch"], fs)).data)

    # MLX path.
    tf_mlx = ButterworthZeroPhaseTransformer(settings)
    y_mlx = np.asarray(tf_mlx(_make_message(x, ["time", "ch"], fs, backend="mlx")).data)

    assert y_np.shape == y_mlx.shape
    assert np.isfinite(y_mlx).all()

    # Forward SOS on MLX uses the Metal kernel (~5e-4 absolute error, per
    # kernel docs); BA goes through scipy on coerced numpy and picks up
    # ~3e-4 float32 roundoff through the MLX round-trip. Correlation is the
    # load-bearing check; the abs bound is a generous sanity cap.
    tol = 5e-3
    for ch in range(y_np.shape[1]):
        r = np.corrcoef(y_np[:, ch], y_mlx[:, ch])[0, 1]
        assert r > 0.9999, f"Correlation {r} too low for channel {ch}"
    assert np.max(np.abs(y_np - y_mlx)) < tol * max(1.0, np.max(np.abs(y_np)))


@requires_mlx
@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_zerophase_streaming_mlx_matches_numpy(order, coef_type):
    """Chunked MLX input through ButterworthZeroPhase should track the chunked
    numpy path — i.e. swapping backends must not change the output shape or
    change values beyond float32 roundoff / Metal kernel tolerance."""
    fs = 30000.0
    cuton = 300.0
    n_times = int(2.0 * fs)
    chunk_size = 48
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n_times, 3)).astype(np.float32)

    def run(backend: str) -> np.ndarray:
        tf = ButterworthZeroPhaseTransformer(
            ButterworthZeroPhaseSettings(axis="time", order=order, cuton=cuton, cutoff=None, coef_type=coef_type)
        )
        outs = []
        for i in range(0, n_times, chunk_size):
            msg = _make_message(x[i : i + chunk_size], ["time", "ch"], fs, backend=backend)
            r = tf(msg)
            if r.data.size > 0:
                outs.append(np.asarray(r.data))
        return np.concatenate(outs, axis=0)

    y_np = run("numpy")
    y_mlx = run("mlx")

    assert y_np.shape == y_mlx.shape
    assert np.isfinite(y_mlx).all()

    tol = 5e-3
    for ch in range(y_np.shape[1]):
        r = np.corrcoef(y_np[:, ch], y_mlx[:, ch])[0, 1]
        assert r > 0.9999, f"Correlation {r} too low for channel {ch}"
    assert np.max(np.abs(y_np - y_mlx)) < tol * max(1.0, np.max(np.abs(y_np)))


@requires_mlx
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_backward_only_mlx_matches_numpy(coef_type):
    """Isolate the backward stage: numpy vs MLX input through
    ButterworthBackwardFilterTransformer should produce the same values."""
    fs = 1000.0
    n_times = 2000
    order = 4
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n_times, 2)).astype(np.float32)

    settings = ButterworthZeroPhaseSettings(axis="time", order=order, cutoff=30.0, coef_type=coef_type)

    import mlx.core as mx

    tf_np = ButterworthBackwardFilterTransformer(settings)
    y_np = np.asarray(tf_np(_make_message(x, ["time", "ch"], fs)).data)

    tf_mlx = ButterworthBackwardFilterTransformer(settings)
    mlx_out = tf_mlx(_make_message(x, ["time", "ch"], fs, backend="mlx")).data

    # SOS + MLX now runs on-device via the Metal kernel; BA still goes
    # through scipy (coerced numpy). Either way the output shape and
    # numerical values should track the numpy reference.
    if coef_type == "sos":
        assert isinstance(mlx_out, mx.array), "SOS backward path should stay on MLX"
    y_mlx = np.asarray(mlx_out)

    assert y_np.shape == y_mlx.shape
    assert np.isfinite(y_mlx).all()

    # SOS path uses Metal kernel (~5e-4 absolute error). BA path is bit-close
    # to scipy (float32 roundoff through MLX→numpy coercion).
    atol = 5e-3 if coef_type == "sos" else 1e-5
    assert np.allclose(y_np, y_mlx, rtol=1e-4, atol=atol)


@requires_mlx
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_zerophase_warmup_returns_empty_mlx(coef_type):
    """Warmup behavior (empty output for first few chunks) must hold for MLX
    inputs too — the backward stage should not prematurely emit samples just
    because the data came in as an MLX array."""
    fs = 200.0
    cutoff = 30.0
    order = 2
    pad_length = _compute_pad_length(order, coef_type, fs, cutoff=cutoff)

    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(axis="time", order=order, cutoff=cutoff, coef_type=coef_type)
    )
    chunk_size = max(1, pad_length // 3)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((chunk_size, 2)).astype(np.float32)

    msg = _make_message(x, ["time", "ch"], fs, backend="mlx")
    result1 = transformer(msg)
    assert result1.data.shape[0] == 0
    assert result1.data.shape[1] == 2


@pytest.mark.benchmark(group="butterworthzerophase_layout")
@pytest.mark.parametrize("n_channels", [256])
@pytest.mark.parametrize("layout", ["time_last", "time_first"])
def test_butterworthzerophase_layout_benchmark(layout, n_channels, benchmark):
    """Track the offline time-last win.

    The buffers preserve the input layout, so time-last data filters along the
    contiguous axis. The gain grows with chunk size (negligible at online chunk
    sizes, ~1.2x at 300k samples) because the strided access only becomes
    expensive once the chunk overflows cache.
    """
    fs = 30000.0
    chunk_samples = 30_000
    n_chunks = 4
    time_last = layout == "time_last"
    dims = ["ch", "time"] if time_last else ["time", "ch"]

    settings = ButterworthZeroPhaseSettings(axis="time", order=4, cuton=300.0, cutoff=5000.0, coef_type="sos")

    rng = np.random.default_rng(42)
    chunks = []
    for i in range(n_chunks):
        d = rng.standard_normal((chunk_samples, n_channels)).astype(np.float32)
        chunks.append(_make_message(np.ascontiguousarray(d.T) if time_last else d, dims, fs))

    xformer = ButterworthZeroPhaseTransformer(settings)
    xformer(chunks[0])  # warmup: filter design + first carry-over fill

    benchmark(lambda: [xformer(chunk) for chunk in chunks[1:]])


def test_carry_over_memory_is_independent_of_chunk_size():
    """Retention is a fixed pad_length window, not the whole chunk.

    The previous ring-buffer implementation grew to hold an entire offline chunk
    (hundreds of MB for a 300k-sample block, and an OverflowError past the 1 GB
    max_size). The carry-over tail must stay flat as the chunk grows.
    """
    fs = 30000.0
    n_ch = 8
    settings = ButterworthZeroPhaseSettings(axis="time", order=4, cuton=300.0, cutoff=5000.0, coef_type="sos")

    sizes = []
    for chunk_samples in (10_000, 100_000):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((chunk_samples, n_ch)).astype(np.float32)
        xformer = ButterworthZeroPhaseTransformer(settings)
        xformer(_make_message(x, ["time", "ch"], fs))
        tail = xformer._procs["backward"]._tail
        sizes.append(tail.nbytes)
        # Retention is a small multiple of pad_length, never a multiple of the chunk.
        assert tail.shape[0] < 10_000
        assert tail.nbytes < x.nbytes / 10

    # A 10x larger chunk must not enlarge the retained state at all.
    assert sizes[0] == sizes[1]


@requires_mlx
@pytest.mark.benchmark(group="butterworthzerophase")
@pytest.mark.parametrize("n_channels", [32, 256, 1024])
@pytest.mark.parametrize("backend", ["mlx", "numpy"])
def test_butterworthzerophase_benchmark(backend, n_channels, benchmark):
    """Benchmark ButterworthZeroPhase throughput: numpy vs MLX input (SOS).

    After the recent on-device port of the backward stage, MLX input stays
    on the GPU for both forward and backward filters; this benchmark tracks
    the speedup vs the numpy/scipy path.
    """
    fs = 1000.0
    chunk_samples = 256
    n_chunks = 30
    order = 4

    settings = ButterworthZeroPhaseSettings(
        axis="time",
        order=order,
        cuton=30.0,
        cutoff=100.0,
        coef_type="sos",
    )

    rng = np.random.default_rng(42)
    chunks = []
    for i in range(n_chunks):
        d = rng.standard_normal((chunk_samples, n_channels)).astype(np.float32)
        axes = frozendict(
            {
                "time": AxisArray.TimeAxis(fs=fs, offset=i * chunk_samples / fs),
                "ch": AxisArray.CoordinateAxis(data=np.arange(n_channels).astype(str), dims=["ch"]),
            }
        )
        if backend == "mlx":
            import mlx.core as mx

            chunks.append(AxisArray(mx.array(d), dims=["time", "ch"], axes=axes, key="bench"))
        else:
            chunks.append(AxisArray(d, dims=["time", "ch"], axes=axes, key="bench"))

    # Warmup: first call triggers filter design + initial buffer fill, and
    # primes the on-device Metal kernel cache.
    xformer = ButterworthZeroPhaseTransformer(settings)
    warmup = xformer(chunks[0])
    if backend == "mlx":
        import mlx.core as mx

        if warmup.data.size > 0:
            mx.eval(warmup.data)

    def process_all_chunks():
        outputs = [xformer(chunk) for chunk in chunks[1:]]
        if backend == "mlx":
            materialize = [o.data for o in outputs if o.data.size > 0]
            if materialize:
                mx.eval(*materialize)
        return outputs

    benchmark(process_all_chunks)


# ---------------------------------------------------------------------------
# DC-offset start-up transient suppression (edge-scaled initial conditions)
# ---------------------------------------------------------------------------


def _run_zerophase_streaming(x, fs, *, order=4, coef_type="sos", cuton=250.0, cutoff=5000.0, chunk=600):
    """Feed ``x`` (time, ch) through ButterworthZeroPhase in fixed chunks and
    return the concatenated output."""
    xformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(
            axis="time",
            coef_type=coef_type,
            order=order,
            cuton=cuton,
            cutoff=cutoff,
            wn_hz=True,
        )
    )
    outputs = []
    for i in range(0, x.shape[0], chunk):
        msg = _make_message(x[i : i + chunk], ["time", "ch"], fs)
        result = xformer(msg)
        if result.data.size > 0:
            outputs.append(result.data)
    return np.concatenate(outputs, axis=0)


@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_edge_scaling_suppresses_dc_startup_transient(coef_type):
    """A large DC offset must not ring through the forward filter as a start-up
    transient: edge-scaling the initial conditions by the first sample makes the
    opening samples look like steady state."""
    fs = 30000.0
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 50.0, size=(int(fs), 4))  # 1 s, zero-mean
    signal = noise + 5000.0  # large DC offset, like raw broadband

    y = _run_zerophase_streaming(signal, fs, coef_type=coef_type)
    steady = float(y[2000:].std())
    first = float(y[:50].std())
    assert np.isfinite(y).all()
    assert first < 2.0 * steady, f"transient not suppressed: first={first:.1f} steady={steady:.1f}"


def test_edge_scaling_makes_output_dc_invariant():
    """Band-pass output rejects DC; because there is no start-up transient the
    output is (near) invariant to a DC offset on the input."""
    fs = 30000.0
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 50.0, size=(int(fs), 4))

    y_zero = _run_zerophase_streaming(noise, fs)
    y_dc = _run_zerophase_streaming(noise + 5000.0, fs)
    # Adding a DC offset should not change the band-passed output.
    assert np.max(np.abs(y_zero - y_dc)) < 0.05 * float(y_zero.std())


def _at(msg: AxisArray, data, offset: float) -> AxisArray:
    return replace(msg, data=data, axes={**msg.axes, "time": replace(msg.axes["time"], offset=offset)})


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_flush_emits_held_tail_matching_offline_reference(coef_type, mode):
    """A stream that ends with ``flush(last_chunk)`` emits every sample. The held-back
    tail is backward-filtered from the real end of the stream, so it equals the offline
    forward-backward pass (CONSTANT edges, i.e. ``padtype=None``) to rounding error."""
    fs, order, cutoff, n_times, chunk = 1000.0, 4, 50.0, 3000, 137
    x = np.random.default_rng(0).standard_normal((n_times, 2))
    template = _make_message(x[:0], ["time", "ch"], fs)
    transformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(order=order, cutoff=cutoff, coef_type=coef_type)
    )
    pad_length = _compute_pad_length(order, coef_type, fs, cutoff=cutoff)

    starts = list(range(0, n_times, chunk))
    outs = [transformer(_at(template, x[s : s + chunk], s / fs)) for s in starts[:-1]]
    last = _at(template, x[starts[-1] :], starts[-1] / fs)
    if mode == "sync":
        outs.append(transformer.flush(last))
        again = transformer.flush()
    else:
        outs.append(asyncio.run(transformer.aflush(last)))
        again = asyncio.run(transformer.aflush())
    assert again is None

    y = np.concatenate([o.data for o in outs])
    assert y.shape == x.shape
    # Each output starts where the previous one ended.
    n_before = sum(o.data.shape[0] for o in outs[:-1])
    assert outs[-1].axes["time"].offset == pytest.approx(n_before / fs)
    assert outs[-1].key == "test" and outs[-1].dims == ["time", "ch"]

    btype, Wn = ButterworthZeroPhaseSettings(order=order, cutoff=cutoff).filter_specs()
    if coef_type == "ba":
        b, a = scipy.signal.butter(order, Wn, btype=btype, fs=fs, output="ba")
        ref = scipy.signal.filtfilt(b, a, x, axis=0, padtype=None)
    else:
        sos = scipy.signal.butter(order, Wn, btype=btype, fs=fs, output="sos")
        ref = scipy.signal.sosfiltfilt(sos, x, axis=0, padtype=None)
    np.testing.assert_allclose(y[-pad_length:], ref[-pad_length:], rtol=1e-10, atol=1e-12)


def test_flush_with_nothing_held():
    transformer = ButterworthZeroPhaseTransformer(ButterworthZeroPhaseSettings(order=4, cutoff=50.0))
    assert transformer.flush() is None  # before any message

    # A first chunk shorter than pad_length is held whole; flushing it emits all of it.
    fs = 1000.0
    x = np.random.default_rng(1).standard_normal((10, 2))
    out = transformer.flush(_at(_make_message(x, ["time", "ch"], fs), x, 0.5))
    assert out.data.shape == x.shape
    assert out.axes["time"].offset == 0.5
    sos = scipy.signal.butter(4, 50.0, fs=fs, output="sos")
    np.testing.assert_allclose(out.data, scipy.signal.sosfiltfilt(sos, x, axis=0, padtype=None), rtol=1e-10)
    assert transformer.flush() is None


def test_short_first_chunk_is_held_as_a_copy():
    """A held chunk must not be a view of the input, which may be a shared-memory buffer."""
    backward = ButterworthBackwardFilterTransformer(ButterworthZeroPhaseSettings(order=4, cutoff=30.0, coef_type="sos"))
    msg = make_msg(n_time=2, fs=1000.0)
    backward(msg)
    assert backward._tail is not None
    assert not np.shares_memory(backward._tail, msg.data)


@pytest.mark.parametrize("n_at_change", [137, 3], ids=["chunk", "shorter-than-pad"])
@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_settings_change_redesigns_backward_stage_and_keeps_its_tail(coef_type, n_at_change):
    """A live cutoff change redesigns both stages. The held tail goes out at the change, filtered with
    the old design, so no sample is lost and the time axis stays contiguous. Once the change has
    settled, the output matches a processor that had the new settings all along (#272)."""
    fs, order, n_times, chunk, change_at = 1000.0, 4, 4000, 137, 1096
    x = np.random.default_rng(2).standard_normal((n_times, 2))
    template = _make_message(x[:0], ["time", "ch"], fs)
    old, new = (ButterworthZeroPhaseSettings(order=order, cutoff=c, coef_type=coef_type) for c in (50.0, 120.0))
    starts = list(range(0, change_at, chunk)) + [change_at] + list(range(change_at + n_at_change, n_times, chunk))
    msgs = [_at(template, x[s:e], s / fs) for s, e in zip(starts, starts[1:] + [n_times])]

    proc, ref = ButterworthZeroPhaseTransformer(old), ButterworthZeroPhaseTransformer(new)
    outs, ref_outs = [], [ref(m) for m in msgs[:-1]] + [ref.flush(msgs[-1])]
    for i, m in enumerate(msgs[:-1]):
        if i == starts.index(change_at):
            proc.update_settings(new)
        outs.append(proc(m))
    outs.append(proc.flush(msgs[-1]))

    backward = proc._procs["backward"]
    expected = ButterworthBackwardFilterTransformer(new).get_design_function()(fs)
    for got, want in zip(np.atleast_2d(backward._coefs_cache), np.atleast_2d(expected)):
        np.testing.assert_allclose(got, want)
    assert backward._pad_length == _compute_pad_length(order, coef_type, fs, cutoff=120.0)

    # One output per input, every sample out once, each output starting where the previous one ended.
    assert len(outs) == len(msgs)
    y = np.concatenate([o.data for o in outs])
    assert y.shape == x.shape
    n_before = np.cumsum([0] + [o.data.shape[0] for o in outs[:-1]])
    for out, n in zip(outs, n_before):
        if out.data.shape[0]:
            assert out.axes["time"].offset == pytest.approx(n / fs)

    y_ref = np.concatenate([o.data for o in ref_outs])
    np.testing.assert_allclose(y[change_at + 1000 :], y_ref[change_at + 1000 :], atol=1e-9)


def test_unchanged_or_chunk_size_settings_leave_backward_stage_alone():
    backward = ButterworthBackwardFilterTransformer(ButterworthZeroPhaseSettings(order=4, cutoff=30.0, coef_type="sos"))
    backward(make_msg(n_time=200, fs=1000.0))
    tail, coefs = backward._tail, backward._coefs_cache
    backward.update_settings(backward.settings)
    backward.update_settings(mlx_metal_chunk_sizes=(32, 256))
    assert not backward.state.needs_redesign
    backward(make_msg(n_time=0, fs=1000.0))
    assert backward._tail is tail and backward._coefs_cache is coefs


@pytest.mark.parametrize("coef_type", ["ba", "sos"])
def test_capped_pad_spike_at_chunk_end_does_not_leak(coef_type):
    """With a capped pad, a spike that straddles a chunk boundary must not leave a
    start-up ramp in the samples already emitted: the backward stage of a
    band-pass starts from zero, not from the mid-spike edge value."""
    fs = 30000.0
    n = 3000
    x = np.zeros((n, 1))
    spike = 200.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, 30))[:, None] * np.hanning(30)[:, None]
    onsets = np.arange(200, n - 200, 300)
    for t in onsets:
        x[t : t + 30] -= spike
    settings = ButterworthZeroPhaseSettings(
        axis="time", coef_type=coef_type, order=4, cuton=250.0, cutoff=5000.0, wn_hz=True, max_pad_duration=0.0012
    )
    ref = scipy.signal.sosfiltfilt(
        scipy.signal.butter(4, [250.0, 5000.0], "bandpass", fs=fs, output="sos"), x, axis=0, padtype=None
    )
    xformer = ButterworthZeroPhaseTransformer(settings)
    out = []
    # Chunk ends land 20 samples into each spike (edge-scaled start: ~0.3 of the peak).
    bounds = np.concatenate([[0], onsets + 20, [n]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = xformer(_make_message(x[a:b], ["time", "ch"], fs))
        if r.data.size:
            out.append(r.data)
    y = np.concatenate(out)
    # Compare away from the stream's own start-up, between spikes.
    err = np.abs(y[150:] - ref[150 : len(y)]).max()
    assert err < 0.1 * np.abs(ref).max(), err


@pytest.mark.parametrize("coef_type", ["ba", "sos"])
@pytest.mark.parametrize(
    "cuton, cutoff, order, zero_start",
    [
        (250.0, None, 8, True),  # ba DC gain here is ~2e-6, not 0
        (0.1, None, 4, True),  # ba DC gain here is ~1: ill-conditioned design
        (250.0, 5000.0, 4, True),
        (None, 5000.0, 4, False),
        (6000.0, 5000.0, 4, False),  # band-stop passes DC
    ],
)
def test_backward_start_follows_the_band_type(coef_type, cuton, cutoff, order, zero_start):
    """The backward stage starts from zero exactly when the design blocks DC."""
    xformer = ButterworthZeroPhaseTransformer(
        ButterworthZeroPhaseSettings(
            axis="time", coef_type=coef_type, order=order, cuton=cuton, cutoff=cutoff, wn_hz=True
        )
    )
    xformer(_make_message(np.ones((2000, 2)), ["time", "ch"], 30000.0))
    zi = xformer._procs["backward"]._zi_tiled
    assert zi is not None
    assert (not np.any(zi)) == zero_start
