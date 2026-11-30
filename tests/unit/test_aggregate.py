import copy
from functools import partial

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray
from frozendict import frozendict

from ezmsg.sigproc.aggregate import (
    AggregateSettings,
    AggregateTransformer,
    AggregationFunction,
    RangedAggregateSettings,
    RangedAggregateTransformer,
)
from tests.helpers.empty_time import check_empty_result, make_empty_msg
from tests.helpers.util import assert_messages_equal, requires_mlx


def get_msg_gen(n_chans=20, n_freqs=100, data_dur=30.0, fs=1024.0, key=""):
    n_samples = int(data_dur * fs)
    data = np.arange(n_samples * n_chans * n_freqs).reshape(n_samples, n_chans, n_freqs)
    n_msgs = int(data_dur / 2)

    def msg_generator():
        offset = 0
        for arr in np.array_split(data, n_samples // n_msgs):
            msg = AxisArray(
                data=arr,
                dims=["time", "ch", "freq"],
                axes=frozendict(
                    {
                        "time": AxisArray.TimeAxis(fs=fs, offset=offset),
                        "freq": AxisArray.LinearAxis(gain=1.0, offset=0.0, unit="Hz"),
                    }
                ),
                key=key,
            )
            offset += arr.shape[0] / fs
            yield msg

    return msg_generator()


@pytest.mark.parametrize(
    "agg_func",
    [
        AggregationFunction.MEAN,
        AggregationFunction.MEDIAN,
        AggregationFunction.STD,
        AggregationFunction.SUM,
    ],
)
def test_aggregate(agg_func: AggregationFunction):
    bands = [(5.0, 20.0), (30.0, 50.0)]
    targ_ax = "freq"

    in_msgs = [_ for _ in get_msg_gen()]

    # Grab a deepcopy backup of the inputs so we can check the inputs didn't change
    #  while being processed.
    import copy

    backup = [copy.deepcopy(_) for _ in in_msgs]

    xformer = RangedAggregateTransformer(RangedAggregateSettings(axis=targ_ax, bands=bands, operation=agg_func))
    out_msgs = [xformer(_) for _ in in_msgs]

    assert_messages_equal(in_msgs, backup)

    assert all([type(_) is AxisArray for _ in out_msgs])

    # Check output axis
    for out_msg in out_msgs:
        ax = out_msg.axes[targ_ax]
        assert np.array_equal(ax.data, np.array([np.mean(band) for band in bands]))
        assert ax.unit == in_msgs[0].axes[targ_ax].unit

    # Check data
    data = AxisArray.concatenate(*in_msgs, dim="time").data
    targ_ax = in_msgs[0].axes[targ_ax]
    targ_ax_vec = targ_ax.value(np.arange(data.shape[-1]))
    agg_func = {
        AggregationFunction.MEAN: partial(np.mean, axis=-1, keepdims=True),
        AggregationFunction.MEDIAN: partial(np.median, axis=-1, keepdims=True),
        AggregationFunction.STD: partial(np.std, axis=-1, keepdims=True),
        AggregationFunction.SUM: partial(np.sum, axis=-1, keepdims=True),
    }[agg_func]
    expected_data = np.concatenate(
        [agg_func(data[..., np.logical_and(targ_ax_vec >= start, targ_ax_vec <= stop)]) for (start, stop) in bands],
        axis=-1,
    )
    received_data = AxisArray.concatenate(*out_msgs, dim="time").data
    assert np.allclose(received_data, expected_data)


@pytest.mark.parametrize("agg_func", [AggregationFunction.ARGMIN, AggregationFunction.ARGMAX])
def test_arg_aggregate(agg_func: AggregationFunction):
    bands = [(5.0, 20.0), (30.0, 50.0)]
    in_msgs = [_ for _ in get_msg_gen()]
    xformer = RangedAggregateTransformer(RangedAggregateSettings(axis="freq", bands=bands, operation=agg_func))
    out_msgs = [xformer(_) for _ in in_msgs]

    if agg_func == AggregationFunction.ARGMIN:
        expected_vals = np.array([np.min(_) for _ in bands])
    else:
        expected_vals = np.array([np.max(_) for _ in bands])
    out_dat = AxisArray.concatenate(*out_msgs, dim="time").data
    expected_dat = np.zeros(out_dat.shape[:-1] + (1,)) + expected_vals[None, None, :]
    assert np.array_equal(out_dat, expected_dat)


def test_trapezoid():
    bands = [(5.0, 20.0), (30.0, 50.0)]
    in_msgs = [_ for _ in get_msg_gen()]
    xformer = RangedAggregateTransformer(
        RangedAggregateSettings(axis="freq", bands=bands, operation=AggregationFunction.TRAPEZOID)
    )
    out_msgs = [xformer(_) for _ in in_msgs]

    out_dat = AxisArray.concatenate(*out_msgs, dim="time").data

    # Calculate expected data using trapezoidal integration
    in_data = AxisArray.concatenate(*in_msgs, dim="time").data
    targ_ax = in_msgs[0].axes["freq"]
    targ_ax_vec = targ_ax.value(np.arange(in_data.shape[-1]))
    expected = []
    for start, stop in bands:
        inds = np.logical_and(targ_ax_vec >= start, targ_ax_vec <= stop)
        expected.append(np.trapezoid(in_data[..., inds], x=targ_ax_vec[inds], axis=-1))
    expected = np.stack(expected, axis=-1)

    assert out_dat.shape == expected.shape
    assert np.allclose(out_dat, expected)


@pytest.mark.parametrize("change_ax", ["ch", "freq"])
def test_aggregate_handle_change(change_ax: str):
    """
    If ranged_aggregate couldn't handle incoming changes, then
    change_ax being 'ch' should work while 'freq' should fail.
    """
    in_msgs1 = [_ for _ in get_msg_gen(n_chans=20, n_freqs=100)]
    in_msgs2 = [
        _
        for _ in get_msg_gen(
            n_chans=17 if change_ax == "ch" else 20,
            n_freqs=70 if change_ax == "freq" else 100,
        )
    ]

    xformer = RangedAggregateTransformer(
        RangedAggregateSettings(
            axis="freq",
            bands=[(5.0, 20.0), (30.0, 50.0)],
            operation=AggregationFunction.MEAN,
        )
    )

    out_msgs1 = [xformer(_) for _ in in_msgs1]
    print(len(out_msgs1))
    out_msgs2 = [xformer(_) for _ in in_msgs2]
    print(len(out_msgs2))


# ============== Tests for AggregateTransformer ==============


def get_simple_msg(n_times=10, n_chans=5, n_freqs=8, fs=100.0):
    """Create a simple AxisArray message for testing AggregateTransformer."""
    data = np.arange(n_times * n_chans * n_freqs, dtype=float).reshape(n_times, n_chans, n_freqs)
    return AxisArray(
        data=data,
        dims=["time", "ch", "freq"],
        axes=frozendict(
            {
                "time": AxisArray.TimeAxis(fs=fs, offset=0.0),
                "ch": AxisArray.CoordinateAxis(
                    data=np.array([f"ch{i}" for i in range(n_chans)]),
                    dims=["ch"],
                ),
                "freq": AxisArray.LinearAxis(gain=2.0, offset=1.0, unit="Hz"),
            }
        ),
    )


@pytest.mark.parametrize(
    "operation",
    [
        AggregationFunction.MEAN,
        AggregationFunction.SUM,
        AggregationFunction.MAX,
        AggregationFunction.MIN,
        AggregationFunction.STD,
        AggregationFunction.MEDIAN,
    ],
)
def test_aggregate_transformer_basic(operation: AggregationFunction):
    """Test AggregateTransformer with basic aggregation operations."""
    msg_in = get_simple_msg()
    backup = copy.deepcopy(msg_in)

    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=operation))
    msg_out = transformer(msg_in)

    # Verify input wasn't modified
    assert_messages_equal([msg_in], [backup])

    # Verify output type
    assert isinstance(msg_out, AxisArray)

    # Verify axis was removed
    assert "freq" not in msg_out.dims
    assert "freq" not in msg_out.axes
    assert msg_out.dims == ["time", "ch"]

    # Verify output shape
    assert msg_out.data.shape == (10, 5)

    # Verify data correctness
    np_func = getattr(np, operation.value)
    expected = np_func(msg_in.data, axis=2)
    assert np.allclose(msg_out.data, expected)


@pytest.mark.parametrize("axis", ["time", "ch", "freq"])
def test_aggregate_transformer_different_axes(axis: str):
    """Test AggregateTransformer can aggregate along different axes."""
    msg_in = get_simple_msg(n_times=10, n_chans=5, n_freqs=8)

    transformer = AggregateTransformer(AggregateSettings(axis=axis, operation=AggregationFunction.MEAN))
    msg_out = transformer(msg_in)

    # Verify the specified axis was removed
    assert axis not in msg_out.dims
    assert axis not in msg_out.axes

    # Verify remaining dims
    expected_dims = [d for d in ["time", "ch", "freq"] if d != axis]
    assert msg_out.dims == expected_dims

    # Verify shape
    axis_idx = msg_in.get_axis_idx(axis)
    expected_shape = list(msg_in.data.shape)
    expected_shape.pop(axis_idx)
    assert msg_out.data.shape == tuple(expected_shape)

    # Verify data
    expected = np.mean(msg_in.data, axis=axis_idx)
    assert np.allclose(msg_out.data, expected)


def test_aggregate_transformer_none_raises():
    """Test that AggregationFunction.NONE raises an error."""
    msg_in = get_simple_msg()

    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=AggregationFunction.NONE))

    with pytest.raises(ValueError, match="NONE is not supported"):
        transformer(msg_in)


@pytest.mark.parametrize(
    "operation",
    [
        AggregationFunction.NANMEAN,
        AggregationFunction.NANSUM,
        AggregationFunction.NANMAX,
        AggregationFunction.NANMIN,
        AggregationFunction.NANSTD,
        AggregationFunction.NANMEDIAN,
    ],
)
def test_aggregate_transformer_nan_operations(operation: AggregationFunction):
    """Test AggregateTransformer with NaN-aware operations."""
    msg_in = get_simple_msg()
    # Introduce some NaN values
    msg_in.data[0, 0, 0] = np.nan
    msg_in.data[5, 2, 3] = np.nan

    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=operation))
    msg_out = transformer(msg_in)

    # Verify output doesn't have NaN where nan-operations should have handled it
    np_func = getattr(np, operation.value)
    expected = np_func(msg_in.data, axis=2)
    assert np.allclose(msg_out.data, expected, equal_nan=True)


@pytest.mark.parametrize("operation", [AggregationFunction.ARGMIN, AggregationFunction.ARGMAX])
def test_aggregate_transformer_argminmax(operation: AggregationFunction):
    """Test AggregateTransformer with argmin/argmax operations."""
    msg_in = get_simple_msg()

    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=operation))
    msg_out = transformer(msg_in)

    # Verify output shape (axis removed)
    assert msg_out.data.shape == (10, 5)
    assert "freq" not in msg_out.dims

    # Verify data correctness. The result is the *coordinate* of the extremum,
    # not its index -- the index would refer to an axis this transformer just
    # dropped. `freq` is gain=2.0, offset=1.0, so the two differ.
    np_func = getattr(np, operation.value)
    expected = msg_in.axes["freq"].value(np_func(msg_in.data, axis=2))
    assert np.allclose(msg_out.data, expected)


@pytest.mark.parametrize("operation", [AggregationFunction.ARGMIN, AggregationFunction.ARGMAX])
def test_aggregate_argminmax_matches_ranged(operation: AggregationFunction):
    """Aggregate and RangedAggregate answer ARG* the same way.

    The invariant behind the divergence reported in #192: a band spanning the
    whole axis is the same question the full-axis reduction asks, so the two
    must agree. Pinned across both transformers so a future change to either
    cannot reintroduce the split.
    """
    msg_in = get_simple_msg()

    full = AggregateTransformer(AggregateSettings(axis="freq", operation=operation))(msg_in)

    freq = msg_in.axes["freq"].value(np.arange(msg_in.data.shape[2]))
    ranged = RangedAggregateTransformer(
        RangedAggregateSettings(axis="freq", bands=[(freq[0], freq[-1])], operation=operation)
    )(msg_in)

    # RangedAggregate keeps the axis with one entry per band; Aggregate drops it.
    assert np.allclose(full.data, ranged.data[..., 0])


@pytest.mark.parametrize("operation", [AggregationFunction.ARGMIN, AggregationFunction.ARGMAX])
def test_aggregate_argminmax_bare_axis_is_index(operation: AggregationFunction):
    """With no axis metadata the coordinates are 0, 1, 2, ... -- i.e. the index."""
    data = np.arange(3 * 8, dtype=float).reshape(3, 8)
    np.random.default_rng(0).shuffle(data, axis=1)
    msg_in = AxisArray(data=data, dims=["ch", "freq"], axes=frozendict({}), key="bare")

    msg_out = AggregateTransformer(AggregateSettings(axis="freq", operation=operation))(msg_in)

    np_func = getattr(np, operation.value)
    assert np.allclose(msg_out.data, np_func(data, axis=1))


def test_aggregate_transformer_trapezoid():
    """Test AggregateTransformer with trapezoid integration."""
    msg_in = get_simple_msg(n_times=5, n_chans=3, n_freqs=10)

    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=AggregationFunction.TRAPEZOID))
    msg_out = transformer(msg_in)

    # Verify output shape
    assert msg_out.data.shape == (5, 3)
    assert "freq" not in msg_out.dims

    # Calculate expected result using axis coordinates
    freq_axis = msg_in.axes["freq"]
    x = freq_axis.value(np.arange(msg_in.data.shape[2]))
    expected = np.trapezoid(msg_in.data, x=x, axis=2)

    assert np.allclose(msg_out.data, expected)


def test_aggregate_transformer_trapezoid_coordinate_axis():
    """Test trapezoid integration with CoordinateAxis."""
    n_times, n_chans, n_freqs = 5, 3, 10
    data = np.arange(n_times * n_chans * n_freqs, dtype=float).reshape(n_times, n_chans, n_freqs)
    freq_values = np.array([1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0, 29.0, 37.0, 46.0])
    msg_in = AxisArray(
        data=data,
        dims=["time", "ch", "freq"],
        axes=frozendict(
            {
                "time": AxisArray.TimeAxis(fs=100.0, offset=0.0),
                "freq": AxisArray.CoordinateAxis(data=freq_values, dims=["freq"], unit="Hz"),
            }
        ),
    )

    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=AggregationFunction.TRAPEZOID))
    msg_out = transformer(msg_in)

    # Calculate expected using the coordinate values
    expected = np.trapezoid(msg_in.data, x=freq_values, axis=2)
    assert np.allclose(msg_out.data, expected)


def test_aggregate_transformer_preserves_other_axes():
    """Test that non-aggregated axes are preserved correctly."""
    msg_in = get_simple_msg()

    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=AggregationFunction.MEAN))
    msg_out = transformer(msg_in)

    # Verify time axis preserved
    assert "time" in msg_out.axes
    assert msg_out.axes["time"] == msg_in.axes["time"]

    # Verify ch axis preserved
    assert "ch" in msg_out.axes
    ch_ax_in = msg_in.axes["ch"]
    ch_ax_out = msg_out.axes["ch"]
    assert np.array_equal(ch_ax_out.data, ch_ax_in.data)


def test_aggregate_transformer_multiple_calls():
    """Test that transformer works correctly with multiple calls."""
    transformer = AggregateTransformer(AggregateSettings(axis="freq", operation=AggregationFunction.SUM))

    for i in range(3):
        msg_in = get_simple_msg()
        msg_in.data = msg_in.data + i * 1000  # Different data each time

        msg_out = transformer(msg_in)

        expected = np.sum(msg_in.data, axis=2)
        assert np.allclose(msg_out.data, expected)


def test_aggregate_empty_mean():
    from ezmsg.sigproc.aggregate import AggregateSettings, AggregateTransformer, AggregationFunction

    proc = AggregateTransformer(AggregateSettings(axis="ch", operation=AggregationFunction.MEAN))
    empty = make_empty_msg()
    result = proc(empty)
    assert result.data.shape == (0,)


def test_aggregate_empty_sum():
    from ezmsg.sigproc.aggregate import AggregateSettings, AggregateTransformer, AggregationFunction

    proc = AggregateTransformer(AggregateSettings(axis="ch", operation=AggregationFunction.SUM))
    empty = make_empty_msg()
    result = proc(empty)
    assert result.data.shape == (0,)


def test_ranged_aggregate_empty_passthrough():
    from ezmsg.sigproc.aggregate import RangedAggregateSettings, RangedAggregateTransformer

    proc = RangedAggregateTransformer(RangedAggregateSettings(bands=None))
    empty = make_empty_msg()
    result = proc(empty)
    check_empty_result(result)


async def test_ranged_aggregate_passthrough_async():
    """`bands=None` passes through on the async path too.

    `BaseTransformerUnit` awaits `__acall__`, so this -- not `__call__` -- is
    the path a RangedAggregate takes inside a graph. It used to fall through to
    `_reset_state` and raise on iterating `None`.
    """
    proc = RangedAggregateTransformer(RangedAggregateSettings(axis="freq", bands=None))
    msg = get_simple_msg()
    assert await proc.__acall__(msg) is msg


async def test_ranged_aggregate_passthrough_resume_async():
    """Resuming from passthrough on the async path rebuilds the slices."""
    msg = get_simple_msg()
    freq = msg.axes["freq"].value(np.arange(msg.data.shape[2]))

    proc = RangedAggregateTransformer(RangedAggregateSettings(axis="freq", bands=[(freq[0], freq[3])]))
    first = await proc.__acall__(msg)

    proc.update_settings(RangedAggregateSettings(axis="freq", bands=None))
    assert await proc.__acall__(msg) is msg

    proc.update_settings(RangedAggregateSettings(axis="freq", bands=[(freq[4], freq[-1])]))
    second = await proc.__acall__(msg)

    # Different bands -> different means; the first band's slices are not reused.
    assert not np.allclose(first.data, second.data)


# ============== MLX Tests ==============
@requires_mlx
@pytest.mark.parametrize(
    "operation",
    [
        AggregationFunction.MEAN,
        AggregationFunction.SUM,
        AggregationFunction.MAX,
        AggregationFunction.MIN,
        AggregationFunction.STD,
        AggregationFunction.MEDIAN,
    ],
)
def test_ranged_aggregate_mlx(operation: AggregationFunction):
    """RangedAggregateTransformer on MLX arrays should match numpy results."""
    import mlx.core as mx

    bands = [(5.0, 20.0), (30.0, 50.0)]
    n_times, n_chans, n_freqs = 100, 8, 100

    np_data = np.arange(n_times * n_chans * n_freqs, dtype=np.float32).reshape(n_times, n_chans, n_freqs)
    axes = frozendict(
        {
            "time": AxisArray.TimeAxis(fs=1024.0, offset=0.0),
            "freq": AxisArray.LinearAxis(gain=1.0, offset=0.0, unit="Hz"),
        }
    )
    dims = ["time", "ch", "freq"]

    msg_np = AxisArray(data=np_data, dims=dims, axes=axes)
    msg_mx = AxisArray(data=mx.array(np_data), dims=dims, axes=axes)

    xformer_np = RangedAggregateTransformer(RangedAggregateSettings(axis="freq", bands=bands, operation=operation))
    xformer_mx = RangedAggregateTransformer(RangedAggregateSettings(axis="freq", bands=bands, operation=operation))

    result_np = xformer_np(msg_np)
    result_mx = xformer_mx(msg_mx)

    assert isinstance(result_mx.data, mx.array), f"Expected mx.array, got {type(result_mx.data)}"
    assert result_mx.data.shape == result_np.data.shape
    assert result_mx.dims == result_np.dims
    np.testing.assert_allclose(np.asarray(result_mx.data), result_np.data.astype(np.float32), rtol=1e-5, atol=1e-5)


@requires_mlx
def test_ranged_aggregate_mlx_trapezoid():
    """Trapezoid falls back to numpy but should still work with MLX input."""
    import mlx.core as mx

    bands = [(5.0, 20.0), (30.0, 50.0)]
    n_times, n_chans, n_freqs = 50, 4, 100
    np_data = np.arange(n_times * n_chans * n_freqs, dtype=np.float32).reshape(n_times, n_chans, n_freqs)
    axes = frozendict(
        {
            "time": AxisArray.TimeAxis(fs=1024.0, offset=0.0),
            "freq": AxisArray.LinearAxis(gain=1.0, offset=0.0, unit="Hz"),
        }
    )

    msg_np = AxisArray(data=np_data, dims=["time", "ch", "freq"], axes=axes)
    msg_mx = AxisArray(data=mx.array(np_data), dims=["time", "ch", "freq"], axes=axes)

    xformer_np = RangedAggregateTransformer(
        RangedAggregateSettings(axis="freq", bands=bands, operation=AggregationFunction.TRAPEZOID)
    )
    xformer_mx = RangedAggregateTransformer(
        RangedAggregateSettings(axis="freq", bands=bands, operation=AggregationFunction.TRAPEZOID)
    )

    result_np = xformer_np(msg_np)
    result_mx = xformer_mx(msg_mx)

    # Trapezoid falls back to numpy then converts back to MLX
    assert isinstance(result_mx.data, mx.array)
    np.testing.assert_allclose(np.asarray(result_mx.data), result_np.data.astype(np.float32), rtol=1e-5, atol=1e-5)


@requires_mlx
@pytest.mark.benchmark(group="ranged-aggregate")
@pytest.mark.parametrize("n_channels", [32, 256, 1024])
@pytest.mark.parametrize("backend", ["numpy", "mlx"])
def test_ranged_aggregate_benchmark(backend, n_channels, benchmark):
    """Benchmark RangedAggregateTransformer: numpy vs MLX."""
    bands = [(5.0, 50.0), (50.0, 100.0), (100.0, 200.0), (200.0, 400.0)]
    n_times = 125
    n_freqs = 501  # Typical positive-freq output for 1000-sample FFT

    rng = np.random.default_rng(42)
    np_data = rng.standard_normal((n_times, n_channels, n_freqs)).astype(np.float32)
    axes = frozendict(
        {
            "time": AxisArray.LinearAxis(gain=0.5, offset=0.0),
            "freq": AxisArray.LinearAxis(gain=1.0, offset=0.0, unit="Hz"),
        }
    )
    dims = ["time", "ch", "freq"]

    if backend == "mlx":
        import mlx.core as mx

        msg = AxisArray(data=mx.array(np_data), dims=dims, axes=axes)
    else:
        msg = AxisArray(data=np_data, dims=dims, axes=axes)

    settings = RangedAggregateSettings(axis="freq", bands=bands, operation=AggregationFunction.MEAN)
    xformer = RangedAggregateTransformer(settings)

    # Warmup
    warmup = xformer(msg)
    if backend == "mlx":
        mx.eval(warmup.data)

    def run():
        result = xformer(msg)
        if backend == "mlx":
            mx.eval(result.data)
        return result

    result = benchmark(run)

    if backend == "mlx":
        import mlx.core as mx

        assert isinstance(result.data, mx.array)


def test_ranged_aggregate_coordinate_axis_vector_owned():
    """The cached coordinate vector and output axis must not alias input axis memory."""
    freq_data = np.arange(8, dtype=float)
    shared_freq_axis = AxisArray.CoordinateAxis(data=freq_data, dims=["freq"])
    messages = [
        AxisArray(
            data=np.arange(4 * 2 * 8, dtype=float).reshape(4, 2, 8),
            dims=["time", "ch", "freq"],
            axes={
                "time": AxisArray.TimeAxis(fs=100.0, offset=offset),
                "freq": shared_freq_axis,
            },
            key="test_owned_ax_vec",
        )
        for offset in (0.0, 0.04)
    ]

    xformer = RangedAggregateTransformer(
        RangedAggregateSettings(
            axis="freq",
            bands=[(1.0, 3.0), (4.0, 6.0)],
            operation=AggregationFunction.TRAPEZOID,
        )
    )
    out_first = xformer(messages[0])
    assert not np.shares_memory(xformer._state.ax_vec, freq_data)
    assert np.array_equal(out_first.axes["freq"].data, np.array([2.0, 5.0]))

    # Simulate transport-buffer reuse: the first message's axis memory is overwritten.
    freq_data[:] = -1.0
    out_second = xformer(messages[1])

    assert out_second.axes["freq"] is out_first.axes["freq"]
    assert np.array_equal(out_second.data, out_first.data)


def test_ranged_aggregate_coordinate_axis_string_labels():
    """String coordinate axes get 'first - last' labels from the matched entries."""
    label_axis = AxisArray.CoordinateAxis(data=np.array(["a", "b", "c", "d"]), dims=["ch"])
    msg = AxisArray(
        data=np.arange(3 * 4, dtype=float).reshape(3, 4),
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=100.0, offset=0.0),
            "ch": label_axis,
        },
        key="test_str_labels",
    )
    xformer = RangedAggregateTransformer(
        RangedAggregateSettings(
            axis="ch",
            bands=[("a", "b"), ("c", "d")],
            operation=AggregationFunction.MEAN,
        )
    )
    out = xformer(msg)
    assert list(out.axes["ch"].data) == ["a - b", "c - d"]
    assert np.array_equal(out.data, np.stack([msg.data[:, :2].mean(axis=1), msg.data[:, 2:].mean(axis=1)], axis=1))


@pytest.mark.parametrize("stream_dim", [None, "win"], ids=["undeclared", "declared"])
def test_ranged_aggregate_rejects_stream_dim(stream_dim):
    """The stream dim's coordinates move every chunk, so bands cached along it would go stale."""
    axis = stream_dim or "time"
    msg = AxisArray(
        data=np.zeros((10, 3)),
        dims=[axis, "ch"],
        axes={axis: AxisArray.TimeAxis(fs=100.0, offset=0.0)},
        stream_dim=stream_dim,
    )
    xformer = RangedAggregateTransformer(RangedAggregateSettings(axis=axis, bands=[(0.0, 0.05)]))
    with pytest.raises(ValueError, match="stream dim"):
        xformer(msg)


def test_ranged_aggregate_allows_time_on_undeclared_windows():
    """Undeclared ``(win, time, ch)``: the stream dim is guessed as ``win``, so ``time`` is a valid axis."""
    msg = AxisArray(
        data=np.ones((2, 10, 3)),
        dims=["win", "time", "ch"],
        axes={"win": AxisArray.TimeAxis(fs=10.0), "time": AxisArray.TimeAxis(fs=100.0)},
    )
    out = RangedAggregateTransformer(RangedAggregateSettings(axis="time", bands=[(0.0, 0.05)]))(msg)
    assert out.data.shape == (2, 1, 3)


# ---- shared slice runner ----------------------------------------------------


def test_aggregate_slices_requires_coordinates_when_the_op_needs_them():
    """Silently integrating against sample indices, or returning a bare index,
    is worse than refusing: both produce a plausible number that is wrong."""
    from ezmsg.sigproc.aggregate import aggregate_slices, needs_coordinates

    data = np.ones((10, 2))
    for op in (AggregationFunction.TRAPEZOID, AggregationFunction.ARGMIN, AggregationFunction.ARGMAX):
        assert needs_coordinates(op)
        with pytest.raises(ValueError, match="needs the axis coordinates"):
            aggregate_slices(data, [slice(0, 5)], 0, op)

    assert not needs_coordinates(AggregationFunction.MEAN)
    assert needs_coordinates((AggregationFunction.MEAN, AggregationFunction.ARGMAX))
    assert not needs_coordinates((AggregationFunction.MEAN, AggregationFunction.MAX))
    # A value-only op needs nothing.
    aggregate_slices(data, [slice(0, 5)], 0, AggregationFunction.MEAN)


def test_aggregate_slices_rejects_mismatched_coordinates():
    from ezmsg.sigproc.aggregate import aggregate_slices

    with pytest.raises(ValueError, match="entries but data spans"):
        aggregate_slices(
            np.ones((10, 2)),
            [slice(0, 5)],
            0,
            AggregationFunction.ARGMAX,
            coordinates=np.arange(3.0),
        )


def test_aggregate_slices_index_conversion_can_be_disabled():
    """AggregateTransformer's contract is a raw index; the flag preserves it."""
    from ezmsg.sigproc.aggregate import aggregate_slices

    data = np.zeros((10, 1))
    data[7, 0] = 1.0
    coords = np.arange(10) * 0.1

    converted = aggregate_slices(data, [slice(0, 10)], 0, AggregationFunction.ARGMAX, coordinates=coords)
    raw = aggregate_slices(data, [slice(0, 10)], 0, AggregationFunction.ARGMAX, index_to_coordinate=False)
    np.testing.assert_allclose(converted[0, 0], 0.7)
    assert raw[0, 0] == 7


def test_aggregate_slices_empty_slice_list():
    from ezmsg.sigproc.aggregate import aggregate_slices

    out = aggregate_slices(np.ones((10, 2)), [], 0, AggregationFunction.MEAN)
    assert out.shape == (0, 2)
