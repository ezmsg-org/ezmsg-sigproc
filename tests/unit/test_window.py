import copy
from dataclasses import replace

import numpy as np
import pytest
import sparse
from ezmsg.util.messages.axisarray import AxisArray
from frozendict import frozendict

from ezmsg.sigproc.window import WindowSettings, WindowTransformer
from tests.helpers.empty_time import check_empty_result, check_state_not_corrupted, make_empty_msg, make_msg
from tests.helpers.util import assert_messages_equal, calculate_expected_windows, requires_mlx


def test_window_gen_nodur():
    """
    Test window generator method when window_dur is None. Should be a simple pass through.
    """
    nchans = 64
    data_len = 20
    data = np.arange(nchans * data_len, dtype=float).reshape((nchans, data_len))
    test_msg = AxisArray(
        data=data,
        dims=["ch", "time"],
        axes=frozendict(
            {
                "time": AxisArray.TimeAxis(fs=500.0, offset=0.0),
                "ch": AxisArray.CoordinateAxis(data=np.arange(nchans).astype(str), unit="label", dims=["ch"]),
            }
        ),
        key="test_window_gen_nodur",
    )
    backup = [copy.deepcopy(test_msg)]
    proc = WindowTransformer(window_dur=None)
    result = proc(test_msg)
    assert_messages_equal([test_msg], backup)
    assert result is test_msg
    assert np.shares_memory(result.data, test_msg.data)


@pytest.mark.parametrize("msg_block_size", [60, 1, 5, 10, 100])
@pytest.mark.parametrize("newaxis", ["win", None])
@pytest.mark.parametrize("win_dur", [0.3, 1.0])
@pytest.mark.parametrize("win_shift", [0.2, 1.0, None])
@pytest.mark.parametrize("zero_pad", ["input", "shift", "none"])
@pytest.mark.parametrize("fs", [100.0, 500.0])
@pytest.mark.parametrize("anchor", ["beginning", "middle", "end"])
@pytest.mark.parametrize("time_ax", [0, 1])
def test_window_generator(
    msg_block_size: int,
    newaxis: str | None,
    win_dur: float,
    win_shift: float | None,
    zero_pad: str,
    fs: float,
    anchor: str,
    time_ax: int,
):
    nchans = 5

    shift_len = int(win_shift * fs) if win_shift is not None else None
    win_len = int(win_dur * fs)
    data_len = 2 * max(win_len, msg_block_size)
    if win_shift is not None:
        data_len += shift_len - 1
    tvec = np.arange(data_len) / fs
    data = np.arange(nchans * data_len, dtype=float).reshape((nchans, data_len))
    # Below, we transpose the individual messages if time_ax == 0.

    # Instantiate the processor
    proc = WindowTransformer(
        axis="time",
        newaxis=newaxis,
        window_dur=win_dur,
        window_shift=win_shift,
        zero_pad_until=zero_pad,
        anchor=anchor,
    )

    # Create inputs
    template_msg = AxisArray(
        data[..., ()],
        dims=["ch", "time"] if time_ax == 1 else ["time", "ch"],
        axes=frozendict(
            {
                "time": AxisArray.TimeAxis(fs=fs, offset=0.0),
                "ch": AxisArray.CoordinateAxis(data=np.arange(nchans).astype(str), unit="label", dims=["ch"]),
            }
        ),
        key="test_window_generator",
    )
    n_msgs = int(np.ceil(data_len / msg_block_size))
    in_msgs = []
    for msg_ix in range(n_msgs):
        msg_data = data[..., msg_ix * msg_block_size : (msg_ix + 1) * msg_block_size]
        if time_ax == 0:
            msg_data = np.ascontiguousarray(msg_data.T)
        in_msgs.append(
            replace(
                template_msg,
                data=msg_data,
                axes={
                    **template_msg.axes,
                    "time": replace(template_msg.axes["time"], offset=tvec[msg_ix * msg_block_size]),
                },
            )
        )
    backup = copy.deepcopy(in_msgs)

    # Do the actual processing.
    out_msgs = [proc(_) for _ in in_msgs]

    assert_messages_equal(in_msgs, backup)

    # Post-process the results to yield a single data array and a single vector of offsets.
    win_ax = time_ax
    # time_ax = win_ax + 1

    # Check each return value's metadata (offsets checked at end)
    expected_dims = template_msg.dims[:time_ax] + [newaxis or "win"] + template_msg.dims[time_ax:]
    for msg in out_msgs:
        assert msg.axes["time"].gain == 1 / fs
        assert msg.dims == expected_dims
        assert (newaxis or "win") in msg.axes
        if win_shift is None:
            assert hasattr(msg.axes[newaxis or "win"], "data")  # CoordinateAxis: 1:1 windows have no regular step
        else:
            assert msg.axes[(newaxis or "win")].gain == shift_len / fs

    result = np.concatenate([_.data for _ in out_msgs], win_ax)
    offsets = np.hstack([_.axes[newaxis or "win"].value(np.arange(_.data.shape[win_ax])) for _ in out_msgs])

    # Calculate the expected results for comparison.
    expected, tvec = calculate_expected_windows(
        data,
        fs,
        win_shift,
        zero_pad,
        anchor,
        msg_block_size,
        shift_len,
        win_len,
        nchans,
        data_len,
        n_msgs,
        win_ax,
    )

    # Compare results to expected
    if win_shift is None:
        assert len(out_msgs) == len(in_msgs)
    assert np.allclose(result, expected)
    assert np.allclose(offsets, tvec)


@pytest.mark.parametrize("win_dur", [0.3, 1.0])
@pytest.mark.parametrize("win_shift", [0.2, 1.0, None])
@pytest.mark.parametrize("zero_pad", ["input", "shift", "none"])
def test_sparse_window(
    win_dur: float,
    win_shift: float | None,
    zero_pad: str,
):
    msg_block_size = 60
    fs = 100.0
    nchans = 5

    # Create sparse data
    shift_len = int(win_shift * fs) if win_shift is not None else None
    win_len = int(win_dur * fs)
    data_len = 2 * max(win_len, msg_block_size)
    if win_shift is not None:
        data_len += shift_len - 1
    tvec = np.arange(data_len) / fs
    rng = np.random.default_rng()
    s = sparse.random((data_len, nchans), density=0.1, random_state=rng) > 0

    # Create WindowTransformer
    proc = WindowTransformer(
        axis="time",
        newaxis="win",
        window_dur=win_dur,
        window_shift=win_shift,
        zero_pad_until=zero_pad,
        anchor="beginning",
    )

    template_msg = AxisArray(
        data=s[:0],
        dims=["time", "ch"],
        axes=frozendict(
            {
                "time": AxisArray.TimeAxis(fs=fs, offset=0.0),
                "ch": AxisArray.CoordinateAxis(data=np.arange(nchans).astype(str), unit="label", dims=["ch"]),
            }
        ),
        key="test_sparse_window",
    )
    n_msgs = int(np.ceil(data_len / msg_block_size))
    in_msgs = [
        replace(
            template_msg,
            data=s[msg_ix * msg_block_size : (msg_ix + 1) * msg_block_size],
            axes={
                **template_msg.axes,
                "time": replace(template_msg.axes["time"], offset=tvec[msg_ix * msg_block_size]),
            },
        )
        for msg_ix in range(n_msgs)
    ]

    # Process messages
    out_msgs = [proc(_) for _ in in_msgs]

    # Assert per-message shape and collect total number of windows and window time vector
    nwins = 0
    win_tvec = []
    for om in out_msgs:
        assert om.dims == ["win", "time", "ch"]
        assert om.data.shape[1] == win_len
        assert om.data.shape[2] == nchans
        nwins += om.data.shape[0]
        win_tvec.append(om.axes["win"].value(np.arange(om.data.shape[0])))
    win_tvec = np.hstack(win_tvec)

    # Calculate the expected time vector; note this method expects data time axis to be last.
    _, expected_tvec = calculate_expected_windows(
        np.arange(nchans * data_len).reshape((nchans, data_len)),
        fs,
        win_shift,
        zero_pad,
        "beginning",
        msg_block_size,
        shift_len,
        win_len,
        nchans,
        data_len,
        n_msgs,
        0,
    )

    assert nwins == len(expected_tvec)
    assert np.allclose(win_tvec, expected_tvec)


def test_window_empty_passthrough():
    from ezmsg.sigproc.window import WindowTransformer

    proc = WindowTransformer(window_dur=None)
    result = proc(make_empty_msg())
    check_empty_result(result)


def test_window_empty_first():
    from ezmsg.sigproc.window import WindowSettings, WindowTransformer

    proc = WindowTransformer(
        WindowSettings(axis="time", newaxis="win", window_dur=0.1, window_shift=0.05, zero_pad_until="shift")
    )
    empty = make_empty_msg()
    normal = make_msg()
    result = proc(empty)
    assert result.data.size >= 0  # Just check no crash
    check_state_not_corrupted(proc, normal, time_dim="time")


def test_window_empty_with_shift():
    from ezmsg.sigproc.window import WindowSettings, WindowTransformer

    proc = WindowTransformer(
        WindowSettings(axis="time", newaxis="win", window_dur=0.1, window_shift=0.05, zero_pad_until="shift")
    )
    normal = make_msg()
    empty = make_empty_msg()
    _ = proc(normal)
    result = proc(empty)
    assert result.data.size >= 0  # Just check no crash
    check_state_not_corrupted(proc, normal, time_dim="time")


@requires_mlx
@pytest.mark.benchmark(group="window")
@pytest.mark.parametrize("n_channels", [32, 256, 1024])
@pytest.mark.parametrize("backend", ["mlx", "numpy"])
def test_window_benchmark(backend, n_channels, benchmark):
    """Benchmark WindowTransformer: numpy vs MLX input."""
    fs = 1000.0
    chunk_samples = 256
    n_chunks = 20
    window_dur = 0.5
    window_shift = 0.1

    rng = np.random.default_rng(42)
    chunks = []
    for i in range(n_chunks):
        d = rng.standard_normal((chunk_samples, n_channels)).astype(np.float32)
        _time_axis = AxisArray.TimeAxis(fs=fs, offset=i * chunk_samples / fs)
        axes = frozendict(
            {
                "time": _time_axis,
                "ch": AxisArray.CoordinateAxis(data=np.arange(n_channels).astype(str), dims=["ch"]),
            }
        )
        if backend == "mlx":
            import mlx.core as mx

            chunks.append(AxisArray(mx.array(d), dims=["time", "ch"], axes=axes, key="bench"))
        else:
            chunks.append(AxisArray(d, dims=["time", "ch"], axes=axes, key="bench"))

    xformer = WindowTransformer(
        axis="time",
        newaxis="win",
        window_dur=window_dur,
        window_shift=window_shift,
        zero_pad_until="none",
    )

    # Warmup
    warmup = xformer(chunks[0])
    if backend == "mlx":
        import mlx.core as mx

        mx.eval(warmup.data)

    def process_all_chunks():
        outputs = [xformer(chunk) for chunk in chunks[1:]]
        if backend == "mlx":
            mx.eval(*[o.data for o in outputs])
        return outputs

    benchmark(process_all_chunks)


# --- Unit output shapes ---


def _batch_msgs(chunk_lens, fs=1000.0, n_ch=4, seed=0):
    """Input messages of the given sample counts, carrying contiguous data."""
    rng = np.random.default_rng(seed)
    total = sum(chunk_lens)
    data = rng.standard_normal((total, n_ch))
    msgs, start = [], 0
    for n in chunk_lens:
        msgs.append(
            AxisArray(
                data=data[start : start + n],
                dims=["time", "ch"],
                key="batch",
                axes={"time": AxisArray.TimeAxis(fs=fs, offset=start / fs)},
            )
        )
        start += n
    return msgs, data


def _drive_unit(settings, msgs):
    import asyncio

    from ezmsg.sigproc.window import Window

    async def _run():
        unit = Window(settings)
        unit.create_processor()
        out = []
        for msg in msgs:
            async for _, ret in unit.on_signal(msg):
                out.append(ret)
        return out

    return asyncio.run(_run())


def test_unit_split_defaults_axis_to_first_dim():
    """Regression: the unit resolved the target axis from SETTINGS.axis, so the
    documented `axis=None` default raised KeyError(None) inside a bare `except`
    -- every message swallowed, the stream silently dead for the whole run."""
    fs, win = 1000.0, 20
    msgs, data = _batch_msgs([30] * 8, fs=fs)
    settings = WindowSettings(
        axis=None, newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none"
    )
    outs = _drive_unit(settings, msgs)

    assert len(outs) == 240 // win
    assert all(o.data.shape[0] == win for o in outs)
    assert np.array_equal(np.concatenate([o.data for o in outs], axis=0), data)
    assert np.allclose([o.axes["time"].offset for o in outs], np.arange(240 // win) * win / fs)


def test_batcher_emits_without_win_axis():
    """Windows tile the target axis, so no `win` axis is added and the offset stays absolute."""
    fs, win = 1000.0, 20
    msgs, data = _batch_msgs([1] * 100, fs=fs)
    proc = WindowTransformer(
        axis="time", newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none", batch_windows=True
    )
    outs = [proc(m) for m in msgs]
    emitted = [o for o in outs if o.data.shape[0]]

    assert all(o.dims == ["time", "ch"] for o in outs)
    assert all("win" not in o.axes for o in outs)
    assert len(emitted) == 5
    assert np.array_equal(np.concatenate([o.data for o in emitted], axis=0), data)
    assert np.allclose([o.axes["time"].offset for o in emitted], np.arange(5) * win / fs)


def test_batcher_multiple_windows_in_one_message():
    """A chunk that completes several windows emits them as one contiguous run --
    the whole point of batching is fewer, larger messages."""
    fs, win = 1000.0, 20
    # 19 samples buffered, then a 22-sample chunk => 41 buffered => 2 windows.
    msgs, data = _batch_msgs([19, 22], fs=fs)
    proc = WindowTransformer(
        axis="time", newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none", batch_windows=True
    )
    first, second = (proc(m) for m in msgs)

    assert first.data.shape[0] == 0  # 19 < 20: nothing complete yet
    assert second.data.shape[0] == 2 * win  # both windows, one message
    assert np.array_equal(second.data, data[: 2 * win])
    assert second.axes["time"].offset == 0.0
    # The leftover sample stays buffered rather than being emitted or dropped.
    assert proc._state.buffer_len == 41 - 2 * win


def test_batcher_output_is_always_a_multiple_of_the_window():
    """The size guarantee batcher mode does (and does not) make."""
    fs, win = 1000.0, 20
    msgs, _ = _batch_msgs([7, 31, 3, 60, 5], fs=fs)
    proc = WindowTransformer(
        axis="time", newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none", batch_windows=True
    )
    lengths = [proc(m).data.shape[0] for m in msgs]
    assert all(n % win == 0 for n in lengths)
    assert max(lengths) > win  # at least one message carried 2+ windows


def test_batcher_unit_yields_once_per_message():
    """The Unit must not try to split a batcher message: there is no `win` axis,
    and splitting would undo the batching."""
    fs, win = 1000.0, 20
    msgs, data = _batch_msgs([30] * 8, fs=fs)
    settings = WindowSettings(
        axis="time", newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none", batch_windows=True
    )
    outs = _drive_unit(settings, msgs)

    # 240 samples => 12 windows, but delivered in far fewer messages.
    assert sum(o.data.shape[0] for o in outs) == 240
    assert len(outs) < 12
    assert np.array_equal(np.concatenate([o.data for o in outs], axis=0), data)
    offsets = [o.axes["time"].offset for o in outs]
    assert offsets == sorted(offsets)


def test_batcher_not_engaged_when_windows_do_not_tile():
    """Overlap and gaps still need the `win` axis, and the Unit still splits."""
    fs, win = 1000.0, 20
    msgs, _ = _batch_msgs([30] * 8, fs=fs)
    for shift in (win // 2, win * 2):  # overlapping, then gapped
        settings = WindowSettings(
            axis="time", newaxis=None, window_dur=win / fs, window_shift=shift / fs, zero_pad_until="none"
        )
        proc = WindowTransformer(settings)
        assert not proc.is_batcher
        assert "win" in proc(msgs[0]).dims
        outs = _drive_unit(settings, msgs)
        assert all(o.dims == ["time", "ch"] for o in outs)
        assert all(o.data.shape[0] == win for o in outs)  # Unit split them 1:N


def test_batcher_rejects_meaningless_anchor():
    for anchor in ("end", "middle"):
        with pytest.raises(ValueError, match="no meaning with batch_windows"):
            WindowTransformer(
                axis="time", newaxis=None, window_dur=0.02, window_shift=0.02, anchor=anchor, batch_windows=True
            )
    # Anchors remain valid wherever a per-window origin exists.
    WindowTransformer(axis="time", newaxis="win", window_dur=0.02, window_shift=0.02, anchor="end")
    WindowTransformer(axis="time", newaxis=None, window_dur=0.02, window_shift=0.02, anchor="end")
    WindowTransformer(axis="time", newaxis=None, window_dur=0.02, window_shift=0.01, anchor="end")


def test_batch_windows_requires_tiling_and_no_win_axis():
    with pytest.raises(ValueError, match="batch_windows requires newaxis=None"):
        WindowTransformer(axis="time", newaxis="win", window_dur=0.02, window_shift=0.02, batch_windows=True)
    for shift in (0.01, 0.04, None):
        with pytest.raises(ValueError, match="batch_windows requires window_shift == window_dur"):
            WindowTransformer(axis="time", newaxis=None, window_dur=0.02, window_shift=shift, batch_windows=True)


def test_unit_yields_exact_duration_messages_by_default():
    """The default for `newaxis=None`: one message per window, each exactly
    `window_dur` long -- what asking for a window_dur most obviously means."""
    fs, win = 1000.0, 20
    msgs, data = _batch_msgs([30] * 8, fs=fs)
    settings = WindowSettings(
        axis="time", newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none"
    )
    assert not WindowTransformer(settings).is_batcher
    outs = _drive_unit(settings, msgs)

    assert len(outs) == 240 // win
    assert all(o.dims == ["time", "ch"] for o in outs)
    assert all("win" not in o.axes for o in outs)
    assert all(o.data.shape[0] == win for o in outs)  # exactly window_dur, never a multiple
    assert np.array_equal(np.concatenate([o.data for o in outs], axis=0), data)
    assert np.allclose([o.axes["time"].offset for o in outs], np.arange(240 // win) * win / fs)


def test_unit_exact_duration_survives_an_oversized_input():
    """Even when one input completes several windows, the unit still publishes
    them one at a time at exactly window_dur."""
    fs, win = 1000.0, 20
    msgs, data = _batch_msgs([19, 81], fs=fs)  # second chunk completes 5 windows at once
    settings = WindowSettings(
        axis="time", newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none"
    )
    outs = _drive_unit(settings, msgs)
    assert [o.data.shape[0] for o in outs] == [win] * 5
    assert np.array_equal(np.concatenate([o.data for o in outs], axis=0), data[: 5 * win])
    assert np.allclose([o.axes["time"].offset for o in outs], np.arange(5) * win / fs)


def test_batcher_channel_major():
    """(ch, time) chunks batch along the target axis just the same."""
    fs, win = 1000.0, 20
    rng = np.random.default_rng(3)
    data = rng.standard_normal((4, 100))
    msgs = [
        AxisArray(
            data=data[:, i : i + 10],
            dims=["ch", "time"],
            key="cm",
            axes={"time": AxisArray.TimeAxis(fs=fs, offset=i / fs)},
        )
        for i in range(0, 100, 10)
    ]
    proc = WindowTransformer(
        axis="time", newaxis=None, window_dur=win / fs, window_shift=win / fs, zero_pad_until="none", batch_windows=True
    )
    outs = [proc(m) for m in msgs]
    emitted = [o for o in outs if o.data.shape[1]]
    assert all(o.dims == ["ch", "time"] for o in outs)
    assert np.array_equal(np.concatenate([o.data for o in emitted], axis=1), data)


def test_new_segment_forgets_samples_still_to_skip():
    """With a shift longer than the window, the samples still to skip before the next window
    belong to the old segment: the new one starts a fresh grid."""
    fs = 100.0
    first = replace(make_msg(n_time=22, fs=fs), segment=1, config_id=5)  # one window, 8 of 30 skipped
    after = replace(make_msg(n_time=60, fs=fs), segment=2, config_id=5)
    proc = WindowTransformer(window_dur=0.2, window_shift=0.3)
    proc(first)
    out = proc(after)
    ref = WindowTransformer(window_dur=0.2, window_shift=0.3)(after)
    np.testing.assert_array_equal(out.data, ref.data)
    assert out.axes["win"].offset == ref.axes["win"].offset == 0.0
