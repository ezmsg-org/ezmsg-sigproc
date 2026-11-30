import asyncio
import copy
import functools
import logging
import pickle

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray, replace
from ezmsg.util.messages.modify import ModifyAxisSettings, ModifyAxisTransformer
from frozendict import frozendict

from ezmsg.sigproc.aggregate import AggregateSettings, AggregateTransformer, AggregationFunction
from ezmsg.sigproc.binned_aggregate import (
    _MEAN_LIKE,
    BinnedAggregate,
    BinnedAggregateSettings,
    BinnedAggregateTransformer,
)
from ezmsg.sigproc.butterworthzerophase import (
    ButterworthZeroPhaseSettings,
    ButterworthZeroPhaseTransformer,
    compute_pad_length,
)
from ezmsg.sigproc.math.pow import PowSettings, PowTransformer
from ezmsg.sigproc.window import WindowSettings, WindowTransformer
from tests.helpers.empty_time import check_empty_result, check_state_not_corrupted, make_empty_msg, make_msg
from tests.helpers.util import assert_messages_equal


def _sig_msgs(sig: np.ndarray, fs: float, block_size: int) -> list[AxisArray]:
    n = sig.shape[0]
    msgs = []
    for start in range(0, n, block_size):
        chunk = sig[start : start + block_size]
        msgs.append(
            AxisArray(
                data=chunk,
                dims=["time", "ch"],
                axes=frozendict(
                    {
                        "time": AxisArray.TimeAxis(fs=fs, offset=start / fs),
                        "ch": AxisArray.CoordinateAxis(data=np.arange(sig.shape[1]).astype(str), dims=["ch"]),
                    }
                ),
                key="test_binned_aggregate",
            )
        )
    return msgs


def _ref_binned(x: np.ndarray, spb: float, op=np.mean) -> np.ndarray:
    """Ground truth: aggregate x over global bins [int((m-1)*spb), int(m*spb))."""
    n = x.shape[0]
    n_bins = int(n / spb)
    return np.stack([op(x[int((m - 1) * spb) : int(m * spb)], axis=0) for m in range(1, n_bins + 1)], axis=0)


def _run(proc: BinnedAggregateTransformer, msgs: list[AxisArray]) -> list[AxisArray]:
    out = []
    for msg in msgs:
        res = proc(msg)
        if res.data.size:
            out.append(res)
    return out


@pytest.mark.parametrize("block_size", [1, 7, 64, 100000])
@pytest.mark.parametrize("fs", [30000.0, 30012.0])
def test_matches_global_bin_reference(block_size: int, fs: float):
    """Output equals the global-bin numpy reference regardless of chunking."""
    bin_dur = 0.02
    sig = np.random.default_rng(0).standard_normal((30000, 3))
    spb = bin_dur * fs

    in_msgs = _sig_msgs(sig, fs, block_size)
    backup = [copy.deepcopy(m) for m in in_msgs]

    proc = BinnedAggregateTransformer(
        axis="time", bin_duration=bin_dur, operation=AggregationFunction.MEAN, fractional=True
    )
    out = _run(proc, in_msgs)

    assert_messages_equal(in_msgs, backup)  # input not mutated

    data = np.concatenate([m.data for m in out], axis=0)
    ref = _ref_binned(sig, spb, op=np.mean)
    assert data.shape == ref.shape
    np.testing.assert_allclose(data, ref, rtol=0, atol=1e-12)

    # Fractional grid is labelled with the nominal gain and a zero offset.
    assert out[0].axes["time"].gain == pytest.approx(bin_dur)
    assert out[0].axes["time"].offset == pytest.approx(0.0)


@pytest.mark.parametrize("fs", [30000.0, 30012.0])
def test_chunk_invariance(fs: float):
    """Single-chunk and heavily-fragmented streams give identical output."""
    sig = np.random.default_rng(1).standard_normal((50000, 2))
    proc_a = BinnedAggregateTransformer(axis="time", bin_duration=0.02, fractional=True)
    proc_b = BinnedAggregateTransformer(axis="time", bin_duration=0.02, fractional=True)

    whole = np.concatenate([m.data for m in _run(proc_a, _sig_msgs(sig, fs, 50000))], axis=0)
    # Worst-case fragmentation: one sample per message.
    fragmented = np.concatenate([m.data for m in _run(proc_b, _sig_msgs(sig, fs, 1))], axis=0)

    assert whole.shape == fragmented.shape
    np.testing.assert_array_equal(whole, fragmented)


@pytest.mark.parametrize("fs", [30000.0, 30012.0, 30030.0])
def test_integer_mode_matches_window(fs: float):
    """fractional=False reproduces the legacy Window+Aggregate(mean) grid+values.

    fs=30030 (0.02*fs = 600.6) is the case that distinguishes Window's
    int()-truncation from round(): the integer grid must truncate to match.
    """
    bin_dur = 0.02
    sig = np.random.default_rng(2).standard_normal((30000, 4))

    # Legacy SBP-style path: square -> window(bins) -> mean -> rename.
    win = [
        PowTransformer(PowSettings(exponent=2.0)),
        WindowTransformer(
            WindowSettings(axis="time", newaxis="win", window_dur=bin_dur, window_shift=bin_dur, zero_pad_until="none")
        ),
        AggregateTransformer(AggregateSettings(axis="time", operation=AggregationFunction.MEAN)),
        ModifyAxisTransformer(ModifyAxisSettings(name_map={"win": "time"})),
    ]
    msg = _sig_msgs(sig, fs, 30000)[0]
    w = msg
    for t in win:
        w = t(w)

    proc = BinnedAggregateTransformer(axis="time", bin_duration=bin_dur, fractional=False)
    b = proc(_sig_msgs(sig**2, fs, 30000)[0])

    assert b.data.shape == w.data.shape
    assert b.axes["time"].gain == pytest.approx(w.axes["time"].gain)
    np.testing.assert_allclose(b.data, w.data, rtol=0, atol=1e-12)


def test_sum_operation():
    """SUM aggregation sums each bin (basis for delegating EventRate's count)."""
    fs = 1000.0
    sig = np.ones((100, 2))
    proc = BinnedAggregateTransformer(
        axis="time", bin_duration=0.02, operation=AggregationFunction.SUM, fractional=True
    )
    out = proc(_sig_msgs(sig, fs, 100)[0])
    # spb = 20 -> 5 bins of 20 ones -> sum 20 each.
    assert out.data.shape == (5, 2)
    np.testing.assert_allclose(out.data, 20.0)


def test_empty_message_propagates():
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, fractional=True)
    result = proc(make_empty_msg())
    check_empty_result(result)
    check_state_not_corrupted(proc, make_msg())


def test_output_offset_tracks_stream_grid():
    """Each output message is labelled with the nominal start time of its first
    bin (stream_start + bins_before * bin_duration), independent of chunking.

    This is the property the module exists for: it is what lets a downstream
    Merge align this branch with the EventRate branch.
    """
    fs = 30012.0
    bin_dur = 0.02
    stream_start = 12.5  # arbitrary non-zero stream offset
    sig = np.random.default_rng(7).standard_normal((30000, 2))

    msgs = []
    for start in range(0, sig.shape[0], 777):  # uneven chunking
        chunk = sig[start : start + 777]
        msgs.append(
            AxisArray(
                data=chunk,
                dims=["time", "ch"],
                axes=frozendict(
                    {
                        "time": AxisArray.TimeAxis(fs=fs, offset=stream_start + start / fs),
                        "ch": AxisArray.CoordinateAxis(data=np.arange(2).astype(str), dims=["ch"]),
                    }
                ),
                key="offset_grid",
            )
        )

    proc = BinnedAggregateTransformer(axis="time", bin_duration=bin_dur, fractional=True)
    out = _run(proc, msgs)

    bins_before = 0
    for m in out:
        assert m.axes["time"].gain == pytest.approx(bin_dur)
        expected_offset = stream_start + bins_before * bin_dur
        assert m.axes["time"].offset == pytest.approx(expected_offset)
        bins_before += m.data.shape[0]


def test_integer_mode_subsample_clamps_with_warning(caplog):
    """fractional=False with a sub-sample bin_duration clamps to 1 sample/bin
    and warns, rather than producing zero-width bins."""
    fs = 1000.0
    sig = np.ones((50, 2))
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.0001, fractional=False)
    with caplog.at_level(logging.WARNING, logger="ezmsg"):
        out = proc(_sig_msgs(sig, fs, 50)[0])

    assert any("clamping to 1 sample" in r.message for r in caplog.records)
    # One bin per input sample; mean of a single sample is itself.
    assert out.data.shape == (50, 2)
    assert out.axes["time"].gain == pytest.approx(1.0 / fs)
    np.testing.assert_allclose(out.data, 1.0)


def test_fractional_subsample_warns(caplog):
    """fractional=True with a sub-sample bin_duration warns about empty bins."""
    fs = 1000.0
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.0001, fractional=True)
    with caplog.at_level(logging.WARNING, logger="ezmsg"):
        proc(_sig_msgs(np.ones((50, 2)), fs, 50)[0])
    assert any("shorter than one sample" in r.message for r in caplog.records)


def test_state_resets_on_fs_change():
    """A change in the input gain (fs) restarts the binning grid and discards
    any carried partial bin from the previous stream."""
    bin_dur = 0.02
    proc = BinnedAggregateTransformer(axis="time", bin_duration=bin_dur, fractional=True)

    # First stream at fs1: 30 samples (spb=600) leaves a partial bin in carry.
    proc(_sig_msgs(np.ones((30, 2)), 30000.0, 30)[0])
    assert proc._state.carry is not None  # partial bin pending

    # Second stream at a different fs forces _reset_state.
    fs2 = 30012.0
    out = proc(_sig_msgs(np.ones((30000, 2)), fs2, 30000)[0])

    assert proc._state.schedule.fs == fs2
    assert proc._state.schedule.spb == pytest.approx(bin_dur * fs2)
    # Output offset reflects the new stream start (0.0), not stale fs1 state.
    assert out.axes["time"].offset == pytest.approx(0.0)
    assert np.all(np.isfinite(out.data))


def test_unit_suppresses_empty_publishes():
    """The BinnedAggregate Unit publishes nothing when a chunk closes no bin,
    but publishes once a bin completes."""
    fs = 1000.0  # spb = 20 samples per 0.02s bin
    unit = BinnedAggregate(BinnedAggregateSettings(axis="time", bin_duration=0.02))
    unit.create_processor()

    async def drive(msg):
        return [m async for m in unit.on_signal(msg)]

    # 10 samples: no bin completes -> nothing published.
    assert asyncio.run(drive(_sig_msgs(np.ones((10, 2)), fs, 10)[0])) == []
    # 40 more samples (50 total -> 2 bins): a publish occurs.
    published = asyncio.run(drive(_sig_msgs(np.ones((40, 2)), fs, 40)[0]))
    assert len(published) == 1
    _, msg_out = published[0]
    assert msg_out.data.shape[0] > 0


# ---- multi-operation (trailing metric axis) --------------------------------

MINMAX = (AggregationFunction.MIN, AggregationFunction.MAX)


def test_tuple_operation_stacks_on_a_trailing_axis():
    fs = 1000.0
    rng = np.random.default_rng(0)
    sig = rng.standard_normal((100, 2))
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX, fractional=True)
    out = proc(_sig_msgs(sig, fs, 100)[0])

    # spb = 20 -> 5 bins, 2 channels, 2 metrics.
    assert out.dims == ["time", "ch", "metric"]
    assert out.data.shape == (5, 2, 2)
    np.testing.assert_allclose(out.data[..., 0], _ref_binned(sig, 20.0, np.min))
    np.testing.assert_allclose(out.data[..., 1], _ref_binned(sig, 20.0, np.max))


def test_metric_axis_is_labelled_from_the_enum():
    """Consumers read names, not positions -- and the names are the enum values."""
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX)
    out = proc(_sig_msgs(np.ones((100, 2)), 1000.0, 100)[0])
    metric = out.axes["metric"]
    assert list(metric.data) == ["min", "max"]
    assert metric.dims == ["metric"]


def test_newaxis_is_configurable():
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX, newaxis="bound")
    out = proc(_sig_msgs(np.ones((100, 2)), 1000.0, 100)[0])
    assert out.dims == ["time", "ch", "bound"]
    assert list(out.axes["bound"].data) == ["min", "max"]


def test_scalar_operation_shape_is_unchanged():
    """The trailing axis appears only for a tuple, so existing streams are
    untouched."""
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=AggregationFunction.MEAN)
    out = proc(_sig_msgs(np.ones((100, 2)), 1000.0, 100)[0])
    assert out.dims == ["time", "ch"]
    assert out.data.shape == (5, 2)
    assert "metric" not in out.axes


def test_single_element_tuple_still_produces_the_axis():
    """Shape follows the type of `operation`, not the count, so a caller that
    builds its tuple programmatically gets a stable shape."""
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=(AggregationFunction.MAX,))
    out = proc(_sig_msgs(np.ones((100, 2)), 1000.0, 100)[0])
    assert out.dims == ["time", "ch", "metric"]
    assert out.data.shape == (5, 2, 1)
    assert list(out.axes["metric"].data) == ["max"]


def test_multi_op_matches_running_each_op_separately():
    """The whole point of a tuple is that the bins are identical; prove they are
    by comparing against separate single-op transformers on the same chunking."""
    fs = 1000.0
    rng = np.random.default_rng(1)
    sig = rng.standard_normal((503, 3))
    msgs = _sig_msgs(sig, fs, 37)  # chunk size coprime with the bin size

    multi = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX)
    only_min = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=AggregationFunction.MIN)
    only_max = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=AggregationFunction.MAX)

    got = np.concatenate([m.data for m in _run(multi, copy.deepcopy(msgs))], axis=0)
    exp_min = np.concatenate([m.data for m in _run(only_min, copy.deepcopy(msgs))], axis=0)
    exp_max = np.concatenate([m.data for m in _run(only_max, copy.deepcopy(msgs))], axis=0)

    np.testing.assert_allclose(got[..., 0], exp_min)
    np.testing.assert_allclose(got[..., 1], exp_max)


def test_multi_op_carries_partial_bins_across_chunks():
    """A peak in a bin split across two messages must survive.

    This is the property that makes the envelope usable for spike-bearing data:
    the extremes are exact regardless of where the message boundary falls.
    """
    fs = 1000.0
    sig = np.zeros((60, 1))
    sig[25, 0] = 9.0  # bin 1 (samples 20..39), and chunk boundary is at 30
    sig[35, 0] = -4.0

    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX)
    out = np.concatenate([m.data for m in _run(proc, _sig_msgs(sig, fs, 30))], axis=0)

    assert out.shape == (3, 1, 2)
    np.testing.assert_allclose(out[1, 0, 0], -4.0)  # min of the split bin
    np.testing.assert_allclose(out[1, 0, 1], 9.0)  # max of the split bin


def test_multi_op_empty_message_keeps_the_metric_width():
    """An empty payload must still be the right shape, or it will not
    concatenate with the messages around it."""
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX)
    out = proc(_sig_msgs(np.ones((5, 2)), 1000.0, 5)[0])  # < one bin -> empty
    assert out.data.shape == (0, 2, 2)
    assert out.dims == ["time", "ch", "metric"]


def test_multi_op_axis_gain_matches_single_op():
    """The metric axis must not disturb the bin rate."""
    msgs = _sig_msgs(np.ones((100, 2)), 1000.0, 100)
    multi = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX)(copy.deepcopy(msgs[0]))
    single = BinnedAggregateTransformer(axis="time", bin_duration=0.02)(copy.deepcopy(msgs[0]))
    assert multi.axes["time"].gain == single.axes["time"].gain
    assert multi.axes["time"].offset == single.axes["time"].offset


def test_multi_op_non_time_axis():
    """Binning a non-leading axis must still append the metric axis at the end."""
    proc = BinnedAggregateTransformer(axis="ch", bin_duration=2.0, operation=MINMAX, fractional=False)
    msg = AxisArray(
        data=np.arange(40, dtype=float).reshape(4, 10),
        dims=["time", "ch"],
        axes=frozendict(
            {
                "time": AxisArray.TimeAxis(fs=10.0, offset=0.0),
                "ch": AxisArray.TimeAxis(fs=1.0, offset=0.0),
            }
        ),
        key="test_binned_aggregate_ch",
    )
    out = proc(msg)
    assert out.dims == ["time", "ch", "metric"]
    # 10 channels binned 2 at a time -> 5 bins.
    assert out.data.shape == (4, 5, 2)
    np.testing.assert_allclose(out.data[0, :, 0], [0, 2, 4, 6, 8])
    np.testing.assert_allclose(out.data[0, :, 1], [1, 3, 5, 7, 9])


def test_metric_axis_is_built_once_not_per_message():
    """It depends only on settings, so every output should carry the same
    object -- both to avoid rebuilding it per message and so a downstream
    identity check on the axis stays cheap."""
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX)
    outs = _run(proc, _sig_msgs(np.ones((200, 2)), 1000.0, 40))
    assert len(outs) > 1
    first = outs[0].axes["metric"]
    assert all(o.axes["metric"] is first for o in outs)


# ---- operations that need the axis coordinates ------------------------------
#
# These three used to be wrong here, because BinnedAggregate ran the raw numpy
# function with no x-coordinates while its sibling RangedAggregate handled them.
# Both now go through aggregate_slices.


def test_trapezoid_integrates_against_the_axis_not_sample_counts():
    """Previously returned 19.0 for this input -- an integral in samples."""
    fs = 1000.0
    proc = BinnedAggregateTransformer(
        axis="time", bin_duration=0.02, operation=AggregationFunction.TRAPEZOID, fractional=True
    )
    out = proc(_sig_msgs(np.ones((100, 2)), fs, 100)[0])

    assert out.data.shape == (5, 2)
    # 20 samples at 1 ms spacing spans 19 intervals; amplitude 1 -> 0.019 s.
    np.testing.assert_allclose(out.data, 0.019)


def test_argmax_returns_a_time_not_a_within_bin_index():
    """Previously returned 0..spb-1. The useful answer is when the peak was."""
    fs = 1000.0
    sig = np.zeros((60, 1))
    sig[5, 0] = 1.0  # bin 0
    sig[27, 0] = 1.0  # bin 1
    sig[59, 0] = 1.0  # bin 2

    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=AggregationFunction.ARGMAX)
    out = proc(_sig_msgs(sig, fs, 60)[0])

    np.testing.assert_allclose(out.data[:, 0], [0.005, 0.027, 0.059])


def test_argmax_time_is_correct_across_a_message_boundary():
    """The coordinate vector has to span the carry, which starts *before* this
    message's offset -- otherwise a peak in a split bin is reported late."""
    fs = 1000.0
    sig = np.zeros((60, 1))
    sig[32, 0] = 1.0  # bin 1 (samples 20..39), split by the 30-sample chunking

    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=AggregationFunction.ARGMAX)
    out = np.concatenate([m.data for m in _run(proc, _sig_msgs(sig, fs, 30))], axis=0)

    np.testing.assert_allclose(out[1, 0], 0.032)


def test_argmin_matches_ranged_aggregate_semantics():
    """The two aggregators should answer the same question the same way."""
    from ezmsg.sigproc.aggregate import RangedAggregateSettings, RangedAggregateTransformer

    fs = 1000.0
    rng = np.random.default_rng(3)
    sig = rng.standard_normal((40, 1))
    msg = _sig_msgs(sig, fs, 40)[0]

    binned = BinnedAggregateTransformer(
        axis="time", bin_duration=0.02, operation=AggregationFunction.ARGMIN, fractional=False
    )(copy.deepcopy(msg))
    # Same two groups, expressed as coordinate bands: [0, 0.019] and [0.02, 0.039].
    # RangedAggregate refuses the stream dim, so give it the same samples on a fixed "x" axis,
    # unitless so it is not guessed as the stream dim the way a seconds axis would be.
    x_axis = AxisArray.LinearAxis(gain=msg.axes["time"].gain, offset=msg.axes["time"].offset)
    fixed = AxisArray(msg.data, dims=["x", "ch"], axes={"x": x_axis}, key=msg.key)
    ranged = RangedAggregateTransformer(
        RangedAggregateSettings(
            axis="x",
            bands=[(0.0, 0.0195), (0.02, 0.0395)],
            operation=AggregationFunction.ARGMIN,
        )
    )(fixed)

    np.testing.assert_allclose(binned.data, ranged.data)


def test_tuple_may_mix_value_and_coordinate_operations():
    fs = 1000.0
    sig = np.zeros((40, 1))
    sig[7, 0] = 3.0
    sig[25, 0] = 5.0

    proc = BinnedAggregateTransformer(
        axis="time", bin_duration=0.02, operation=(AggregationFunction.MAX, AggregationFunction.ARGMAX)
    )
    out = proc(_sig_msgs(sig, fs, 40)[0])

    assert list(out.axes["metric"].data) == ["max", "argmax"]
    np.testing.assert_allclose(out.data[:, 0, 0], [3.0, 5.0])  # peak values
    np.testing.assert_allclose(out.data[:, 0, 1], [0.007, 0.025])  # peak times


# ---- passthrough -----------------------------------------------------------


def replace_settings(settings, **kw):
    """Mimic a runtime settings push."""
    import dataclasses

    return dataclasses.replace(settings, **kw)


def test_passthrough_forwards_untouched():
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX, passthrough=True)
    msg = _sig_msgs(np.arange(100, dtype=float).reshape(50, 2), 1000.0, 50)[0]
    out = proc(msg)
    assert out is msg


def test_passthrough_keeps_the_bin_rate_for_when_it_is_switched_back():
    """A sentinel bin_duration would have destroyed the rate; a separate flag
    means a caller toggling at runtime need not remember and restore it."""
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX, passthrough=True)
    assert proc.settings.bin_duration == pytest.approx(0.02)


def test_passthrough_skips_the_state_entirely():
    """The short-circuit happens before hashing, so a message that arrives in
    passthrough neither builds a schedule nor grows the carry."""
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX, passthrough=True)
    for msg in _sig_msgs(np.zeros((100, 2)), 1000.0, 25):
        assert proc(msg) is msg
    assert proc._state.schedule is None
    assert proc._state.carry is None


def test_toggling_off_does_not_splice_stale_samples_into_the_first_bin():
    """The carry holds an open partial bin. If it survived a passthrough gap,
    the first bin after would mix samples from either side of it."""
    fs = 1000.0
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=AggregationFunction.MAX)

    # 25 samples: bin 0 closes, 5 are carried.
    proc(_sig_msgs(np.full((25, 1), 99.0), fs, 25)[0])
    assert proc._state.carry.shape[0] == 5

    # Pass through a stretch, then resume. The 99s must not reappear.
    proc.settings = replace_settings(proc.settings, passthrough=True)
    proc(_sig_msgs(np.zeros((25, 1)), fs, 25)[0])
    # The stale carry is still in the state, but a reset is queued so it can
    # never reach the next bin.
    assert proc._hash == -1
    proc.settings = replace_settings(proc.settings, passthrough=False)
    out = proc(_sig_msgs(np.zeros((40, 1)), fs, 40)[0])

    assert out.data.max() == pytest.approx(0.0)
    assert out.data.shape[0] == 2  # a fresh grid: 40 samples = exactly 2 bins


def test_toggling_off_via_update_settings_also_resets():
    """`passthrough` is in NONRESET_SETTINGS_FIELDS, so update_settings queues
    no reset of its own -- the short-circuit in __call__ has to be what does."""
    fs = 1000.0
    settings = BinnedAggregateSettings(axis="time", bin_duration=0.02, operation=AggregationFunction.MAX)
    proc = BinnedAggregateTransformer(settings=settings)

    proc(_sig_msgs(np.full((25, 1), 99.0), fs, 25)[0])

    proc.update_settings(replace_settings(settings, passthrough=True))
    proc(_sig_msgs(np.zeros((25, 1)), fs, 25)[0])
    proc.update_settings(settings)
    out = proc(_sig_msgs(np.zeros((40, 1)), fs, 40)[0])

    assert out.data.max() == pytest.approx(0.0)


def test_toggling_restores_the_metric_axis():
    """A tuple operation adds a trailing axis; the gap must not leave it behind."""
    fs = 1000.0
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=MINMAX)

    out = proc(_sig_msgs(np.zeros((40, 2)), fs, 40)[0])
    assert out.data.shape == (2, 2, 2)
    assert list(out.axes["metric"].data) == ["min", "max"]

    proc.settings = replace_settings(proc.settings, passthrough=True)
    msg = _sig_msgs(np.zeros((40, 2)), fs, 40)[0]
    assert proc(msg) is msg
    assert "metric" not in msg.axes

    proc.settings = replace_settings(proc.settings, passthrough=False)
    out = proc(_sig_msgs(np.zeros((40, 2)), fs, 40)[0])
    assert out.data.shape == (2, 2, 2)
    assert list(out.axes["metric"].data) == ["min", "max"]


# ---- flush (the open partial bin) -------------------------------------------


def test_every_operation_is_classified_for_flush():
    """A new AggregationFunction must say whether a short final bin is comparable."""
    assert set(_MEAN_LIKE) == set(AggregationFunction)


@pytest.mark.parametrize("block_size", [7, 1000])
@pytest.mark.parametrize("fs", [1000.0, 30012.0])
def test_flush_emits_the_mean_of_the_leftover_samples(block_size: int, fs: float):
    """The partial bin is the mean of the samples after the last full bin, and it
    sits on the grid right after the bins already emitted."""
    bin_dur = 0.02
    spb = bin_dur * fs  # fractional at 30012 Hz
    n = int(5.5 * spb)
    sig = np.random.default_rng(3).standard_normal((n, 2))
    proc = BinnedAggregateTransformer(axis="time", bin_duration=bin_dur)
    out = _run(proc, _sig_msgs(sig, fs, block_size))
    tail = proc.flush()

    assert tail.data.shape == (1, 2)
    np.testing.assert_allclose(tail.data[0], sig[int(5 * spb) :].mean(axis=0))
    bins_before = 0
    for m in out + [tail]:
        assert m.axes["time"].offset == pytest.approx(bins_before * bin_dur)
        assert m.axes["time"].gain == pytest.approx(bin_dur)
        bins_before += m.data.shape[0]
    assert bins_before == 6


def test_flush_tuple_of_mean_like_operations_emits():
    fs = 1000.0
    ops = (AggregationFunction.MIN, AggregationFunction.MAX, AggregationFunction.ARGMAX)
    sig = np.random.default_rng(4).standard_normal((50, 2))
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=ops)
    proc(_sig_msgs(sig, fs, 50)[0])
    tail = proc.flush()

    left = sig[40:]
    assert tail.data.shape == (1, 2, 3)
    np.testing.assert_allclose(tail.data[0, :, 0], left.min(axis=0))
    np.testing.assert_allclose(tail.data[0, :, 1], left.max(axis=0))
    np.testing.assert_allclose(tail.data[0, :, 2], (40 + left.argmax(axis=0)) / fs)
    assert list(tail.axes["metric"].data) == ["min", "max", "argmax"]


@pytest.mark.parametrize(
    "operation",
    [AggregationFunction.SUM, (AggregationFunction.MEAN, AggregationFunction.SUM)],
    ids=["sum", "tuple_with_sum"],
)
def test_flush_emits_no_partial_bin_for_a_count_scaling_operation(operation):
    """A short sum is not comparable with full ones. The open bin is kept, so a
    stream that continues after all completes it exactly as without the flush."""
    fs = 1000.0
    msgs = _sig_msgs(np.random.default_rng(5).standard_normal((100, 2)), fs, 50)
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=operation)
    ref = BinnedAggregateTransformer(axis="time", bin_duration=0.02, operation=operation)
    proc(msgs[0])
    ref(msgs[0])

    assert proc.flush() is None
    np.testing.assert_array_equal(proc(msgs[1]).data, ref(msgs[1]).data)


def test_flush_without_an_open_bin_returns_none():
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02)
    assert proc.flush() is None  # never called
    proc(_sig_msgs(np.ones((40, 2)), 1000.0, 40)[0])  # exactly 2 bins, nothing carried
    assert proc.flush() is None


def test_second_flush_returns_none():
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02)
    proc(_sig_msgs(np.ones((50, 2)), 1000.0, 50)[0])
    assert proc.flush() is not None
    assert proc.flush() is None


def test_flush_with_a_final_chunk_returns_its_bins_then_the_partial_one():
    fs = 1000.0
    msgs = _sig_msgs(np.random.default_rng(6).standard_normal((110, 2)), fs, 55)
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02)
    ref = BinnedAggregateTransformer(axis="time", bin_duration=0.02)
    proc(msgs[0])
    ref(msgs[0])

    out = proc.flush(msgs[1])
    bins, tail = ref(msgs[1]), ref.flush()
    assert out.data.shape == (bins.data.shape[0] + 1, 2)
    np.testing.assert_allclose(out.data, np.concatenate([bins.data, tail.data]))
    assert out.axes["time"].offset == pytest.approx(bins.axes["time"].offset)


def test_flush_in_passthrough_forwards_the_message():
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02, passthrough=True)
    msg = _sig_msgs(np.ones((50, 2)), 1000.0, 50)[0]
    assert proc.flush(msg) is msg
    assert proc.flush() is None


def test_flushed_bin_carries_the_old_segment_and_config():
    fs = 1000.0
    msg = replace(_sig_msgs(np.ones((50, 2)), fs, 50)[0], segment=3, config_id=1234)
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02)
    out = proc(msg)
    tail = proc.flush()
    # Binned output has its own config_id, derived from the input's; the tail shares it.
    assert out.config_id not in (0, 1234)
    assert (tail.segment, tail.config_id, tail.key) == (3, out.config_id, msg.key)


def test_unit_publishes_the_partial_bin_before_the_new_segment():
    fs = 1000.0
    unit = BinnedAggregate(BinnedAggregateSettings(axis="time", bin_duration=0.02))
    unit.create_processor()

    async def drive(msg):
        return [m async for m in unit.on_signal(msg)]

    asyncio.run(drive(_sig_msgs(np.full((50, 1), 2.0), fs, 50)[0]))
    published = asyncio.run(drive(replace(_sig_msgs(np.zeros((40, 1)), fs, 40)[0], segment=1)))
    tail, first = (m for _, m in published)
    assert (tail.segment, tail.data.shape, tail.axes["time"].offset) == (0, (1, 1), pytest.approx(0.04))
    assert tail.data[0, 0] == pytest.approx(2.0)
    assert first.segment == 1 and first.data.max() == pytest.approx(0.0)


def test_same_segment_after_a_flush_starts_a_fresh_grid():
    """The emitted samples are not counted again: the next message opens a new grid
    at its own offset, as after a gap."""
    fs = 1000.0
    msgs = _sig_msgs(np.concatenate([np.full((50, 1), 9.0), np.zeros((40, 1))]), fs, 50)
    proc = BinnedAggregateTransformer(axis="time", bin_duration=0.02)
    proc(msgs[0])
    proc.flush()
    out = proc(msgs[1])  # 40 samples starting at 0.05 s
    assert out.data.shape[0] == 2
    assert out.data.max() == pytest.approx(0.0)
    assert out.axes["time"].offset == pytest.approx(0.05)


def test_unit_end_of_stream_marker_flushes_nothing_more():
    """A source ends segment A with an empty message in B (`end_of_stream`); data then resumes in C.

    The flush before C has nothing to release: the empty message must not open a bin of its own,
    which would be published as a NaN (a mean over no samples).
    """
    from ezmsg.baseproc import end_of_stream

    fs = 1000.0
    unit = BinnedAggregate(BinnedAggregateSettings(bin_duration=0.02))
    unit.create_processor()

    async def drive(msg):
        return [m for _, m in [o async for o in unit.on_signal(msg)]]

    a = replace(_sig_msgs(np.full((50, 1), 2.0), fs, 50)[0], segment=1)
    marker = replace(end_of_stream(a), segment=2)
    c = _sig_msgs(np.zeros((40, 1)), fs, 40)[0]
    c = replace(c, segment=3, axes={**c.axes, "time": replace(c.axes["time"], offset=10.0)})

    (full,) = asyncio.run(drive(a))
    tail, at_marker = asyncio.run(drive(marker))
    published = asyncio.run(drive(c))

    assert full.data.shape == (2, 1) and full.segment == 1
    assert (tail.segment, tail.data.shape, tail.axes["time"].offset) == (1, (1, 1), pytest.approx(0.04))
    assert at_marker.segment == 2 and at_marker.data.shape[0] == 0
    (first,) = published  # nothing flushed for the marker's segment
    assert (first.segment, first.data.shape, first.axes["time"].offset) == (3, (2, 1), pytest.approx(10.0))
    np.testing.assert_array_equal(first.data, 0.0)
    assert unit.processor.flush() is None


def _shifted_pad(settings: ButterworthZeroPhaseSettings, fs: float) -> float:
    return -compute_pad_length(settings, fs) / fs


@pytest.mark.parametrize("fractional", [True, False])
@pytest.mark.parametrize("fs", [30000.0, 31250.0])
def test_phase_shifts_the_grid(fs: float, fractional: bool):
    """Bins fall on stream_start + phase + k * bin_duration; the first is short; chunking does not matter."""
    bin_dur, shift = 0.01, 36
    sig = np.random.default_rng(3).standard_normal((20000, 2))
    spb = bin_dur * fs if fractional else float(int(bin_dur * fs))
    ends = [int(m * spb) - shift for m in range(1, int((sig.shape[0] + shift) / spb) + 1)]
    ref = np.stack([sig[s:e].mean(axis=0) for s, e in zip([0] + ends[:-1], ends)])

    for block_size in (1, 300, 20000):
        proc = BinnedAggregateTransformer(bin_duration=bin_dur, fractional=fractional, phase=-shift / fs)
        out = _run(proc, _sig_msgs(sig, fs, block_size))
        np.testing.assert_allclose(np.concatenate([m.data for m in out]), ref, rtol=0, atol=1e-12)
        # The short first bin is labelled with its nominal grid start, before the stream begins.
        assert out[0].axes["time"].offset == pytest.approx(-shift / fs)


@pytest.mark.parametrize("fs", [30000.0, 31250.0])
def test_callable_phase_aligns_bins_with_zero_phase_output(fs: float):
    """With phase = -pad_length / fs, each zero-phase output message after the first closes exactly one bin."""
    bp = ButterworthZeroPhaseSettings(order=4, cuton=250.0, cutoff=5000.0, coef_type="sos")
    seen: list[float] = []

    def phase(rate: float) -> float:
        seen.append(rate)
        return _shifted_pad(bp, rate)

    bin_dur = 0.01
    step = int(bin_dur * fs)
    sig = np.random.default_rng(4).standard_normal((step * 30, 2))
    filt = ButterworthZeroPhaseTransformer(bp)
    proc = BinnedAggregateTransformer(bin_duration=bin_dur, fractional=False, phase=phase)
    for i, msg in enumerate(_sig_msgs(sig, fs, step)):
        y = filt(msg)
        out = proc(y)
        if i == 0:
            continue
        # The message's samples are exactly one bin: it closes that bin and leaves nothing open.
        assert out.data.shape[0] == 1
        assert out.axes["time"].offset == pytest.approx(y.axes["time"].offset)
        assert proc.state.schedule.carry_count == 0
    assert seen == [fs]
    # The settings stay picklable when the callable is a partial of a module-level function.
    pickle.loads(pickle.dumps(BinnedAggregateSettings(phase=functools.partial(_shifted_pad, bp))))
