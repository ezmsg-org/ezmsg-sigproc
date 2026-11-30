"""Unit tests for ezmsg.sigproc.align module."""

import numpy as np
from ezmsg.util.messages.axisarray import AxisArray, CoordinateAxis
from ezmsg.util.messages.util import replace
from frozendict import frozendict

from ezmsg.sigproc.align import AlignAlongAxisProcessor, AlignAlongAxisSettings


def _make_msg(
    data: np.ndarray,
    fs: float = 100.0,
    offset: float = 0.0,
    ch_labels: list[str] | None = None,
    key: str = "",
) -> AxisArray:
    """Helper to build a (time, ch) AxisArray."""
    n_ch = data.shape[1] if data.ndim > 1 else 1
    if data.ndim == 1:
        data = data[:, None]
    if ch_labels is None:
        ch_labels = [f"Ch{i}" for i in range(n_ch)]
    ch_axis = CoordinateAxis(data=np.array(ch_labels), dims=["ch"], unit="label")
    time_axis = AxisArray.TimeAxis(fs=fs, offset=offset)
    return AxisArray(
        data,
        dims=["time", "ch"],
        axes=frozendict({"time": time_axis, "ch": ch_axis}),
        key=key,
    )


class TestAlignedPairs:
    """Both streams perfectly aligned — verify paired output."""

    def test_basic(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        fs = 100.0
        n = 10

        data_a = np.arange(n * 2, dtype=float).reshape(n, 2)
        data_b = np.arange(n * 3, dtype=float).reshape(n, 3) + 100

        msg_a = _make_msg(data_a, fs=fs, offset=0.0, ch_labels=["A0", "A1"])
        msg_b = _make_msg(data_b, fs=fs, offset=0.0, ch_labels=["B0", "B1", "B2"])

        pair_from_a = proc(msg_a)
        assert pair_from_a is None  # Only one side present.

        pair = proc.push_b(msg_b)
        assert pair is not None
        aa_a, aa_b = pair
        assert aa_a.data.shape == (n, 2)
        assert aa_b.data.shape == (n, 3)
        np.testing.assert_array_equal(aa_a.data, data_a)
        np.testing.assert_array_equal(aa_b.data, data_b)

    def test_multiple_chunks(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        fs = 100.0
        chunk = 5

        for i in range(4):
            offset = i * chunk / fs
            data_a = np.ones((chunk, 2)) * i
            data_b = np.ones((chunk, 3)) * (i + 10)
            msg_a = _make_msg(data_a, fs=fs, offset=offset, ch_labels=["A0", "A1"])
            msg_b = _make_msg(data_b, fs=fs, offset=offset, ch_labels=["B0", "B1", "B2"])
            proc(msg_a)
            pair = proc.push_b(msg_b)
            assert pair is not None
            assert pair[0].data.shape == (chunk, 2)
            assert pair[1].data.shape == (chunk, 3)


class TestStaggeredArrival:
    def test_a_arrives_first(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        fs = 100.0
        chunk = 10

        for i in range(3):
            offset = i * chunk / fs
            msg_a = _make_msg(np.ones((chunk, 2)) * i, fs=fs, offset=offset)
            assert proc(msg_a) is None

        b_offset = 1 * chunk / fs
        msg_b = _make_msg(np.ones((chunk, 3)) * 99, fs=fs, offset=b_offset)
        pair = proc.push_b(msg_b)
        assert pair is not None
        aa_a, aa_b = pair
        assert aa_a.data.shape[0] == chunk
        assert aa_b.data.shape[0] == chunk
        np.testing.assert_allclose(aa_a.data, 1.0)
        np.testing.assert_allclose(aa_b.data, 99.0)

    def test_b_arrives_first(self):
        # B commonly arrives before the first A (e.g. the offline feature merge
        # pushes sbp before rate). The first A message triggers the base class's
        # _reset_state; it must NOT discard the B data push_b already buffered,
        # otherwise the streams desync.
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        fs = 100.0
        chunk = 10

        msg_b = _make_msg(np.ones((chunk, 3)) * 99, fs=fs, offset=0.0)
        assert proc.push_b(msg_b) is None  # A not present yet; B buffered.

        msg_a = _make_msg(np.ones((chunk, 2)) * 1, fs=fs, offset=0.0)
        pair = proc(msg_a)  # First A: init reset must preserve buffered B.
        assert pair is not None
        aa_a, aa_b = pair
        assert aa_a.data.shape == (chunk, 2)
        assert aa_b.data.shape == (chunk, 3)
        np.testing.assert_allclose(aa_a.data, 1.0)
        np.testing.assert_allclose(aa_b.data, 99.0)


class TestSettingsUpdate:
    """update_settings() requests a reset via _hash == -1, the same sentinel
    the first-message init path keys on. A requested reset must still rebuild
    the buffers with the new settings rather than take the init shortcut."""

    def test_update_settings_rebuilds_buffers(self):
        settings = AlignAlongAxisSettings(axis="time", buffer_dur=10.0)
        proc = AlignAlongAxisProcessor(settings)
        fs = 100.0
        chunk = 10

        # Establish a running, aligned stream.
        proc(_make_msg(np.ones((chunk, 2)), fs=fs, offset=0.0))
        proc.push_b(_make_msg(np.ones((chunk, 3)), fs=fs, offset=0.0))
        assert proc.state.buf_a.duration == 10.0

        # Change a reset-relevant setting mid-stream. This invalidates _hash to
        # -1 via _request_reset().
        proc.update_settings(AlignAlongAxisSettings(axis="time", buffer_dur=30.0))
        assert proc._hash == -1

        old_buf_a = proc.state.buf_a
        proc(_make_msg(np.ones((chunk, 2)) * 5, fs=fs, offset=chunk / fs))
        # The requested reset must have rebuilt the buffers with the new duration,
        # not preserved the old ones as the first-init path would.
        assert proc.state.buf_a is not old_buf_a
        assert proc.state.buf_a.duration == 30.0


class TestFloatingPointOffset:
    def test_tiny_epsilon(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        fs = 1000.0
        n = 20
        offset = 1.0
        eps = 1e-14

        msg_a = _make_msg(np.ones((n, 2)), fs=fs, offset=offset)
        msg_b = _make_msg(np.ones((n, 2)) * 2, fs=fs, offset=offset + eps)
        proc(msg_a)
        pair = proc.push_b(msg_b)
        assert pair is not None
        assert pair[0].data.shape == (n, 2)


class TestGainMismatch:
    def test_b_different_gain_resets(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        n = 10

        msg_a = _make_msg(np.ones((n, 2)), fs=100.0)
        msg_b_bad = _make_msg(np.ones((n, 3)), fs=200.0)
        proc(msg_a)
        assert proc.push_b(msg_b_bad) is None

        msg_a2 = _make_msg(np.ones((n, 2)) * 2, fs=200.0, offset=0.0)
        pair = proc(msg_a2)
        assert pair is not None
        assert pair[0].data.shape == (n, 2)
        assert pair[1].data.shape == (n, 3)

    def test_a_gain_change(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        n = 5

        msg_a1 = _make_msg(np.ones((n, 2)), fs=100.0)
        msg_b1 = _make_msg(np.ones((n, 3)), fs=100.0)
        proc(msg_a1)
        assert proc.push_b(msg_b1) is not None

        # A switches to 200 Hz — triggers reset.
        msg_a2 = _make_msg(np.ones((n, 2)) * 2, fs=200.0, offset=0.5)
        assert proc(msg_a2) is None

        msg_b2 = _make_msg(np.ones((n, 3)) * 3, fs=200.0, offset=0.5)
        pair = proc.push_b(msg_b2)
        assert pair is not None

    def test_b_gain_change(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        n = 5

        msg_a1 = _make_msg(np.ones((n, 2)), fs=100.0)
        msg_b1 = _make_msg(np.ones((n, 3)), fs=100.0)
        proc(msg_a1)
        assert proc.push_b(msg_b1) is not None

        msg_b2 = _make_msg(np.ones((n, 3)) * 2, fs=200.0, offset=0.5)
        assert proc.push_b(msg_b2) is None

        msg_a2 = _make_msg(np.ones((n, 2)) * 3, fs=200.0, offset=0.5)
        pair = proc(msg_a2)
        assert pair is not None


class TestShapeChange:
    def test_a_shape_change_resets_a(self):
        settings = AlignAlongAxisSettings(axis="time")
        proc = AlignAlongAxisProcessor(settings)
        fs = 100.0
        n = 5

        msg_a1 = _make_msg(np.ones((n, 2)), fs=fs, offset=0.0)
        msg_b1 = _make_msg(np.ones((n, 3)), fs=fs, offset=0.0)
        proc(msg_a1)
        pair = proc.push_b(msg_b1)
        assert pair is not None

        # Push B at next offset.
        offset_1 = n / fs
        msg_b2 = _make_msg(np.ones((n, 3)) * 2, fs=fs, offset=offset_1)
        assert proc.push_b(msg_b2) is None

        # A changes to 4 channels at same offset — shape change, re-alignment.
        msg_a2 = _make_msg(np.ones((n, 4)) * 3, fs=fs, offset=offset_1, ch_labels=["A0", "A1", "A2", "A3"])
        pair = proc(msg_a2)
        assert pair is not None
        assert pair[0].data.shape == (n, 4)
        assert pair[1].data.shape == (n, 3)


class TestConfigId:
    def test_each_output_keeps_its_own_inputs_config_id(self):
        proc = AlignAlongAxisProcessor(AlignAlongAxisSettings(axis="time"))
        n, fs = 5, 100.0

        def step(i, id_a, id_b):
            a = replace(_make_msg(np.ones((n, 2)), fs=fs, offset=i * n / fs), config_id=id_a)
            b = replace(_make_msg(np.ones((n, 3)), fs=fs, offset=i * n / fs), config_id=id_b)
            proc(a)
            pair = proc.push_b(b)
            return pair[0].config_id, pair[1].config_id

        # A's id changes at the same shape (e.g. a relabel): A's buffer restarts and carries the new id.
        assert [step(i, *ids) for i, ids in enumerate([(1, 2), (1, 2), (5, 2), (5, 7), (0, 0)])] == [
            (1, 2),
            (1, 2),
            (5, 2),
            (5, 7),
            (0, 0),
        ]


def test_aligned_output_survives_later_writes():
    """Aligned output is a copy, not a view into the ring buffer that later writes overwrite."""
    x = np.arange(2000.0)[:, None]

    def chunk(i):
        return AxisArray(
            x[i : i + 30], dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=100.0, offset=i / 100)}
        )

    proc = AlignAlongAxisProcessor(AlignAlongAxisSettings(buffer_dur=1.0))
    proc(chunk(0))
    out_a, out_b = proc.push_b(chunk(0))
    expected = out_a.data.copy()
    for i in range(30, 2000, 30):
        proc(chunk(i))
        proc.push_b(chunk(i))
    np.testing.assert_array_equal(out_a.data, expected)
    np.testing.assert_array_equal(out_b.data, expected)
