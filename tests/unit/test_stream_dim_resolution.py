"""The axis a processor operates on, when the settings do not name one.

Every stage used to guess positionally -- ``dims[0]`` for "the streaming axis",
``dims[-1]`` for "the channel axis". Both are positions rather than meanings,
and ``AxisArray.stream_dim`` is the producer's declaration of which dimension
messages actually accumulate along. The resolution rules themselves are tested
in ezmsg-baseproc (``tests/test_streamdim.py``); these tests check that the
stages that carry state between messages really follow them.

The fixtures are deliberately transposed or windowed, because that is the only
place the old guess and the new rule disagree.
"""

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray, CoordinateAxis

FS = 100.0


def _ch_axis(n):
    return CoordinateAxis(data=np.array([f"ch{i}" for i in range(n)]), dims=["ch"])


def transposed(n_ch=3, n_time=8, stream_dim="time"):
    """``(ch, time)``: the first dim is static, the accumulating one is second."""
    kwargs = {"stream_dim": stream_dim} if stream_dim else {}
    return AxisArray(
        np.arange(n_ch * n_time, dtype=float).reshape(n_ch, n_time),
        dims=["ch", "time"],
        axes={"ch": _ch_axis(n_ch), "time": AxisArray.TimeAxis(fs=FS)},
        key="dev",
        **kwargs,
    )


def windowed(n_win=4, n_time=8, n_ch=3, stream_dim="win"):
    """``(win, time, ch)``: ``win`` accumulates, ``time`` is within-window."""
    kwargs = {"stream_dim": stream_dim} if stream_dim else {}
    return AxisArray(
        np.zeros((n_win, n_time, n_ch), dtype=float),
        dims=["win", "time", "ch"],
        axes={
            "win": AxisArray.TimeAxis(fs=FS / n_time),
            "time": AxisArray.TimeAxis(fs=FS),
            "ch": _ch_axis(n_ch),
        },
        key="dev",
        **kwargs,
    )


def raw(n_time=8, n_ch=3, stream_dim="time"):
    kwargs = {"stream_dim": stream_dim} if stream_dim else {}
    return AxisArray(
        np.zeros((n_time, n_ch), dtype=float),
        dims=["time", "ch"],
        axes={"time": AxisArray.TimeAxis(fs=FS), "ch": _ch_axis(n_ch)},
        key="dev",
        **kwargs,
    )


class TestStagesFollowTheDeclaration:
    """The point of the exercise: state carried between messages must be carried
    along the dimension that actually grows."""

    def test_window_buffers_along_the_declared_dim(self):
        from ezmsg.sigproc.window import WindowSettings, WindowTransformer

        proc = WindowTransformer(WindowSettings(window_dur=0.04, window_shift=0.02))
        out = proc(transposed(n_ch=3, n_time=8))
        # 8 samples of a 4-sample window shifting by 2 -> windows along `win`,
        # each holding 4 time samples and all 3 channels.
        assert "win" in out.dims
        assert out.data.shape[out.get_axis_idx("time")] == 4
        assert out.data.shape[out.get_axis_idx("ch")] == 3

    def test_scaler_accumulates_along_the_declared_dim(self):
        from ezmsg.sigproc.scaler import (
            AdaptiveStandardScalerSettings,
            AdaptiveStandardScalerTransformer,
        )

        proc = AdaptiveStandardScalerTransformer(AdaptiveStandardScalerSettings(time_constant=1.0))
        out = proc(transposed(n_ch=3, n_time=8))
        assert out.data.shape == (3, 8)
        assert out.dims == ["ch", "time"]

    def test_scaler_looks_up_the_axis_index_rather_than_assuming_zero(self):
        """The old code hardcoded ``axis_idx = 0`` whenever ``axis`` was unset,
        which silently transposed the data on a ``(ch, time)`` stream."""
        from ezmsg.sigproc.scaler import (
            RiverAdaptiveStandardScalerSettings,
            RiverAdaptiveStandardScalerTransformer,
        )

        pytest.importorskip("river")
        proc = RiverAdaptiveStandardScalerTransformer(RiverAdaptiveStandardScalerSettings(time_constant=1.0))
        proc(transposed(n_ch=3, n_time=8))
        assert proc.state.axis == "time"
        assert proc.state.axis_idx == 1

    def test_filter_carries_zi_along_the_declared_dim(self):
        from ezmsg.sigproc.butterworthfilter import (
            ButterworthFilterSettings,
            ButterworthFilterTransformer,
        )

        proc = ButterworthFilterTransformer(ButterworthFilterSettings(order=2, cuton=None, cutoff=20.0, coef_type="ba"))
        first = proc(transposed(n_ch=3, n_time=8))
        second = proc(transposed(n_ch=3, n_time=8))
        assert first.data.shape == second.data.shape == (3, 8)
        # zi is per-channel, so it has one entry per channel and the two chunks
        # differ: continuity was carried across the message boundary.
        assert not np.allclose(first.data, second.data)

    def test_diff_carries_the_previous_sample_along_the_declared_dim(self):
        from ezmsg.sigproc.diff import DiffSettings, DiffTransformer

        proc = DiffTransformer(DiffSettings())
        out = proc(transposed(n_ch=3, n_time=8))
        assert out.data.shape == (3, 8), "diff prepends the carried sample, preserving length"
        # Row-major arange over (3, 8): consecutive samples along `time` differ
        # by 1, so every within-row difference is 1.
        assert np.allclose(out.data[:, 1:], 1.0)


class TestSpectrumPicksTheTransformAxis:
    def test_windowed_input_transforms_time_not_win(self):
        """Previously ``dims[0]`` picked ``win`` here, FFT-ing across windows."""
        from ezmsg.sigproc.spectrum import SpectrumSettings, SpectrumTransformer

        out = SpectrumTransformer(SpectrumSettings())(windowed(n_win=4, n_time=8, n_ch=3))
        assert "freq" in out.dims
        assert out.dims.index("freq") == 1, "the freq axis replaces `time`, not `win`"
        assert out.data.shape[0] == 4, "the win dimension survives"

    def test_undeclared_windowed_input_transforms_time_not_win(self):
        """ezmsg-baseproc#24: with no ``stream_dim``, the outer seconds axis ``win`` is the guess."""
        from ezmsg.sigproc.spectrum import SpectrumSettings, SpectrumTransformer

        out = SpectrumTransformer(SpectrumSettings())(windowed(n_win=4, n_time=8, n_ch=3, stream_dim=None))
        assert out.dims == ["win", "freq", "ch"]
        assert out.data.shape[0] == 4

    def test_windowed_output_keeps_accumulating_along_win(self):
        from ezmsg.sigproc.spectrum import SpectrumSettings, SpectrumTransformer

        out = SpectrumTransformer(SpectrumSettings())(windowed())
        assert out.stream_dim == "win"

    def test_raw_input_still_transforms_time(self):
        from ezmsg.sigproc.spectrum import SpectrumSettings, SpectrumTransformer

        out = SpectrumTransformer(SpectrumSettings())(raw(n_time=16, n_ch=3))
        assert "freq" in out.dims
        assert "time" not in out.dims
        assert out.stream_dim is None, "the transformed axis is consumed"


class TestFeatureStagesSkipTheStreamDim:
    def test_slicer_defaults_to_channels_on_a_transposed_stream(self):
        from ezmsg.sigproc.slicer import SlicerSettings, SlicerTransformer

        out = SlicerTransformer(SlicerSettings(selection="0:2"))(transposed(n_ch=3, n_time=8))
        assert out.data.shape == (2, 8), "channels sliced, samples untouched"

    def test_affine_transform_defaults_to_channels_on_a_transposed_stream(self):
        from ezmsg.sigproc.affinetransform import (
            AffineTransformSettings,
            AffineTransformTransformer,
        )

        weights = np.eye(3) * 2.0
        out = AffineTransformTransformer(AffineTransformSettings(weights=weights))(transposed(n_ch=3, n_time=8))
        assert out.data.shape == (3, 8)
        assert np.allclose(out.data, transposed(n_ch=3, n_time=8).data * 2.0)
