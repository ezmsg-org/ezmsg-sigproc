"""Unit tests for ezmsg.sigproc.concat module."""

import numpy as np
import pytest
from ezmsg.baseproc import end_of_stream
from ezmsg.util.messages.axisarray import AxisArray, CoordinateAxis
from ezmsg.util.messages.util import replace
from frozendict import frozendict

from ezmsg.sigproc.concat import (
    _MISSING,
    ConcatProcessor,
    ConcatSettings,
    _build_merged_coordinate_axis,
    _classify_attrs,
    _validate_shared_axes,
)
from tests.helpers.util import requires_mlx


def _make_msg(
    data: np.ndarray,
    fs: float = 100.0,
    offset: float = 0.0,
    ch_labels: list[str] | None = None,
    ch_axis: CoordinateAxis | None = None,
    key: str = "",
) -> AxisArray:
    """Helper to build a (time, ch) AxisArray."""
    n_ch = data.shape[1] if data.ndim > 1 else 1
    if data.ndim == 1:
        data = data[:, None]
    if ch_axis is None:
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


# ---------------------------------------------------------------------------
# Shared helper tests
# ---------------------------------------------------------------------------


class TestBuildMergedCoordinateAxis:
    def test_simple_labels_relabel(self):
        ax_a = CoordinateAxis(data=np.array(["X", "Y"]), dims=["ch"])
        ax_b = CoordinateAxis(data=np.array(["X", "Y", "Z"]), dims=["ch"])
        merged = _build_merged_coordinate_axis(ax_a, ax_b, relabel=True, label_a="_a", label_b="_b")
        assert list(merged.data) == ["X_a", "Y_a", "X_b", "Y_b", "Z_b"]

    def test_simple_labels_no_relabel(self):
        ax_a = CoordinateAxis(data=np.array(["A0", "A1"]), dims=["ch"])
        ax_b = CoordinateAxis(data=np.array(["B0", "B1"]), dims=["ch"])
        merged = _build_merged_coordinate_axis(ax_a, ax_b, relabel=False, label_a="", label_b="")
        assert list(merged.data) == ["A0", "A1", "B0", "B1"]

    def test_struct_preserves_fields(self):
        dt = np.dtype([("label", "U8"), ("x", "f4"), ("y", "f4")])
        data_a = np.array([("ch0", 1.0, 2.0), ("ch1", 3.0, 4.0)], dtype=dt)
        data_b = np.array([("ch2", 5.0, 6.0)], dtype=dt)
        ax_a = CoordinateAxis(data=data_a, dims=["ch"])
        ax_b = CoordinateAxis(data=data_b, dims=["ch"])

        merged = _build_merged_coordinate_axis(ax_a, ax_b, relabel=True, label_a="_L", label_b="_R")
        assert len(merged.data) == 3
        assert merged.data[0]["label"] == "ch0_L"
        assert merged.data[2]["label"] == "ch2_R"
        # Non-label fields preserved.
        np.testing.assert_allclose(merged.data[0]["x"], 1.0)
        np.testing.assert_allclose(merged.data[2]["y"], 6.0)

    def test_struct_no_relabel(self):
        dt = np.dtype([("label", "U8"), ("x", "f4")])
        data_a = np.array([("ch0", 1.0)], dtype=dt)
        data_b = np.array([("ch1", 2.0)], dtype=dt)
        ax_a = CoordinateAxis(data=data_a, dims=["ch"])
        ax_b = CoordinateAxis(data=data_b, dims=["ch"])

        merged = _build_merged_coordinate_axis(ax_a, ax_b, relabel=False, label_a="", label_b="")
        assert merged.data[0]["label"] == "ch0"
        assert merged.data[1]["label"] == "ch1"
        np.testing.assert_allclose(merged.data[0]["x"], 1.0)

    def test_struct_union_fields(self):
        """Inputs with different struct fields produce a union dtype."""
        dt_a = np.dtype([("label", "U8"), ("x", "f4")])
        dt_b = np.dtype([("label", "U8"), ("bank", "i4")])
        data_a = np.array([("ch0", 1.0)], dtype=dt_a)
        data_b = np.array([("ch1", 42)], dtype=dt_b)
        ax_a = CoordinateAxis(data=data_a, dims=["ch"])
        ax_b = CoordinateAxis(data=data_b, dims=["ch"])

        merged = _build_merged_coordinate_axis(ax_a, ax_b, relabel=False, label_a="", label_b="")
        assert "label" in merged.data.dtype.names
        assert "x" in merged.data.dtype.names
        assert "bank" in merged.data.dtype.names
        np.testing.assert_allclose(merged.data[0]["x"], 1.0)
        assert merged.data[1]["bank"] == 42
        # A field missing on one side is NaN there if it is a float, else zero.
        assert np.isnan(merged.data[1]["x"])
        assert merged.data[0]["bank"] == 0

    def test_struct_and_plain_axes_keep_their_labels(self):
        """A plain axis is a label field, and a suffix that outgrows the field widens it (#307)."""
        struct = CoordinateAxis(data=np.array([("a_a", 1.0)], dtype=[("label", "U3"), ("x", "f8")]), dims=["ch"])
        plain = CoordinateAxis(data=np.array(["c"]), dims=["ch"])
        ints = CoordinateAxis(data=np.array([7]), dims=["ch"])

        def labels(a, b, relabel):
            return list(_build_merged_coordinate_axis(a, b, relabel, "_a", "_b").data["label"])

        assert labels(struct, plain, True) == ["a_a_a", "c_b"]
        assert labels(plain, struct, True) == ["c_a", "a_a_b"]
        assert labels(struct, plain, False) == ["a_a", "c"]
        assert labels(struct, ints, False) == ["a_a", "7"]

    def test_struct_incompatible_dtypes_raises(self):
        dt_a = np.dtype([("label", "U8"), ("x", "f4")])
        dt_b = np.dtype([("label", "U8"), ("x", "i4")])
        data_a = np.array([("ch0", 1.0)], dtype=dt_a)
        data_b = np.array([("ch1", 2)], dtype=dt_b)
        ax_a = CoordinateAxis(data=data_a, dims=["ch"])
        ax_b = CoordinateAxis(data=data_b, dims=["ch"])

        with pytest.raises(ValueError, match="Incompatible dtypes"):
            _build_merged_coordinate_axis(ax_a, ax_b, relabel=False, label_a="", label_b="")

    def test_struct_label_created_when_absent(self):
        """If relabel=True and no 'label' field exists, one is added."""
        dt = np.dtype([("x", "f4"), ("y", "f4")])
        data_a = np.array([(1.0, 2.0)], dtype=dt)
        data_b = np.array([(3.0, 4.0)], dtype=dt)
        ax_a = CoordinateAxis(data=data_a, dims=["ch"])
        ax_b = CoordinateAxis(data=data_b, dims=["ch"])

        merged = _build_merged_coordinate_axis(ax_a, ax_b, relabel=True, label_a="_L", label_b="_R")
        assert "label" in merged.data.dtype.names
        assert merged.data[0]["label"] == "0_L"
        assert merged.data[1]["label"] == "0_R"


class TestValidateSharedAxes:
    def test_identical_axes_pass(self):
        ch_ax = CoordinateAxis(data=np.array(["C0", "C1"]), dims=["ch"])
        a = AxisArray(np.ones((5, 2)), dims=["time", "ch"], axes={"ch": ch_ax})
        b = AxisArray(np.ones((5, 2)), dims=["time", "ch"], axes={"ch": ch_ax})
        # Should not raise.
        _validate_shared_axes(a, b, concat_dim="feature", align_dim="time", assert_flag=True)

    def test_different_axes_raise(self):
        ax_a = CoordinateAxis(data=np.array(["C0", "C1"]), dims=["ch"])
        ax_b = CoordinateAxis(data=np.array(["X0", "X1"]), dims=["ch"])
        a = AxisArray(np.ones((5, 2)), dims=["time", "ch"], axes={"ch": ax_a})
        b = AxisArray(np.ones((5, 2)), dims=["time", "ch"], axes={"ch": ax_b})
        with pytest.raises(ValueError, match="Shared axis 'ch'"):
            _validate_shared_axes(a, b, concat_dim="feature", align_dim="time", assert_flag=True)

    def test_flag_false_skips(self):
        ax_a = CoordinateAxis(data=np.array(["C0", "C1"]), dims=["ch"])
        ax_b = CoordinateAxis(data=np.array(["X0", "X1"]), dims=["ch"])
        a = AxisArray(np.ones((5, 2)), dims=["time", "ch"], axes={"ch": ax_a})
        b = AxisArray(np.ones((5, 2)), dims=["time", "ch"], axes={"ch": ax_b})
        # Should not raise when flag is False.
        _validate_shared_axes(a, b, concat_dim="feature", align_dim="time", assert_flag=False)


# ---------------------------------------------------------------------------
# ConcatProcessor tests
# ---------------------------------------------------------------------------


class TestBasicConcat:
    def test_concat_along_ch(self):
        settings = ConcatSettings(axis="ch")
        proc = ConcatProcessor(settings)
        n, fs = 10, 100.0

        data_a = np.arange(n * 2, dtype=float).reshape(n, 2)
        data_b = np.arange(n * 3, dtype=float).reshape(n, 3) + 100
        msg_a = _make_msg(data_a, fs=fs, ch_labels=["A0", "A1"])
        msg_b = _make_msg(data_b, fs=fs, ch_labels=["B0", "B1", "B2"])

        proc.push_a(msg_a)
        proc.push_b(msg_b)

        import asyncio

        # asyncio.run (not get_event_loop) so this is robust to other tests in the
        # suite that close/clear the loop policy (e.g. via asyncio.run); get_event_loop
        # raises "no current event loop" on 3.10+ once that has happened.
        result = asyncio.run(proc.__acall__())
        assert result.data.shape == (n, 5)
        np.testing.assert_array_equal(result.data[:, :2], data_a)
        np.testing.assert_array_equal(result.data[:, 2:], data_b)

    def test_concat_direct(self):
        """Test _concat directly (synchronous path used by MergeProcessor)."""
        settings = ConcatSettings(axis="ch", relabel_axis=False)
        proc = ConcatProcessor(settings)
        n = 5

        data_a = np.ones((n, 2))
        data_b = np.ones((n, 3)) * 2
        msg_a = _make_msg(data_a, ch_labels=["A0", "A1"])
        msg_b = _make_msg(data_b, ch_labels=["B0", "B1", "B2"])

        result = proc._concat(msg_a, msg_b)
        assert result.data.shape == (n, 5)
        labels = list(result.axes["ch"].data)
        assert labels == ["A0", "A1", "B0", "B1", "B2"]


class TestConcatRelabel:
    def test_default_suffix(self):
        settings = ConcatSettings(axis="ch", label_a="_left", label_b="_right")
        proc = ConcatProcessor(settings)
        n = 5

        msg_a = _make_msg(np.ones((n, 2)), ch_labels=["X", "Y"])
        msg_b = _make_msg(np.ones((n, 3)), ch_labels=["X", "Y", "Z"])

        result = proc._concat(msg_a, msg_b)
        labels = list(result.axes["ch"].data)
        assert labels == ["X_left", "Y_left", "X_right", "Y_right", "Z_right"]

    def test_no_relabel(self):
        settings = ConcatSettings(axis="ch", relabel_axis=False)
        proc = ConcatProcessor(settings)
        n = 5

        msg_a = _make_msg(np.ones((n, 2)), ch_labels=["A0", "A1"])
        msg_b = _make_msg(np.ones((n, 3)), ch_labels=["B0", "B1", "B2"])

        result = proc._concat(msg_a, msg_b)
        labels = list(result.axes["ch"].data)
        assert labels == ["A0", "A1", "B0", "B1", "B2"]


class TestNewAxisConcat:
    def test_new_feature_axis(self):
        settings = ConcatSettings(axis="feature", relabel_axis=False)
        proc = ConcatProcessor(settings)
        n = 5

        data_a = np.ones((n, 3))
        data_b = np.ones((n, 3)) * 2
        msg_a = _make_msg(data_a, ch_labels=["C0", "C1", "C2"])
        msg_b = _make_msg(data_b, ch_labels=["C0", "C1", "C2"])

        result = proc._concat(msg_a, msg_b)
        assert result.data.shape == (n, 3, 2)
        np.testing.assert_array_equal(result.data[:, :, 0], 1.0)
        np.testing.assert_array_equal(result.data[:, :, 1], 2.0)
        assert "feature" in result.dims

    def test_new_feature_axis_with_labels(self):
        """``label_a`` / ``label_b`` populate a CoordinateAxis on a *new* axis.

        When ``axis`` is not in either input's dims, the suffix-style
        relabel doesn't apply (there's nothing to suffix).  Instead the
        same per-side labels become the new axis's data values.
        """
        settings = ConcatSettings(
            axis="feature",
            label_a="spk",
            label_b="sbp",
        )
        proc = ConcatProcessor(settings)
        n = 5

        # Inputs are (time, ch); neither has a "feature" dim.  After concat
        # the output is (time, ch, feature) with feature labels ("spk", "sbp").
        msg_a = _make_msg(np.ones((n, 3)), ch_labels=["C0", "C1", "C2"])
        msg_b = _make_msg(np.ones((n, 3)) * 2, ch_labels=["C0", "C1", "C2"])

        result = proc._concat(msg_a, msg_b)
        assert result.data.shape == (n, 3, 2)
        assert "feature" in result.dims
        feature_ax = result.axes.get("feature")
        assert feature_ax is not None, "feature axis missing from output"
        assert hasattr(feature_ax, "data"), "feature axis should be a CoordinateAxis with .data"
        np.testing.assert_array_equal(np.asarray(feature_ax.data), np.array(["spk", "sbp"]))
        # Slice 0 = signal A (spk), slice 1 = signal B (sbp).
        np.testing.assert_array_equal(result.data[:, :, 0], 1.0)
        np.testing.assert_array_equal(result.data[:, :, 1], 2.0)

    def test_new_axis_dim_mismatch_raises(self):
        settings = ConcatSettings(axis="feature", relabel_axis=False)
        proc = ConcatProcessor(settings)
        n = 5

        msg_a = _make_msg(np.ones((n, 3)), ch_labels=["C0", "C1", "C2"])
        msg_b = _make_msg(np.ones((n, 4)), ch_labels=["C0", "C1", "C2", "C3"])

        with pytest.raises(ValueError, match="Cannot concatenate along new axis"):
            proc._concat(msg_a, msg_b)

    @requires_mlx
    def test_new_feature_axis_mlx_preserves_backend(self):
        """New-axis concat on mlx.core arrays should keep the backend
        (no silent coercion to numpy via np.expand_dims/np.concatenate)."""
        import mlx.core as mx

        ch_axis = CoordinateAxis(data=np.array(["C0", "C1", "C2"]), dims=["ch"], unit="label")
        time_axis = AxisArray.TimeAxis(fs=100.0, offset=0.0)

        def _msg_mx(np_data):
            return AxisArray(
                data=mx.array(np_data),
                dims=["time", "ch"],
                axes=frozendict({"time": time_axis, "ch": ch_axis}),
                key="",
            )

        n = 5
        np_a = np.ones((n, 3), dtype=np.float32)
        np_b = np.ones((n, 3), dtype=np.float32) * 2.0

        settings = ConcatSettings(axis="feature", label_a="spk", label_b="sbp")
        result = ConcatProcessor(settings)._concat(_msg_mx(np_a), _msg_mx(np_b))

        assert isinstance(result.data, mx.array), f"Expected mx.array, got {type(result.data).__name__}"
        assert result.data.shape == (n, 3, 2)
        assert result.dims == ["time", "ch", "feature"]
        np.testing.assert_array_equal(np.asarray(result.data[:, :, 0]), 1.0)
        np.testing.assert_array_equal(np.asarray(result.data[:, :, 1]), 2.0)
        # Cross-check vs numpy reference.
        np_settings = ConcatSettings(axis="feature", label_a="spk", label_b="sbp")

        def _msg_np(np_data):
            return AxisArray(
                data=np_data,
                dims=["time", "ch"],
                axes=frozendict({"time": time_axis, "ch": ch_axis}),
                key="",
            )

        result_np = ConcatProcessor(np_settings)._concat(_msg_np(np_a), _msg_np(np_b))
        np.testing.assert_allclose(np.asarray(result.data), result_np.data)
        np.testing.assert_array_equal(
            np.asarray(result.axes["feature"].data),
            np.asarray(result_np.axes["feature"].data),
        )

    @requires_mlx
    def test_existing_axis_concat_mlx_preserves_backend(self):
        """Concat along an existing axis on mlx.core arrays should keep
        the backend too (this path uses xp.concat without expand_dims)."""
        import mlx.core as mx

        time_axis = AxisArray.TimeAxis(fs=100.0, offset=0.0)

        def _msg_mx(np_data, ch_labels):
            return AxisArray(
                data=mx.array(np_data),
                dims=["time", "ch"],
                axes=frozendict(
                    {
                        "time": time_axis,
                        "ch": CoordinateAxis(data=np.array(ch_labels), dims=["ch"], unit="label"),
                    }
                ),
                key="",
            )

        n = 5
        np_a = np.ones((n, 2), dtype=np.float32)
        np_b = np.ones((n, 3), dtype=np.float32) * 3.0

        settings = ConcatSettings(axis="ch", relabel_axis=False)
        result = ConcatProcessor(settings)._concat(
            _msg_mx(np_a, ["A0", "A1"]),
            _msg_mx(np_b, ["B0", "B1", "B2"]),
        )

        assert isinstance(result.data, mx.array)
        assert result.data.shape == (n, 5)
        np.testing.assert_array_equal(np.asarray(result.data[:, :2]), 1.0)
        np.testing.assert_array_equal(np.asarray(result.data[:, 2:]), 3.0)


class TestBackendMismatch:
    """Concat across mismatched array backends should fail loudly (default)
    or coerce on opt-in, instead of raising a cryptic MLX-internals error."""

    @staticmethod
    def _msg_mx(np_data, ch_labels):
        import mlx.core as mx

        return AxisArray(
            data=mx.array(np_data),
            dims=["time", "ch"],
            axes=frozendict(
                {
                    "time": AxisArray.TimeAxis(fs=100.0, offset=0.0),
                    "ch": CoordinateAxis(data=np.array(ch_labels), dims=["ch"], unit="label"),
                }
            ),
            key="",
        )

    @requires_mlx
    def test_mismatch_raises_clear_error(self):
        """MLX a + numpy b -> clear, named backend-mismatch error."""
        n = 5
        msg_a = self._msg_mx(np.ones((n, 2), dtype=np.float32), ["A0", "A1"])
        msg_b = _make_msg(np.ones((n, 2), dtype=np.float32) * 2, ch_labels=["B0", "B1"])

        proc = ConcatProcessor(ConcatSettings(axis="feature"))
        with pytest.raises(TypeError, match="mismatched backends"):
            proc._concat(msg_a, msg_b)

    @requires_mlx
    def test_auto_coerce_backend_coerces_b_to_a(self):
        """auto_coerce_backend=True coerces b onto a's namespace instead of raising."""
        import mlx.core as mx

        n = 5
        msg_a = self._msg_mx(np.ones((n, 2), dtype=np.float32), ["A0", "A1"])
        msg_b = _make_msg(np.ones((n, 2), dtype=np.float32) * 2, ch_labels=["B0", "B1"])

        proc = ConcatProcessor(ConcatSettings(axis="feature", auto_coerce_backend=True))
        result = proc._concat(msg_a, msg_b)

        assert isinstance(result.data, mx.array)
        assert result.data.shape == (n, 2, 2)
        np.testing.assert_array_equal(np.asarray(result.data[:, :, 0]), 1.0)
        np.testing.assert_array_equal(np.asarray(result.data[:, :, 1]), 2.0)

    def test_same_backend_numpy_unaffected(self):
        """Matched numpy inputs are never coerced or rejected (default settings)."""
        n = 5
        msg_a = _make_msg(np.ones((n, 2)), ch_labels=["A0", "A1"])
        msg_b = _make_msg(np.ones((n, 2)) * 2, ch_labels=["B0", "B1"])

        result = ConcatProcessor(ConcatSettings(axis="feature"))._concat(msg_a, msg_b)
        assert isinstance(result.data, np.ndarray)
        assert result.data.shape == (n, 2, 2)


class TestAssertIdenticalSharedAxes:
    def test_identical_passes(self):
        settings = ConcatSettings(axis="feature", assert_identical_shared_axes=True)
        proc = ConcatProcessor(settings)
        n = 5

        msg_a = _make_msg(np.ones((n, 2)), ch_labels=["C0", "C1"])
        msg_b = _make_msg(np.ones((n, 2)) * 2, ch_labels=["C0", "C1"])

        result = proc._concat(msg_a, msg_b)
        assert result.data.shape == (n, 2, 2)

    def test_different_raises(self):
        settings = ConcatSettings(axis="feature", assert_identical_shared_axes=True)
        proc = ConcatProcessor(settings)
        n = 5

        msg_a = _make_msg(np.ones((n, 2)), ch_labels=["C0", "C1"])
        msg_b = _make_msg(np.ones((n, 2)) * 2, ch_labels=["X0", "X1"])

        with pytest.raises(ValueError, match="Shared axis 'ch'"):
            proc._concat(msg_a, msg_b)

    def test_flag_false_allows_different(self):
        settings = ConcatSettings(axis="feature", assert_identical_shared_axes=False)
        proc = ConcatProcessor(settings)
        n = 5

        msg_a = _make_msg(np.ones((n, 2)), ch_labels=["C0", "C1"])
        msg_b = _make_msg(np.ones((n, 2)) * 2, ch_labels=["X0", "X1"])

        result = proc._concat(msg_a, msg_b)
        assert result.data.shape == (n, 2, 2)


class TestStructAwareConcat:
    def test_struct_axis_concat(self):
        settings = ConcatSettings(axis="ch", label_a="_L", label_b="_R")
        proc = ConcatProcessor(settings)
        n = 5

        dt = np.dtype([("label", "U8"), ("x", "f4"), ("y", "f4")])
        ch_a = np.array([("ch0", 1.0, 2.0), ("ch1", 3.0, 4.0)], dtype=dt)
        ch_b = np.array([("ch2", 5.0, 6.0)], dtype=dt)
        ax_a = CoordinateAxis(data=ch_a, dims=["ch"])
        ax_b = CoordinateAxis(data=ch_b, dims=["ch"])

        msg_a = _make_msg(np.ones((n, 2)), ch_axis=ax_a)
        msg_b = _make_msg(np.ones((n, 1)) * 2, ch_axis=ax_b)

        result = proc._concat(msg_a, msg_b)
        assert result.data.shape == (n, 3)
        ch_out = result.axes["ch"].data
        assert ch_out[0]["label"] == "ch0_L"
        assert ch_out[2]["label"] == "ch2_R"
        np.testing.assert_allclose(ch_out[0]["x"], 1.0)
        np.testing.assert_allclose(ch_out[2]["y"], 6.0)


class TestCachedAxes:
    def test_cache_reused(self):
        settings = ConcatSettings(axis="ch")
        proc = ConcatProcessor(settings)
        n = 5

        msg_a = _make_msg(np.ones((n, 2)), ch_labels=["A0", "A1"])
        msg_b = _make_msg(np.ones((n, 2)), ch_labels=["B0", "B1"])

        proc._concat(msg_a, msg_b)
        first_cache = proc.state.cached_axes

        proc._concat(msg_a, msg_b)
        assert proc.state.cached_axes is first_cache  # Same dict object.

    def test_time_offset_is_taken_from_the_live_message(self):
        """A LinearAxis must never be served from the cache.

        ``offset`` advances every message, so caching the time axis pins every
        output to the first message's time base. ``align_axis`` used to be the
        only thing that saved you from this, because the alignment axis is the
        one axis excluded from the cache — but it defaults to None.
        """
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        offsets = [0.0, 0.04, 0.08]
        out = [
            proc._concat(
                _make_msg(np.ones((4, 2)), offset=t, ch_labels=["A0", "A1"]),
                _make_msg(np.ones((4, 2)), offset=t, ch_labels=["B0", "B1"]),
            )
            for t in offsets
        ]
        assert [o.axes["time"].offset for o in out] == offsets
        # The cache is not rebuilt to achieve it: a changing offset is not a
        # configuration change.
        assert proc.state.cached_axes is not None
        assert "time" not in proc.state.cached_axes

    def test_non_concat_coordinate_axis_change_invalidates_cache(self):
        """Every cached axis has to be fingerprinted, not just the concat axis.

        ``_build_cached_axes`` copies all coordinate axes into the cache, so a
        relabelled *band* axis would otherwise keep emitting the first
        message's labels — the concat-axis hash cannot see it.
        """

        def msg(band: list[str], fill: float) -> AxisArray:
            return AxisArray(
                np.full((4, 2, 3), fill),
                dims=["time", "ch", "band"],
                axes={
                    "time": AxisArray.TimeAxis(fs=100.0),
                    "ch": CoordinateAxis(data=np.array(["c0", "c1"]), dims=["ch"]),
                    "band": CoordinateAxis(data=np.array(band), dims=["band"]),
                },
            )

        proc = ConcatProcessor(ConcatSettings(axis="ch", relabel_axis=False))
        first = proc._concat(msg(["alpha", "beta", "gamma"], 1.0), msg(["alpha", "beta", "gamma"], 2.0))
        assert list(first.axes["band"].data) == ["alpha", "beta", "gamma"]

        second = proc._concat(msg(["delta", "theta", "mu"], 1.0), msg(["delta", "theta", "mu"], 2.0))
        assert list(second.axes["band"].data) == ["delta", "theta", "mu"]

    def test_unchanged_coordinate_axes_do_not_invalidate_cache(self):
        """The converse: equal axes rebuilt per message must not look like a
        change, or the cache would be rebuilt at the sample rate."""
        proc = ConcatProcessor(ConcatSettings(axis="ch"))

        def pair(offset: float):
            return (
                _make_msg(np.ones((4, 2)), offset=offset, ch_labels=["A0", "A1"]),
                _make_msg(np.ones((4, 2)), offset=offset, ch_labels=["B0", "B1"]),
            )

        proc._concat(*pair(0.0))
        first_cache = proc.state.cached_axes
        for i in range(1, 4):
            proc._concat(*pair(i * 0.04))
        assert proc.state.cached_axes is first_cache

    def test_cached_axes_are_still_owned(self):
        """Coordinate axes are copied, not aliased: input axes may be views into
        a transport buffer whose lifetime ends with the callback."""
        proc = ConcatProcessor(ConcatSettings(axis="ch", relabel_axis=False))
        band = CoordinateAxis(data=np.array(["b0", "b1", "b2"]), dims=["band"])

        def msg(fill: float) -> AxisArray:
            return AxisArray(
                np.full((4, 2, 3), fill),
                dims=["time", "ch", "band"],
                axes={
                    "time": AxisArray.TimeAxis(fs=100.0),
                    "ch": CoordinateAxis(data=np.array(["c0", "c1"]), dims=["ch"]),
                    "band": band,
                },
            )

        a = msg(1.0)
        out = proc._concat(a, msg(2.0))
        assert out.axes["band"] is not a.axes["band"]
        assert out.axes["band"].data is not a.axes["band"].data
        assert list(out.axes["band"].data) == ["b0", "b1", "b2"]

    def test_output_axes_follow_input_dim_order(self):
        """Serving some axes from the cache and some live must not reorder them."""
        proc = ConcatProcessor(ConcatSettings(axis="ch", relabel_axis=False))

        def msg(fill: float) -> AxisArray:
            return AxisArray(
                np.full((4, 2, 3), fill),
                dims=["time", "ch", "band"],
                axes={
                    "time": AxisArray.TimeAxis(fs=100.0),
                    "ch": CoordinateAxis(data=np.array(["c0", "c1"]), dims=["ch"]),
                    "band": CoordinateAxis(data=np.array(["b0", "b1", "b2"]), dims=["band"]),
                },
            )

        out = proc._concat(msg(1.0), msg(2.0))
        assert list(out.axes.keys()) == ["time", "ch", "band"]

    def test_memoized_fingerprint_matches_the_uncached_one(self):
        """The identity fast path must be invisible: same answer, every message.

        Covers both regimes — a source reusing one axis object (memo hits) and
        one rebuilding an equal axis per message (memo misses).
        """
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        shared = CoordinateAxis(data=np.array(["A0", "A1"]), dims=["ch"], unit="label")
        for reuse in (True, False):
            for i in range(4):
                msg = _make_msg(
                    np.ones((4, 2)),
                    offset=i * 0.04,
                    ch_axis=shared if reuse else CoordinateAxis(data=np.array(["A0", "A1"]), dims=["ch"], unit="label"),
                )
                memoized = proc._fingerprint(msg, proc.state.memo_a)
                assert memoized == proc._fingerprint(msg, None)

    def test_memo_notices_a_new_axis_object_with_new_values(self):
        """A memo miss must fall through to the content digest, not reuse."""
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        first = proc._fingerprint(_make_msg(np.ones((4, 2)), ch_labels=["A0", "A1"]), proc.state.memo_a)
        same = proc._fingerprint(_make_msg(np.ones((4, 2)), ch_labels=["A0", "A1"]), proc.state.memo_a)
        other = proc._fingerprint(_make_msg(np.ones((4, 2)), ch_labels=["Z0", "Z1"]), proc.state.memo_a)
        assert first == same
        assert first != other

    def test_cache_invalidated_on_shape_change(self):
        settings = ConcatSettings(axis="ch", relabel_axis=False)
        proc = ConcatProcessor(settings)
        n = 5

        msg_a1 = _make_msg(np.ones((n, 2)), ch_labels=["A0", "A1"])
        msg_b1 = _make_msg(np.ones((n, 3)), ch_labels=["B0", "B1", "B2"])
        proc._concat(msg_a1, msg_b1)
        first_cache = proc.state.cached_axes

        # Change A to 4 channels.
        msg_a2 = _make_msg(np.ones((n, 4)), ch_labels=["A0", "A1", "A2", "A3"])
        proc._concat(msg_a2, msg_b1)
        assert proc.state.cached_axes is not first_cache

    def test_cached_axes_are_reused_and_owned(self):
        """Concat reuses owned non-time output axes across messages."""
        shared_feature_axis = CoordinateAxis(data=np.array(["spk", "sbp"]), dims=["feature"])
        shared_ch_a = CoordinateAxis(data=np.array(["A"]), dims=["ch"])
        shared_ch_b = CoordinateAxis(data=np.array(["B"]), dims=["ch"])

        def _messages(fill: float, ch_axis: CoordinateAxis) -> list[AxisArray]:
            return [
                AxisArray(
                    data=np.full((3, 1, 2), fill + index, dtype=np.float64),
                    dims=["time", "ch", "feature"],
                    axes={
                        "time": AxisArray.TimeAxis(fs=100.0, offset=index * 0.03),
                        "ch": ch_axis,
                        "feature": shared_feature_axis,
                    },
                )
                for index in range(3)
            ]

        messages_a = _messages(1.0, shared_ch_a)
        messages_b = _messages(2.0, shared_ch_b)
        for messages in (messages_a, messages_b):
            for axis_name in ("ch", "feature"):
                assert all(message.axes[axis_name] is messages[0].axes[axis_name] for message in messages)

        proc = ConcatProcessor(ConcatSettings(axis="ch", relabel_axis=False, align_axis="time"))
        outputs = [proc._concat(message_a, message_b) for message_a, message_b in zip(messages_a, messages_b)]

        for axis_name in ("ch", "feature"):
            assert all(output.axes[axis_name] is outputs[0].axes[axis_name] for output in outputs)
            assert all(
                output.axes[axis_name] is not message.axes[axis_name] for output, message in zip(outputs, messages_a)
            )
            assert all(
                output.axes[axis_name] is not message.axes[axis_name] for output, message in zip(outputs, messages_b)
            )


# ---------------------------------------------------------------------------
# Attrs merge + promotion
# ---------------------------------------------------------------------------


def _msg_with_attrs(
    data: np.ndarray,
    ch_labels: list[str] | None = None,
    ch_axis: CoordinateAxis | None = None,
    attrs: dict | None = None,
) -> AxisArray:
    """Helper to build a (time, ch) AxisArray with attrs."""
    base = _make_msg(data, ch_labels=ch_labels, ch_axis=ch_axis)
    return AxisArray(
        base.data,
        dims=base.dims,
        axes=base.axes,
        key=base.key,
        attrs=attrs or {},
    )


class TestClassifyAttrs:
    def test_equal_keys_returned_as_shared(self):
        equal, promote_a, promote_b = _classify_attrs(
            {"manufacturer": "CereLink", "unit": "uV"},
            {"manufacturer": "CereLink", "unit": "uV"},
        )
        assert equal == {"manufacturer": "CereLink", "unit": "uV"}
        assert promote_a == {} and promote_b == {}

    def test_differing_keys_split(self):
        equal, promote_a, promote_b = _classify_attrs(
            {"device": "HUB1"},
            {"device": "HUB2"},
        )
        assert equal == {}
        assert promote_a == {"device": "HUB1"}
        assert promote_b == {"device": "HUB2"}

    def test_partial_presence_uses_missing_sentinel(self):
        equal, promote_a, promote_b = _classify_attrs(
            {"gain": 1.5},
            {},
        )
        assert equal == {}
        assert promote_a == {"gain": 1.5}
        assert promote_b == {"gain": _MISSING}

    def test_unsupported_attr_type_raises(self):
        with pytest.raises(TypeError, match="unsupported value type"):
            _classify_attrs({"bands": [1, 2, 3]}, {"bands": [4, 5, 6]})


class TestAttrsMerge:
    """Concat-level tests for the attrs merge + promotion behaviour."""

    def _concat_with_attrs(self, attrs_a: dict, attrs_b: dict, *, relabel: bool = False):
        settings = ConcatSettings(axis="ch", relabel_axis=relabel)
        proc = ConcatProcessor(settings)
        n = 5
        msg_a = _msg_with_attrs(np.ones((n, 2)), ch_labels=["A0", "A1"], attrs=attrs_a)
        msg_b = _msg_with_attrs(np.ones((n, 3)), ch_labels=["B0", "B1", "B2"], attrs=attrs_b)
        return proc._concat(msg_a, msg_b)

    def test_equal_attrs_preserved(self):
        result = self._concat_with_attrs(
            {"manufacturer": "CereLink"},
            {"manufacturer": "CereLink"},
        )
        assert result.attrs == {"manufacturer": "CereLink"}
        # Channel axis stays plain string array — no field added.
        assert result.axes["ch"].data.dtype.names is None

    def test_differing_attrs_promoted_to_struct_field(self):
        result = self._concat_with_attrs(
            {"device": "HUB1"},
            {"device": "HUB2"},
        )
        # Conflicting attr removed from .attrs.
        assert "device" not in result.attrs
        # Channel axis promoted to struct with label + device.
        ch_data = result.axes["ch"].data
        assert ch_data.dtype.names is not None
        assert "device" in ch_data.dtype.names
        assert "label" in ch_data.dtype.names
        # First 2 rows (from A) have "HUB1"; last 3 (from B) have "HUB2".
        assert list(ch_data["device"][:2]) == ["HUB1", "HUB1"]
        assert list(ch_data["device"][2:]) == ["HUB2", "HUB2", "HUB2"]
        # Labels are preserved on the new struct.
        assert list(ch_data["label"]) == ["A0", "A1", "B0", "B1", "B2"]

    def test_partial_presence_promoted_with_sentinel(self):
        result = self._concat_with_attrs(
            {"gain": 1.5},
            {},
        )
        ch_data = result.axes["ch"].data
        assert "gain" in ch_data.dtype.names
        # First 2 rows = 1.5; last 3 rows = NaN (missing on B).
        np.testing.assert_allclose(ch_data["gain"][:2], [1.5, 1.5])
        assert np.all(np.isnan(ch_data["gain"][2:]))

    def test_equal_and_differing_mix(self):
        result = self._concat_with_attrs(
            {"vendor": "X", "device": "HUB1"},
            {"vendor": "X", "device": "HUB2"},
        )
        assert result.attrs == {"vendor": "X"}
        ch_data = result.axes["ch"].data
        assert "device" in ch_data.dtype.names
        assert "vendor" not in ch_data.dtype.names
        assert list(ch_data["device"]) == ["HUB1", "HUB1", "HUB2", "HUB2", "HUB2"]

    def test_collision_with_existing_field_drops_attr(self, caplog):
        # Both inputs have a per-channel `device` field already; their attrs also
        # try to promote `device`. The existing field must win.
        dt = np.dtype([("label", "U8"), ("device", "U8")])
        ch_a_data = np.array([("A0", "DEV_A0"), ("A1", "DEV_A1")], dtype=dt)
        ch_b_data = np.array([("B0", "DEV_B0"), ("B1", "DEV_B1")], dtype=dt)
        ax_a = CoordinateAxis(data=ch_a_data, dims=["ch"])
        ax_b = CoordinateAxis(data=ch_b_data, dims=["ch"])

        settings = ConcatSettings(axis="ch", relabel_axis=False)
        proc = ConcatProcessor(settings)
        n = 5
        msg_a = _msg_with_attrs(np.ones((n, 2)), ch_axis=ax_a, attrs={"device": "from_attrs_A"})
        msg_b = _msg_with_attrs(np.ones((n, 2)), ch_axis=ax_b, attrs={"device": "from_attrs_B"})

        with caplog.at_level("WARNING"):
            result = proc._concat(msg_a, msg_b)

        # Existing per-channel field untouched.
        ch_data = result.axes["ch"].data
        assert list(ch_data["device"]) == ["DEV_A0", "DEV_A1", "DEV_B0", "DEV_B1"]
        # Attr dropped from output .attrs.
        assert "device" not in result.attrs
        # Warning logged.
        assert any("collides with existing struct field" in rec.message for rec in caplog.records)

    def test_chained_concat_keeps_every_attr(self, caplog):
        """An attr goes into the field an earlier Concat made for it, whichever side it is on (#307)."""

        def msg(key, **attrs):
            return _msg_with_attrs(np.ones((5, 1)), ch_labels=[key], attrs=attrs)

        def concat(a, b):
            return ConcatProcessor(ConcatSettings(axis="ch", relabel_axis=False))._concat(a, b)

        ab = concat(msg("a", gain=1.0, site="x"), msg("b", gain=2.0, site="y"))
        c = msg("c", gain=3, site="longer")
        for result, order in ((concat(ab, c), [0, 1, 2]), (concat(c, ab), [2, 0, 1])):
            ch = result.axes["ch"].data
            assert list(ch["label"]) == [["a", "b", "c"][i] for i in order]
            assert list(ch["gain"]) == [[1.0, 2.0, 3.0][i] for i in order]
            assert list(ch["site"]) == [["x", "y", "longer"][i] for i in order]
            assert result.attrs == {}
        assert not caplog.records

        # Whole numbers so far, then a fraction; and an input with no value at all.
        counts = concat(msg("a", gain=1), msg("b", gain=2))
        assert list(concat(counts, msg("c", gain=2.5)).axes["ch"].data["gain"]) == [1.0, 2.0, 2.5]
        assert np.isnan(concat(ab, msg("c")).axes["ch"].data["gain"][2])

        # A value shared by both halves of the second pair fills in each of its elements.
        cd = concat(msg("c", gain=3.0), msg("d", gain=3.0))
        assert list(concat(ab, cd).axes["ch"].data["gain"]) == [1.0, 2.0, 3.0, 3.0]

    def test_own_field_wins_while_the_other_input_is_filled_in(self, caplog):
        ax = CoordinateAxis(data=np.array([("A0", 1.0)], dtype=[("label", "U2"), ("gain", "f4")]), dims=["ch"])
        proc = ConcatProcessor(ConcatSettings(axis="ch", relabel_axis=False))

        def concat(gain_a, gain_b):
            a = _msg_with_attrs(np.ones((5, 1)), ch_axis=ax, attrs={"gain": gain_a})
            return proc._concat(a, _msg_with_attrs(np.ones((5, 1)), ch_labels=["B0"], attrs={"gain": gain_b}))

        result = concat(9.0, 3.0)
        assert list(result.axes["ch"].data["gain"]) == [1.0, 3.0]
        assert result.axes["ch"].data.dtype["gain"] == "f4"
        assert sum("collides" in rec.message for rec in caplog.records) == 1

        # An attr equal on both inputs is filled in too, and stays an attr.
        result = concat(9.0, 9.0)
        assert list(result.axes["ch"].data["gain"]) == [1.0, 9.0]
        assert result.attrs == {"gain": 9.0}

        # Text cannot go into a numeric field: dropped with a warning, not turned into text.
        caplog.clear()
        result = concat(9.0, "high")
        assert np.isnan(result.axes["ch"].data["gain"][1])
        assert any("collides" in rec.message for rec in caplog.records)
        # The input's own axis is not written to.
        assert ax.data["gain"][0] == 1.0

    def test_non_struct_axis_with_promoted_field(self):
        # Starting axis is a plain string label array; promotion should convert
        # it to a structured array with "label" + the promoted field.
        result = self._concat_with_attrs(
            {"device": "HUB1"},
            {"device": "HUB2"},
        )
        ch_data = result.axes["ch"].data
        assert ch_data.dtype.names is not None
        # "label" field carries the original strings.
        assert list(ch_data["label"]) == ["A0", "A1", "B0", "B1", "B2"]

    def test_unsupported_attr_type_raises(self):
        with pytest.raises(TypeError, match="unsupported value type"):
            self._concat_with_attrs(
                {"bands": [1, 2, 3]},
                {"bands": [4, 5, 6]},
            )

    def test_equal_non_scalar_attrs_pass_through(self):
        """Equal arrays and dicts are kept as they are; only promoting a non-scalar raises (#231)."""
        proc = ConcatProcessor(ConcatSettings(axis="ch"))

        def concat(gain_a, gain_b):
            attrs_a = {"gain": gain_a, "meta": {"gain": gain_a, "unit": "uV"}}
            attrs_b = {"gain": gain_b, "meta": {"gain": gain_b, "unit": "uV"}}
            a = _msg_with_attrs(np.ones((5, 2)), ch_labels=["A0", "A1"], attrs=attrs_a)
            b = _msg_with_attrs(np.ones((5, 2)), ch_labels=["B0", "B1"], attrs=attrs_b)
            return proc._concat(a, b)

        # Three entries on two-channel inputs: not one per channel, so it describes the whole message.
        gain = np.array([0.25, 0.50, 0.75])
        assert concat(gain, gain.copy()).attrs["gain"] is gain
        # A value that changes on both sides, by less than repr() shows, is not served from the cache.
        new_gain = gain + 1e-12
        assert concat(new_gain, new_gain.copy()).attrs["meta"]["gain"] is new_gain
        with pytest.raises(TypeError, match="unsupported value type"):
            concat(gain, gain * 2)

    def test_equal_per_element_array_attr_raises(self):
        """An equal array with one entry per concat-axis element is ambiguous (#284)."""
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        gain = np.array([0.25, 0.50])
        a = _msg_with_attrs(np.ones((5, 2)), ch_labels=["A0", "A1"], attrs={"gain": gain})
        b = _msg_with_attrs(np.ones((5, 2)), ch_labels=["B0", "B1"], attrs={"gain": gain.copy()})
        with pytest.raises(ValueError, match="one entry per 'ch' element"):
            proc._concat(a, b)

    def test_new_axis_promotion(self):
        """Promotion across a new axis: each input contributes 1 element."""
        settings = ConcatSettings(axis="feature", label_a="spk", label_b="sbp")
        proc = ConcatProcessor(settings)
        n = 5
        msg_a = _msg_with_attrs(np.ones((n, 3)), ch_labels=["C0", "C1", "C2"], attrs={"device": "HUB1"})
        msg_b = _msg_with_attrs(np.ones((n, 3)) * 2, ch_labels=["C0", "C1", "C2"], attrs={"device": "HUB2"})
        result = proc._concat(msg_a, msg_b)

        feature_ax = result.axes["feature"]
        ch_data = feature_ax.data
        assert ch_data.dtype.names is not None
        assert "device" in ch_data.dtype.names
        assert "label" in ch_data.dtype.names
        # Feature axis carries label_a, label_b (1 element each).
        assert list(ch_data["label"]) == ["spk", "sbp"]
        assert list(ch_data["device"]) == ["HUB1", "HUB2"]

    def test_attrs_change_invalidates_cache(self):
        # Changing only attrs (not shape or labels) must rebuild the cache so the
        # next message's output picks up the new attrs.
        settings = ConcatSettings(axis="ch", relabel_axis=False)
        proc = ConcatProcessor(settings)
        n = 5

        msg_a1 = _msg_with_attrs(np.ones((n, 2)), ch_labels=["A0", "A1"], attrs={"manufacturer": "X"})
        msg_b1 = _msg_with_attrs(np.ones((n, 3)), ch_labels=["B0", "B1", "B2"], attrs={"manufacturer": "X"})
        r1 = proc._concat(msg_a1, msg_b1)
        assert r1.attrs == {"manufacturer": "X"}

        msg_a2 = _msg_with_attrs(np.ones((n, 2)), ch_labels=["A0", "A1"], attrs={"manufacturer": "Y"})
        msg_b2 = _msg_with_attrs(np.ones((n, 3)), ch_labels=["B0", "B1", "B2"], attrs={"manufacturer": "Y"})
        r2 = proc._concat(msg_a2, msg_b2)
        assert r2.attrs == {"manufacturer": "Y"}

    def test_empty_attrs_round_trip(self):
        # Sanity check: no attrs in, empty dict out, no struct field added.
        result = self._concat_with_attrs({}, {})
        assert result.attrs == {}
        assert result.axes["ch"].data.dtype.names is None


class TestLinearAxesAreCachedAndWatched:
    """A ``LinearAxis`` that is not the stream dimension describes the stream.

    ``_build_cached_axes`` used to skip every axis without ``.data``, on the
    reasoning that ``offset`` advances per message -- true of the stream axis and
    of nothing else. The cost was not just a missing cache entry: the fingerprint
    skipped them too, so a ``freq`` axis whose gain diverged between A and B
    mid-stream never invalidated the cache, and ``_validate_shared_axes`` -- which
    runs only on rebuild -- never re-ran to catch it. Caught on the first
    message, silent on every one after.
    """

    @staticmethod
    def _msg(key, labels, gain=1.0, offset=0.0, n_time=4, stream_dim="time"):
        kwargs = {"stream_dim": stream_dim} if stream_dim else {}
        return AxisArray(
            np.zeros((n_time, 3, len(labels)), np.float32),
            dims=["time", "freq", "ch"],
            axes={
                "time": AxisArray.TimeAxis(fs=100.0),
                "freq": AxisArray.LinearAxis(gain=gain, offset=offset),
                "ch": CoordinateAxis(data=np.array(labels), dims=["ch"]),
            },
            key=key,
            **kwargs,
        )

    def _settings(self):
        return ConcatSettings(axis="ch", assert_identical_shared_axes=True)

    def test_a_gain_divergence_after_the_first_message_is_caught(self):
        proc = ConcatProcessor(self._settings())
        proc._concat(self._msg("A", ["a0", "a1"]), self._msg("B", ["b0", "b1"]))
        with pytest.raises(ValueError, match="different gain"):
            proc._concat(self._msg("A", ["a0", "a1"], gain=1.0), self._msg("B", ["b0", "b1"], gain=2.0))

    def test_an_offset_divergence_after_the_first_message_is_caught(self):
        """Two spectra merged along `ch` whose `freq` axes start 70 Hz apart are
        not the same axis, and the output can only claim one of them."""
        proc = ConcatProcessor(self._settings())
        proc._concat(self._msg("A", ["a0", "a1"]), self._msg("B", ["b0", "b1"]))
        with pytest.raises(ValueError, match="different offset"):
            proc._concat(self._msg("A", ["a0", "a1"], offset=0.0), self._msg("B", ["b0", "b1"], offset=70.0))

    def test_the_non_chunk_linear_axis_is_cached(self):
        proc = ConcatProcessor(self._settings())
        proc._concat(self._msg("A", ["a0", "a1"]), self._msg("B", ["b0", "b1"]))
        assert "freq" in proc.state.cached_axes

    def test_the_chunk_axis_is_not_cached(self):
        """Its offset advances; caching would freeze the output's time base."""
        proc = ConcatProcessor(self._settings())
        proc._concat(self._msg("A", ["a0", "a1"]), self._msg("B", ["b0", "b1"]))
        assert "time" not in proc.state.cached_axes

    def test_the_chunk_axis_offset_still_reaches_the_output(self):
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        proc._concat(self._msg("A", ["a0", "a1"]), self._msg("B", ["b0", "b1"]))
        later = self._msg("A", ["a0", "a1"])
        later = AxisArray(
            later.data,
            dims=later.dims,
            axes={**later.axes, "time": AxisArray.TimeAxis(fs=100.0, offset=9.99)},
            key="A",
            stream_dim="time",
        )
        out = proc._concat(later, self._msg("B", ["b0", "b1"]))
        assert out.axes["time"].offset == pytest.approx(9.99)

    def test_an_advancing_chunk_offset_does_not_rebuild_the_cache(self):
        """Its offset is deliberately left out of the fingerprint; folding it in
        would rebuild at the sample rate."""
        proc = ConcatProcessor(ConcatSettings(axis="ch"))

        def pair(offset):
            a = self._msg("A", ["a0", "a1"])
            b = self._msg("B", ["b0", "b1"])
            fix = lambda m, k: AxisArray(  # noqa: E731
                m.data,
                dims=m.dims,
                axes={**m.axes, "time": AxisArray.TimeAxis(fs=100.0, offset=offset)},
                key=k,
                stream_dim="time",
            )
            return fix(a, "A"), fix(b, "B")

        proc._concat(*pair(0.0))
        first = proc.state.cached_axes
        for i in range(1, 4):
            proc._concat(*pair(i * 0.04))
        assert proc.state.cached_axes is first

    def test_an_undeclared_stream_dim_caches_no_linear_axis(self):
        """Without the declaration there is no way to tell which one advances,
        so none is cached and none is watched -- the old behaviour."""
        proc = ConcatProcessor(self._settings())
        proc._concat(
            self._msg("A", ["a0", "a1"], stream_dim=None),
            self._msg("B", ["b0", "b1"], stream_dim=None),
        )
        assert "freq" not in proc.state.cached_axes
        assert "time" not in proc.state.cached_axes

    def test_a_sample_rate_change_still_rebuilds(self):
        """The stream axis contributes its gain, so an fs change is not silent."""
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        proc._concat(self._msg("A", ["a0", "a1"]), self._msg("B", ["b0", "b1"]))
        first = proc.state.cached_axes

        def at_fs(key, labels, fs):
            m = self._msg(key, labels)
            return AxisArray(
                m.data,
                dims=m.dims,
                axes={**m.axes, "time": AxisArray.TimeAxis(fs=fs)},
                key=key,
                stream_dim="time",
            )

        proc._concat(at_fs("A", ["a0", "a1"], 200.0), at_fs("B", ["b0", "b1"], 200.0))
        assert proc.state.cached_axes is not first


class TestTheChunkLengthDoesNotRebuildTheCache:
    """The stream dimension's length is however much arrived, not a property of
    the stream. It used to be part of the fingerprint, so any jittering source
    rebuilt the cache on every message -- a deepcopy of every coordinate axis
    per message, which is the exact cost ``cached_axes`` exists to avoid.
    """

    @staticmethod
    def _msg(key, labels, n_time, stream_dim="time"):
        kwargs = {"stream_dim": stream_dim} if stream_dim else {}
        return AxisArray(
            np.zeros((n_time, len(labels)), np.float32),
            dims=["time", "ch"],
            axes={
                "time": AxisArray.TimeAxis(fs=100.0),
                "ch": CoordinateAxis(data=np.array(labels), dims=["ch"]),
            },
            key=key,
            **kwargs,
        )

    def _rebuild_count(self, sizes, stream_dim="time"):
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        proc._concat(self._msg("A", ["a0", "a1"], 40, stream_dim), self._msg("B", ["b0", "b1"], 40, stream_dim))
        seen, count = proc.state.cached_axes, 0
        for size in sizes:
            proc._concat(self._msg("A", ["a0", "a1"], size, stream_dim), self._msg("B", ["b0", "b1"], size, stream_dim))
            if proc.state.cached_axes is not seen:
                count += 1
                seen = proc.state.cached_axes
        return count

    def test_a_jittering_chunk_size_does_not_rebuild(self):
        assert self._rebuild_count([37, 41, 39, 40]) == 0

    def test_a_constant_chunk_size_does_not_either(self):
        assert self._rebuild_count([40, 40, 40, 40]) == 0

    def test_an_undeclared_stream_dim_still_rebuilds(self):
        """Nothing says which length is the per-message one, so the whole shape
        stays in the fingerprint. Conservative, and the old behaviour."""
        assert self._rebuild_count([37, 41, 39, 40], stream_dim=None) == 4

    def test_a_real_shape_change_still_rebuilds(self):
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        proc._concat(self._msg("A", ["a0", "a1"], 40), self._msg("B", ["b0", "b1"], 40))
        first = proc.state.cached_axes
        proc._concat(self._msg("A", ["a0", "a1"], 37), self._msg("B", ["b0", "b1", "b2"], 37))
        assert proc.state.cached_axes is not first

    def test_a_new_axis_concat_still_reports_mismatched_shapes_clearly(self):
        """Every dimension must agree when stacking along a new one, including
        the stream dimension -- which the fingerprint no longer watches. The
        check moved to run per message so the error still names both inputs
        rather than surfacing as a backend shape error."""
        proc = ConcatProcessor(ConcatSettings(axis="trial"))
        proc._concat(self._msg("A", ["c0", "c1"], 40), self._msg("B", ["c0", "c1"], 40))
        with pytest.raises(ValueError, match=r"dimension 'time' has size 40 in A but 37 in B"):
            proc._concat(self._msg("A", ["c0", "c1"], 40), self._msg("B", ["c0", "c1"], 37))


class TestConfigId:
    @staticmethod
    def _run(proc, id_a, id_b, attrs_b=None):
        a = replace(_msg_with_attrs(np.ones((4, 2)), ch_labels=["x", "y"]), config_id=id_a)
        b = replace(_msg_with_attrs(np.ones((4, 2)), ch_labels=["x", "y"], attrs=attrs_b), config_id=id_b)
        return proc._concat(a, b).config_id

    def test_config_id_joins_both_inputs(self):
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        ids = [self._run(proc, a, b) for a, b in [(1, 2), (1, 2), (3, 2), (3, 4), (0, 4), (3, 0)]]
        assert 0 not in ids[:4] and ids[0] == ids[1]
        assert len(set(ids[1:4])) == 3
        assert ids[4:] == [0, 0]

    def test_promoted_attrs_change_the_config_id(self):
        """Attrs promoted onto the concat axis change the layout, though neither input's id changes."""
        proc = ConcatProcessor(ConcatSettings(axis="ch"))
        ids = [self._run(proc, 1, 2, attrs_b={"gain": g}) for g in (1.0, 1.0, 2.0)]
        assert ids[0] == ids[1] != ids[2]


@pytest.mark.parametrize("side", ["a", "b"])
def test_end_of_stream_on_one_input_gives_one_empty_output(side):
    """An empty new-segment message on one input is not paired with the other input's data."""
    import asyncio

    proc = ConcatProcessor(ConcatSettings(axis="ch"))

    def msg(value, segment, labels):
        return replace(_make_msg(np.full((3, 2), value), ch_labels=labels), segment=segment, config_id=7)

    a0, b0 = msg(1.0, 0, ["A0", "A1"]), msg(2.0, 0, ["B0", "B1"])
    proc.push_a(a0)
    proc.push_b(b0)
    getattr(proc, f"push_{side}")(end_of_stream(a0 if side == "a" else b0))
    proc.push_a(msg(3.0, 2 if side == "a" else 0, ["A0", "A1"]))
    proc.push_b(msg(4.0, 2 if side == "b" else 0, ["B0", "B1"]))

    async def run():
        return [await proc.__acall__() for _ in range(3)]

    out = asyncio.run(run())
    assert [o.segment for o in out] == [0, 1, 2]
    assert out[1].data.shape == (0, 4)
    assert list(out[1].axes["ch"].data) == list(out[0].axes["ch"].data)
    assert out[1].config_id == out[0].config_id != 0
    np.testing.assert_array_equal(out[2].data, np.repeat([[3.0, 3.0, 4.0, 4.0]], 3, axis=0))
