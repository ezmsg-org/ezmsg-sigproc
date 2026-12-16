"""
Streaming zero-phase Butterworth filter implemented as a two-stage composite processor.

Stage 1: Forward causal Butterworth filter (from ezmsg.sigproc.butterworthfilter)
Stage 2: Backward acausal filter with buffering (ButterworthBackwardFilterTransformer)

The output is delayed by `pad_length` samples to ensure the backward pass has sufficient
future context. The pad_length is computed analytically using scipy's heuristic.
"""

import functools
import typing

import numpy as np
import scipy.signal
from array_api_compat import get_namespace, is_cupy_array, is_numpy_array
from ezmsg.baseproc import BaseTransformerUnit, resolve_configured_stream_dim
from ezmsg.baseproc.composite import CompositeProcessor
from ezmsg.util.messages.axisarray import AxisArray, slice_along_axis
from ezmsg.util.messages.util import replace

from .butterworthfilter import (
    ButterworthFilterSettings,
    ButterworthFilterTransformer,
    butter_design_fun,
)
from .filter import (
    _HAS_MLX_METAL,
    BACoeffs,
    FilterByDesignTransformer,
    SOSCoeffs,
    _sosfilt_mlx_metal_xp,
)
from .util.array import xp_asarray, xp_copy, xp_empty, xp_flip
from .util.sosfilt_cupy_cuda import sosfilt_cupy as _sosfilt_cupy
from .util.startup import StartupMode

if _HAS_MLX_METAL:
    import mlx.core as _mx
else:
    _mx = None  # type: ignore


class ButterworthZeroPhaseSettings(ButterworthFilterSettings):
    """
    Settings for :obj:`ButterworthZeroPhase`.

    This implements a streaming zero-phase Butterworth filter using forward-backward
    filtering. The output is delayed by `pad_length` samples to ensure the backward
    pass has sufficient future context.

    The pad_length is computed by finding where the filter's impulse response decays
    to `settle_cutoff` fraction of its peak value. This accounts for the filter's
    actual time constant rather than just its order.
    """

    # Inherits from ButterworthFilterSettings:
    # axis, coef_type, order, cuton, cutoff, wn_hz

    settle_cutoff: float = 0.01
    """
    Fraction of peak impulse response used to determine settling time.
    The pad_length is set to the number of samples until the impulse response
    decays to this fraction of its peak. Default is 0.01 (1% of peak).
    """

    max_pad_duration: float | None = None
    """
    Maximum pad duration in seconds. If set, the pad_length will be capped
    at this value times the sampling rate. Use this to limit latency for
    filters with very long impulse responses. Default is None (no limit).
    """


def compute_pad_length(settings: ButterworthZeroPhaseSettings, fs: float) -> int:
    """
    Number of samples :obj:`ButterworthZeroPhase` holds back at sampling rate ``fs``.

    The pad_length is determined by finding where the impulse response decays
    to `settle_cutoff` fraction of its peak value. This is then optionally
    capped by `max_pad_duration`.

    Each output message stops ``pad_length`` samples short of the end of the input
    received so far; those samples are emitted with the next message. A pure
    function of the settings, so a downstream stage can align to the hold-back
    before the stream starts (e.g. by shifting a bin grid by ``-pad_length / fs``).

    Args:
        settings: The zero-phase filter's settings.
        fs: Sampling frequency in Hz.

    Returns:
        Number of samples for the pad length.
    """
    # Design the filter to compute impulse response
    coefs = butter_design_fun(
        fs,
        order=settings.order,
        cuton=settings.cuton,
        cutoff=settings.cutoff,
        coef_type=settings.coef_type,
        wn_hz=settings.wn_hz,
    )
    if coefs is None:
        # Filter design failed or is disabled
        return 0

    # Generate impulse response - use a generous length initially
    # Start with scipy's heuristic as minimum, then extend if needed
    if settings.coef_type == "ba":
        min_length = 3 * (settings.order + 1)
    else:
        n_sections = (settings.order + 1) // 2
        min_length = 3 * n_sections * 2

    # Use 10x the minimum as initial impulse length, or at least 10000 samples
    # (10000 samples allows for ~333ms at 30kHz, covering most practical cases)
    impulse_length = max(min_length * 10, 10000)

    # Cap impulse length computation if max_pad_duration is set
    if settings.max_pad_duration is not None:
        max_samples = int(settings.max_pad_duration * fs)
        impulse_length = min(impulse_length, max_samples + 1)

    impulse = np.zeros(impulse_length)
    impulse[0] = 1.0

    if settings.coef_type == "ba":
        b, a = coefs
        h = scipy.signal.lfilter(b, a, impulse)
    else:
        h = scipy.signal.sosfilt(coefs, impulse)

    # Find where impulse response settles to settle_cutoff of peak
    abs_h = np.abs(h)
    peak = abs_h.max()
    if peak == 0:
        return min_length

    threshold = settings.settle_cutoff * peak
    above_threshold = np.where(abs_h > threshold)[0]

    if len(above_threshold) == 0:
        pad_length = min_length
    else:
        pad_length = above_threshold[-1] + 1

    # Ensure at least the scipy heuristic minimum
    pad_length = max(pad_length, min_length)

    # Apply max_pad_duration cap if set
    if settings.max_pad_duration is not None:
        max_samples = int(settings.max_pad_duration * fs)
        pad_length = min(pad_length, max_samples)

    return int(pad_length)


class ButterworthBackwardFilterTransformer(FilterByDesignTransformer[ButterworthFilterSettings, BACoeffs | SOSCoeffs]):
    """
    Backward (acausal) Butterworth filter with buffering.

    This transformer buffers its input and applies the filter in reverse,
    outputting only the "settled" portion where transients have decayed.
    This introduces a lag of ``pad_length`` samples.

    Intended to be used as stage 2 in a zero-phase filter pipeline, receiving
    forward-filtered data from a ButterworthFilterTransformer.

    Retention is a fixed ``pad_length``-sample carry-over rather than a ring
    buffer: each chunk is filtered together with the tail of the previous one, the
    settled portion is emitted, and the trailing ``pad_length`` raw samples are kept
    to be re-filtered with the next chunk. The data are never permuted, so the
    filter runs along whichever axis the caller laid the time dimension on -- which
    for time-last input is the contiguous one, and is also the layout the MLX Metal
    kernel wants.
    """

    # Instance attributes (initialized in _reset_state)
    _tail: typing.Any | None  # trailing pad_length input samples, in the input's layout
    _tail_offset: float  # axis offset of the first sample in _tail
    _template: AxisArray | None  # the input's layout with no data, taken at reset, to give the flushed tail its layout
    _last_attrs: dict | None  # the last input's attrs and config_id, which can change without a reset
    _last_config_id: int
    _coefs_cache: BACoeffs | SOSCoeffs | None
    _zi_tiled: typing.Any | None  # xp array in the namespace of the input data
    _sos_mx: typing.Any | None  # cached mlx.core.array of SOS coefs (SOS + MLX path)
    _pad_length: int

    def get_design_function(
        self,
    ) -> typing.Callable[[float], BACoeffs | SOSCoeffs | None]:
        return functools.partial(
            butter_design_fun,
            order=self.settings.order,
            cuton=self.settings.cuton,
            cutoff=self.settings.cutoff,
            coef_type=self.settings.coef_type,
            wn_hz=self.settings.wn_hz,
        )

    def _design_coefs(self, fs: float) -> BACoeffs | SOSCoeffs | None:
        if self.settings.startup != StartupMode.CONSTANT:
            raise ValueError(
                f"startup={self.settings.startup} is not supported by the zero-phase Butterworth filter, "
                "which already pads its backward pass; use startup=StartupMode.CONSTANT."
            )
        return super()._design_coefs(fs)

    def _compute_pad_length(self, fs: float) -> int:
        """Compute pad length for ``fs``; see :func:`compute_pad_length`."""
        return compute_pad_length(self.settings, fs)

    def _reset_segment(self, message: AxisArray) -> None:
        # Unlike the other filter-by-design stages this one has no child: its memory is the carried-over tail.
        self._tail = None

    def _reset_state(self, message: AxisArray) -> None:
        """Reset filter state when stream changes."""
        self._coefs_cache = None
        self._zi_tiled = None
        self._sos_mx = None
        self._tail = None
        self._tail_offset = 0.0
        # Compute pad_length based on the message's sampling rate
        axis = resolve_configured_stream_dim(self, message, self.settings.axis)
        # Copied empty, not viewed, so the input's buffer is not kept alive.
        self._template = replace(
            message, data=xp_copy(slice_along_axis(message.data, slice(0, 0), message.get_axis_idx(axis)))
        )
        fs = 1 / message.axes[axis].gain
        self._pad_length = self._compute_pad_length(fs)
        self.state.needs_redesign = True

    def _compute_zi_tiled(self, data, ax_idx: int, xp) -> None:
        """Compute and cache the tiled zi for the given data shape.

        Called once per stream (or after filter redesign). The result is
        broadcast-ready for multiplication by the edge sample on each chunk.
        Stored in the namespace of ``data`` (numpy or MLX).
        """
        if self.settings.coef_type == "ba":
            b, a = self._coefs_cache
            zi_base = scipy.signal.lfilter_zi(b, a)
        else:  # sos
            zi_base = scipy.signal.sosfilt_zi(self._coefs_cache)
        specs = self.settings.filter_specs()
        if specs is not None and specs[0] in ("highpass", "bandpass"):
            # The backward stage filters forward-filtered data. Behind a DC-blocking
            # filter that has no DC level, so the edge sample is a point on the
            # waveform (e.g. mid-spike), not a level to start from: edge-scaling it
            # starts a transient that outlasts a capped pad and leaks into emitted
            # samples. A zero start is the better estimate there. Decided from the
            # design, not the coefficients: ``ba`` DC gain is unreliable at high
            # order or low cutoff.
            zi_base = np.zeros_like(zi_base)

        n_tail = data.ndim - ax_idx - 1

        if self.settings.coef_type == "ba":
            zi_expand = (None,) * ax_idx + (slice(None),) + (None,) * n_tail
            n_tile = data.shape[:ax_idx] + (1,) + data.shape[ax_idx + 1 :]
        else:  # sos
            zi_expand = (slice(None),) + (None,) * ax_idx + (slice(None),) + (None,) * n_tail
            n_tile = (1,) + data.shape[:ax_idx] + (1,) + data.shape[ax_idx + 1 :]

        zi_tiled = np.tile(zi_base[zi_expand], n_tile)
        if is_cupy_array(data) and self.settings.coef_type == "sos":
            # The CUDA kernel keeps float64 state, as scipy does on numpy.
            zi_tiled = xp_asarray(xp, zi_tiled)
        elif xp is not np:
            zi_tiled = xp_asarray(xp, zi_tiled.astype(np.float32), dtype=data.dtype)
        self._zi_tiled = zi_tiled

    def _initialize_zi(self, data, ax_idx: int, xp):
        """Initialize filter state (zi) scaled by edge value (zero for a DC-blocking filter)."""
        if self._zi_tiled is None:
            self._compute_zi_tiled(data, ax_idx, xp)
        # slice [0:1] along ax_idx — portable across numpy/MLX
        first_idx = tuple(slice(0, 1) if i == ax_idx else slice(None) for i in range(data.ndim))
        first_sample = data[first_idx]
        return self._zi_tiled * first_sample

    def _filter_backward(self, data, ax_idx: int, xp):
        """Filter ``data`` backward in time, starting from steady state at its last sample."""
        # Backward filter on reversed data — stay in the input's namespace.
        data_rev = xp_flip(data, axis=ax_idx)
        backward_zi = self._initialize_zi(data_rev, ax_idx, xp)

        is_mlx = xp is not np and xp.__name__ == "mlx.core"
        use_mlx_metal = (
            self.settings.coef_type == "sos"
            and is_mlx
            and getattr(self.settings, "use_mlx_metal", True)
            and _HAS_MLX_METAL
        )

        if use_mlx_metal:
            if self._sos_mx is None:
                self._sos_mx = _mx.array(np.asarray(self._coefs_cache).astype(np.float32))
            y_bwd_rev, _ = _sosfilt_mlx_metal_xp(
                self._sos_mx,
                data_rev,
                ax_idx,
                backward_zi,
                self.settings.mlx_metal_chunk_sizes,
            )
        elif self.settings.coef_type == "ba":
            b, a = self._coefs_cache
            y_bwd_rev, _ = scipy.signal.lfilter(b, a, data_rev, axis=ax_idx, zi=backward_zi)
        elif self.settings.coef_type == "sos" and is_cupy_array(data_rev):
            y_bwd_rev, _ = _sosfilt_cupy(self._coefs_cache, data_rev, axis=ax_idx, zi=backward_zi)
            if data_rev.dtype == np.float32:
                y_bwd_rev = y_bwd_rev.astype(np.float32)  # device backends filter in the input's dtype
        else:  # sos via scipy (non-MLX, or use_mlx_metal disabled)
            y_bwd_rev, _ = scipy.signal.sosfilt(self._coefs_cache, data_rev, axis=ax_idx, zi=backward_zi)

        # Reverse back to get output in correct time order
        return xp_flip(y_bwd_rev, axis=ax_idx)

    def _process(self, message: AxisArray) -> AxisArray:
        axis = resolve_configured_stream_dim(self, message, self.settings.axis)
        ax_idx = message.get_axis_idx(axis)
        fs = 1 / message.axes[axis].gain

        # Check if we need to redesign filter
        if self._coefs_cache is None or self.state.needs_redesign:
            # The held samples were forward-filtered for the old design: emit them with it, as `flush` does.
            held = self.flush()
            # Routed through the shared design step so an unsupported min_phase raises.
            self._coefs_cache = self._design_coefs(fs)
            self._pad_length = self._compute_pad_length(fs)
            self._zi_tiled = None  # Invalidate; recomputed on next use.
            self._sos_mx = None
            self.state.needs_redesign = False
            if held is not None:
                # One output: the old tail, then whatever the new design gives for this message, which follows it.
                out = self._process(message)
                xp = np if is_numpy_array(held.data) else get_namespace(held.data)
                data = xp.concatenate([held.data, out.data], axis=ax_idx)
                return replace(out, data=data, axes={**out.axes, axis: held.axes[axis]})

        # Early exit if filter is effectively disabled
        if self._coefs_cache is None or self.settings.order <= 0 or message.data.size <= 0:
            return message

        xp = np if is_numpy_array(message.data) else get_namespace(message.data)
        self._last_attrs = message.attrs
        self._last_config_id = message.config_id

        # Prepend the carry-over from the previous chunk. Both are in the input's
        # layout, so this concatenation involves no transpose.
        if self._tail is None:
            combined = message.data
            combined_offset = message.axes[axis].offset
        else:
            combined = xp.concatenate([self._tail, message.data], axis=ax_idx)
            # Anchor on the message, not on a count carried from the segment's first one: a
            # source joins a drop shorter than its gap tolerance onto the segment, and only
            # the message's own offset says where its samples are.
            combined_offset = message.axes[axis].offset - self._tail.shape[ax_idx] * message.axes[axis].gain

        n_available = combined.shape[ax_idx]
        n_output = n_available - self._pad_length

        # If we don't have enough data yet, hold everything and return empty.
        if n_output <= 0:
            # Copy when it is still the input itself: holding a view would pin its (shared-memory) buffer.
            self._tail = xp_copy(combined) if combined is message.data else combined
            self._tail_offset = combined_offset
            new_shape = list(message.data.shape)
            new_shape[ax_idx] = 0
            empty_data = xp_empty(xp, tuple(new_shape), dtype=message.data.dtype)
            return replace(message, data=empty_data)

        y_bwd = self._filter_backward(combined, ax_idx, xp)

        # Output the settled portion (first n_output samples)
        y = slice_along_axis(y_bwd, slice(0, n_output), ax_idx)

        # Retain the trailing pad_length *input* samples to be re-filtered with the
        # next chunk. Copy rather than hold a view: `combined` may be a whole
        # file-sized chunk, and a view would keep all of it alive.
        self._tail = xp_copy(slice_along_axis(combined, slice(n_output, None), ax_idx))
        self._tail_offset = combined_offset + n_output * message.axes[axis].gain

        # The emitted samples start at the front of `combined`.
        out_axis = replace(message.axes[axis], offset=combined_offset)

        return replace(
            message,
            data=y,
            axes={**message.axes, axis: out_axis},
        )

    def flush(self, message: AxisArray | None = None) -> AxisArray | None:
        """Process ``message`` if given, then emit the ``pad_length`` samples held back.

        The held samples are backward-filtered from the last one, which is the real end
        of the stream, exactly as an offline forward-backward pass would treat them. Paired
        with the CONSTANT-start forward stage, a stream that ends with a flush matches
        ``scipy.signal.sosfiltfilt(..., padtype=None)`` on these samples to rounding error.
        """
        out = None if message is None else self(message)
        tail = getattr(self, "_tail", None)  # unset until the first message
        if tail is None:
            return out
        self._tail = None
        template = replace(self._template, attrs=self._last_attrs, config_id=self._last_config_id)
        axis = resolve_configured_stream_dim(self, template, self.settings.axis)
        ax_idx = template.get_axis_idx(axis)
        xp = np if is_numpy_array(tail) else get_namespace(tail)
        y = self._filter_backward(tail, ax_idx, xp)
        if out is not None and out.data.shape[ax_idx] > 0:
            return replace(out, data=xp.concatenate([out.data, y], axis=ax_idx))
        out_axis = replace(template.axes[axis], offset=self._tail_offset)
        return replace(template, data=y, axes={**template.axes, axis: out_axis})


class ButterworthZeroPhaseTransformer(CompositeProcessor[ButterworthZeroPhaseSettings, AxisArray, AxisArray]):
    """
    Streaming zero-phase Butterworth filter as a composite of two stages.

    Stage 1 (forward): Standard causal Butterworth filter with state
    Stage 2 (backward): Acausal Butterworth filter with buffering

    The output is delayed by ``pad_length`` samples.
    """

    @staticmethod
    def _initialize_processors(
        settings: ButterworthZeroPhaseSettings,
    ) -> dict[str, typing.Any]:
        # Both stages use the same filter design settings
        return {
            "forward": ButterworthFilterTransformer(settings),
            "backward": ButterworthBackwardFilterTransformer(settings),
        }

    @classmethod
    def get_message_type(cls, dir: str) -> type[AxisArray]:
        if dir in ("in", "out"):
            return AxisArray
        raise ValueError(f"Invalid direction: {dir}. Must be 'in' or 'out'.")


class ButterworthZeroPhase(
    BaseTransformerUnit[ButterworthZeroPhaseSettings, AxisArray, AxisArray, ButterworthZeroPhaseTransformer]
):
    SETTINGS = ButterworthZeroPhaseSettings
