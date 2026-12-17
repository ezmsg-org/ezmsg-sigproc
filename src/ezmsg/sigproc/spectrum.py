"""FFT-based power spectrum estimation with configurable window functions."""

import enum
import math
import typing
from functools import partial

import ezmsg.core as ez
import numpy as np
import scipy.fft as sp_fft
from array_api_compat import get_namespace
from ezmsg.baseproc import (
    BaseStatefulTransformer,
    BaseTransformerUnit,
    processor_state,
    resolve_transform_dim,
)
from ezmsg.util.messages.axisarray import (
    AxisArray,
    replace,
    slice_along_axis,
)

from .util.array import is_complex_dtype
from .util.segment import ConfigChain


class OptionsEnum(enum.Enum):
    @classmethod
    def options(cls):
        return list(map(lambda c: c.value, cls))

    @classmethod
    def coerce(cls, value: typing.Any):
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value)
            except ValueError:
                key = value.upper()
                if key in cls.__members__:
                    return cls[key]
        raise ValueError(f"Invalid {cls.__name__}: {value!r}. Valid options: {cls.options()}")


class WindowFunction(OptionsEnum):
    """Windowing function prior to calculating spectrum."""

    NONE = "None (Rectangular)"
    """None."""

    HAMMING = "Hamming"
    """:obj:`numpy.hamming`"""

    HANNING = "Hanning"
    """:obj:`numpy.hanning`"""

    BARTLETT = "Bartlett"
    """:obj:`numpy.bartlett`"""

    BLACKMAN = "Blackman"
    """:obj:`numpy.blackman`"""


WINDOWS = {
    WindowFunction.NONE: np.ones,
    WindowFunction.HAMMING: np.hamming,
    WindowFunction.HANNING: np.hanning,
    WindowFunction.BARTLETT: np.bartlett,
    WindowFunction.BLACKMAN: np.blackman,
}


class SpectralTransform(OptionsEnum):
    """Additional transformation functions to apply to the spectral result."""

    RAW_COMPLEX = "Complex FFT Output"
    REAL = "Real Component of FFT"
    IMAG = "Imaginary Component of FFT"
    REL_POWER = "Relative Power"
    """Power spectral density in units**2/Hz, scaled as ``scipy.signal.periodogram(scaling="density")``."""
    REL_DB = "Log Power (Relative dB)"
    """``10 * log10`` of the :attr:`REL_POWER` density, i.e. dB re 1 unit**2/Hz."""
    POWER = "Power Spectrum"
    """Power spectrum in units**2, scaled as ``scipy.signal.periodogram(scaling="spectrum")``."""
    POWER_DB = "Log Power Spectrum (dB)"
    """``10 * log10`` of :attr:`POWER`, i.e. dB re 1 unit**2."""
    ASD = "Amplitude Spectral Density"
    """Square root of :attr:`REL_POWER` density, in units/sqrt(Hz)."""


_DENSITY_TRANSFORMS = frozenset({SpectralTransform.REL_POWER, SpectralTransform.REL_DB, SpectralTransform.ASD})
_SPECTRUM_TRANSFORMS = frozenset({SpectralTransform.POWER, SpectralTransform.POWER_DB})
_POWER_TRANSFORMS = _DENSITY_TRANSFORMS | _SPECTRUM_TRANSFORMS
_DB_TRANSFORMS = frozenset({SpectralTransform.REL_DB, SpectralTransform.POWER_DB})

# Floor power before log10 so silent/zero channels yield finite dB instead of -inf.
_LOG_POWER_FLOOR = float(np.finfo(np.float32).tiny)


def _output_unit(transform: SpectralTransform, in_unit: str | None) -> str | None:
    """Derive the output amplitude unit string for *transform* from the input unit."""
    u = (in_unit or "").strip()
    if transform == SpectralTransform.REL_DB:
        return f"dB ({u}²/Hz)" if u else "dB"
    if transform == SpectralTransform.REL_POWER:
        return f"{u}²/Hz" if u else "1/Hz"
    if transform == SpectralTransform.POWER_DB:
        return f"dB ({u}²)" if u else "dB"
    if transform == SpectralTransform.POWER:
        return f"{u}²" if u else None
    if transform == SpectralTransform.ASD:
        return f"{u}/√Hz" if u else "1/√Hz"
    return in_unit


class SpectralOutput(OptionsEnum):
    """The expected spectral contents."""

    FULL = "Full Spectrum"
    POSITIVE = "Positive Frequencies"
    NEGATIVE = "Negative Frequencies"


class SpectrumSettings(ez.Settings):
    """
    Settings for :obj:`Spectrum.
    See :obj:`spectrum` for a description of the parameters.
    """

    axis: str | None = None
    """
    The name of the axis on which to calculate the spectrum.
      Note: The axis must have an .axes entry of type LinearAxis, not CoordinateAxis.

      Defaults to the innermost non-stream dimension carrying a LinearAxis, else
      the stream dimension itself -- ``"time"`` for both a raw ``(time, ch)``
      stream and a windowed ``(win, time, ch)`` one, where each window's
      spectrum is taken over ``time`` while ``win`` is what accumulates.
    """

    # n: int | None = None # n parameter for fft

    out_axis: str | None = "freq"
    """The name of the new axis. Defaults to "freq". If none; don't change dim name"""

    window: str | WindowFunction = WindowFunction.HAMMING
    """The :obj:`WindowFunction` to apply to the data slice prior to calculating the spectrum."""

    transform: str | SpectralTransform = SpectralTransform.REL_DB
    """The :obj:`SpectralTransform` to apply to the spectral magnitude."""

    output: str | SpectralOutput = SpectralOutput.POSITIVE
    """The :obj:`SpectralOutput` format.

    For real input, ``POSITIVE`` power is a one-sided density: every bin but DC (and Nyquist, for
    even ``nfft``) is doubled to include its negative-frequency twin, as scipy and MNE do, so the
    density integrates to the signal's power. Complex input and other outputs are two-sided."""

    norm: str | None = "forward"
    """
    FFT normalization mode for the ``RAW_COMPLEX``, ``REAL`` and ``IMAG`` transforms. Use "backward"
      (equivalent to None) to not scale the spectrum, which is useful when the spectra will be manipulated
      and possibly inverse-transformed. See numpy.fft.fft for details.
      Ignored by the power transforms, which are always scaled as density or power spectrum.
    """

    do_fftshift: bool = True
    """
    Whether to apply fftshift to the output. Default is True.
      This value is ignored unless output is SpectralOutput.FULL.
    """

    nfft: int | None = None
    """
    The number of points to use for the FFT. If None, the length of the input data is used
    (or ``scipy.fft.next_fast_len`` when :attr:`fast_fft` is True).
    If smaller than the input, only the first ``nfft`` samples are windowed and transformed;
    if larger, the windowed input is zero-padded.
    """

    fast_fft: bool = False
    """When ``nfft`` is ``None``, pad the FFT length up to :func:`scipy.fft.next_fast_len`
    for the transformed axis length."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "window", WindowFunction.coerce(self.window))
        object.__setattr__(self, "transform", SpectralTransform.coerce(self.transform))
        object.__setattr__(self, "output", SpectralOutput.coerce(self.output))


@processor_state
class SpectrumState:
    f_sl: slice | None = None
    # I would prefer `slice(None)` as f_sl default but this fails because it is mutable.
    freq_axis: AxisArray.LinearAxis | None = None
    n_out_bins: int = 0
    fftfun: typing.Callable | None = None
    fftshift: typing.Callable | None = None
    f_transform: typing.Callable | None = None
    new_dims: list[str] | None = None
    window: typing.Any = None
    targ_len: int = 0
    """Length of the transformed axis the state was built for."""
    configs: ConfigChain | None = None
    """Derives the output's config_id from the input's and the new dims, frequency axis and complex output:
    see :class:`~ezmsg.sigproc.util.segment.ConfigChain`."""


class SpectrumTransformer(BaseStatefulTransformer[SpectrumSettings, AxisArray, AxisArray, SpectrumState]):
    def _reset_segment(self, message: AxisArray) -> None:
        # No memory between samples: the state depends only on the config.
        pass

    def _reset_state(self, message: AxisArray) -> None:
        axis = self.settings.axis or resolve_transform_dim(message, self.STREAMING_DIMS)
        ax_idx = message.get_axis_idx(axis)
        ax_info = message.axes[axis]
        targ_len = message.data.shape[ax_idx]
        if targ_len == 0:
            # Nothing to size the FFT by; the next message with samples builds the state.
            self.state.targ_len = 0
            return
        b_complex = is_complex_dtype(message.data.dtype)
        if self.settings.nfft is not None:
            nfft = self.settings.nfft
        elif self.settings.fast_fft:
            nfft = int(sp_fft.next_fast_len(targ_len, real=not b_complex))
        else:
            nfft = targ_len
        xp = get_namespace(message.data)

        # Pre-calculate windowing (always compute with numpy, then convert to backend)
        # The FFT keeps only the first nfft samples, so size the window (and its power) to those.
        window_np = WINDOWS[self.settings.window](min(targ_len, nfft))
        shape = [1] * ax_idx + [len(window_np)] + [1] * (message.data.ndim - 1 - ax_idx)
        window = xp.asarray(window_np).reshape(shape)
        b_power = self.settings.transform in _POWER_TRANSFORMS
        if b_power:
            if self.settings.transform in _SPECTRUM_TRANSFORMS:
                # Power spectrum, as scipy.signal.periodogram(scaling="spectrum"): |FFT(x * w)|**2 / (sum(w)**2).
                scale = float(xp.sum(window)) ** 2.0
            else:
                # Density, as scipy.signal.periodogram(scaling="density"): |FFT(x * w)|**2 / (fs * sum(w**2)).
                scale = float(xp.sum(window**2.0)) / ax_info.gain

        if self.settings.window != WindowFunction.NONE:
            self.state.window = window
        else:
            self.state.window = None

        # Build FFT closure with manual norm fallback for backends that don't support norm=
        norm = None if b_power else self.settings.norm
        if norm == "forward":
            norm_factor = 1.0 / nfft
        elif norm == "ortho":
            norm_factor = 1.0 / math.sqrt(nfft)
        else:
            norm_factor = None  # backward / None — no scaling

        def _make_fft_closure(raw_fft):
            """Build a closure that calls *raw_fft* and applies norm manually if needed."""

            def fftfun(x):
                try:
                    return raw_fft(x, n=nfft, axis=ax_idx, norm=norm)
                except TypeError:
                    result = raw_fft(x, n=nfft, axis=ax_idx)
                    if norm_factor is not None:
                        result = result * norm_factor
                    return result

            return fftfun

        # Pre-calculate frequencies and select our fft function.
        self.state.f_sl = slice(None)
        self.state.fftshift = None
        if (not b_complex) and self.settings.output == SpectralOutput.POSITIVE:
            # If input is not complex and desired output is SpectralOutput.POSITIVE, we can save some computation
            #  by using rfft and rfftfreq.
            self.state.fftfun = _make_fft_closure(xp.fft.rfft)
            freqs = np.fft.rfftfreq(nfft, d=ax_info.gain)
            if b_power:
                # One-sided density/spectrum: each bin but DC (and Nyquist, for even nfft) carries its negative twin.
                fold = np.full(len(freqs), 2.0)
                fold[0] = 1.0
                if nfft % 2 == 0:
                    fold[-1] = 1.0
                bins_shape = [1] * ax_idx + [len(freqs)] + [1] * (message.data.ndim - 1 - ax_idx)
                scale = xp.asarray(scale / fold).reshape(bins_shape)
        else:
            self.state.fftfun = _make_fft_closure(xp.fft.fft)
            freqs = np.fft.fftfreq(nfft, d=ax_info.gain)
            if self.settings.output == SpectralOutput.POSITIVE:
                self.state.f_sl = slice(None, nfft // 2 + 1)
            elif self.settings.output == SpectralOutput.NEGATIVE:
                freqs = np.fft.fftshift(freqs, axes=-1)
                self.state.f_sl = slice(None, nfft // 2 + 1)
            elif self.settings.do_fftshift and self.settings.output == SpectralOutput.FULL:
                freqs = np.fft.fftshift(freqs, axes=-1)
            freqs = freqs[self.state.f_sl]

        # Store fftshift closure if shifting is needed (use tuple for axes — MLX requirement)
        if (
            self.settings.do_fftshift and self.settings.output == SpectralOutput.FULL
        ) or self.settings.output == SpectralOutput.NEGATIVE:
            self.state.fftshift = partial(xp.fft.fftshift, axes=(ax_idx,))

        freqs = freqs.tolist()  # To please type checking
        self.state.n_out_bins = len(freqs)
        self.state.freq_axis = AxisArray.LinearAxis(unit="Hz", gain=1.0 / (ax_info.gain * nfft), offset=freqs[0])
        self.state.new_dims = (
            message.dims[:ax_idx]
            + [
                self.settings.out_axis or axis,
            ]
            + message.dims[ax_idx + 1 :]
        )
        self.state.targ_len = targ_len
        fax = self.state.freq_axis
        complex_out = self.settings.transform == SpectralTransform.RAW_COMPLEX
        self.state.configs = ConfigChain(tuple(self.state.new_dims), fax.gain, fax.offset, len(freqs), complex_out)

        def f_transform(x):
            return x

        if self.settings.transform != SpectralTransform.RAW_COMPLEX:
            if self.settings.transform == SpectralTransform.REAL:

                def f_transform(x):
                    return x.real
            elif self.settings.transform == SpectralTransform.IMAG:

                def f_transform(x):
                    return x.imag
            else:

                def f1(x):
                    return (xp.abs(x) ** 2.0) / scale

                if self.settings.transform in _DB_TRANSFORMS:

                    def f_transform(x):
                        return 10 * xp.log10(xp.maximum(f1(x), _LOG_POWER_FLOOR))
                elif self.settings.transform == SpectralTransform.ASD:

                    def f_transform(x):
                        return xp.sqrt(f1(x))
                else:
                    f_transform = f1
        self.state.f_transform = f_transform

    def _process(self, message: AxisArray) -> AxisArray:
        axis = self.settings.axis or resolve_transform_dim(message, self.STREAMING_DIMS)
        ax_idx = message.get_axis_idx(axis)
        # The transformed axis is consumed: `time` becomes `freq`. If that was
        # the dimension successive messages appended along, the output has none
        # -- each message is one spectrum, and they stack rather than
        # concatenate. Windowed input keeps its `win` dimension and so keeps
        # appending along it.
        out_stream_dim = None if message.stream_dim == axis else message.stream_dim
        if message.data.shape[ax_idx] == 0:
            # No samples, no spectrum: the output is empty too, with no frequency bins, and the state is left alone.
            out_axis = self.settings.out_axis or axis
            dims = message.dims[:ax_idx] + [out_axis] + message.dims[ax_idx + 1 :]
            axes = {k: v for k, v in message.axes.items() if k not in [self.settings.out_axis, axis]}
            fax = AxisArray.LinearAxis(unit="Hz")
            complex_out = self.settings.transform == SpectralTransform.RAW_COMPLEX
            configs = ConfigChain(tuple(dims), fax.gain, fax.offset, 0, complex_out)
            return replace(
                message,
                dims=dims,
                axes={**axes, out_axis: fax},
                stream_dim=out_stream_dim,
                config_id=configs.update(message.config_id),
            )
        if message.data.shape[ax_idx] != self.state.targ_len:
            # The FFT is sized by this length, which config_id and the default layout hash both leave out
            # when it is the stream dimension, as it usually is.
            self._reset_state(message)

        new_axes = {k: v for k, v in message.axes.items() if k not in [self.settings.out_axis, axis]}
        new_axes[self.settings.out_axis or axis] = self.state.freq_axis

        if message.data.size == 0:
            xp = get_namespace(message.data)
            out_shape = message.data.shape[:ax_idx] + (self.state.n_out_bins,) + message.data.shape[ax_idx + 1 :]
            out_dtype = (
                np.result_type(message.data.dtype, np.complex64)
                if self.settings.transform == SpectralTransform.RAW_COMPLEX
                else message.data.dtype
            )
            spec = xp.zeros(out_shape, dtype=out_dtype)
        else:
            if self.state.window is not None:
                n_win = self.state.window.shape[ax_idx]
                win_dat = slice_along_axis(message.data, slice(None, n_win), ax_idx) * self.state.window
            else:
                win_dat = message.data
            spec = self.state.fftfun(win_dat)
            if self.state.fftshift is not None:
                spec = self.state.fftshift(spec)
            spec = self.state.f_transform(spec)
            spec = slice_along_axis(spec, self.state.f_sl, ax_idx)

        new_attrs = message.attrs
        in_unit = message.attrs.get("unit") if message.attrs else None
        out_unit = _output_unit(self.settings.transform, in_unit)
        if out_unit != in_unit and (out_unit is not None or (message.attrs and "unit" in message.attrs)):
            new_attrs = dict(message.attrs or {})
            if out_unit is None:
                new_attrs.pop("unit", None)
            else:
                new_attrs["unit"] = out_unit

        msg_out = replace(
            message,
            data=spec,
            dims=self.state.new_dims,
            axes=new_axes,
            attrs=new_attrs,
            stream_dim=out_stream_dim,
            config_id=self.state.configs.update(message.config_id),
        )
        return msg_out


class Spectrum(BaseTransformerUnit[SpectrumSettings, AxisArray, AxisArray, SpectrumTransformer]):
    SETTINGS = SpectrumSettings


def spectrum(
    axis: str | None = None,
    out_axis: str | None = "freq",
    window: str | WindowFunction = WindowFunction.HANNING,
    transform: str | SpectralTransform = SpectralTransform.REL_DB,
    output: str | SpectralOutput = SpectralOutput.POSITIVE,
    norm: str | None = "forward",
    do_fftshift: bool = True,
    nfft: int | None = None,
    fast_fft: bool = False,
) -> SpectrumTransformer:
    """
    Calculate a spectrum on a data slice.

    Returns:
        A :obj:`SpectrumTransformer` object that expects an :obj:`AxisArray` via `.(axis_array)` (__call__)
        containing continuous data and returns an :obj:`AxisArray` with data of spectral magnitudes or powers.
    """
    return SpectrumTransformer(
        SpectrumSettings(
            axis=axis,
            out_axis=out_axis,
            window=window,
            transform=transform,
            output=output,
            norm=norm,
            do_fftshift=do_fftshift,
            nfft=nfft,
            fast_fft=fast_fft,
        )
    )
