"""Time-frequency spectrogram via windowed short-time Fourier transform."""

import typing
from typing import Generator

import ezmsg.core as ez
from ezmsg.baseproc import (
    BaseStatefulProcessor,
    BaseTransformerUnit,
    CompositeProcessor,
)
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.modify import ModifyAxisSettings, ModifyAxisTransformer

from .spectrum import (
    SpectralOutput,
    SpectralTransform,
    SpectrumTransformer,
    WindowFunction,
)
from .util.message import is_empty_along
from .util.profile import profile_subpub
from .window import Anchor, WindowTransformer


class SpectrogramSettings(ez.Settings):
    """
    Settings for :obj:`SpectrogramTransformer`.
    """

    window_dur: float | None = None
    """window duration in seconds."""

    window_shift: float | None = None
    """"window step in seconds. If None, window_shift == window_dur"""

    window_anchor: str | Anchor = Anchor.BEGINNING
    """See :obj:`WindowTransformer`"""

    window: str | WindowFunction = WindowFunction.HAMMING
    """The :obj:`WindowFunction` to apply to the data slice prior to calculating the spectrum."""

    transform: str | SpectralTransform = SpectralTransform.REL_DB
    """The :obj:`SpectralTransform` to apply to the spectral magnitude."""

    output: str | SpectralOutput = SpectralOutput.POSITIVE
    """The :obj:`SpectralOutput` format."""

    nfft: int | None = None
    """FFT length; if None, uses the window length (or next fast length when ``fast_fft=True``)."""

    fast_fft: bool = False
    """When ``nfft`` is ``None``, pad each FFT up to :func:`scipy.fft.next_fast_len`."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "window", WindowFunction.coerce(self.window))
        object.__setattr__(self, "transform", SpectralTransform.coerce(self.transform))
        object.__setattr__(self, "output", SpectralOutput.coerce(self.output))


class SpectrogramTransformer(CompositeProcessor[SpectrogramSettings, AxisArray, AxisArray]):
    @staticmethod
    def _initialize_processors(
        settings: SpectrogramSettings,
    ) -> dict[str, BaseStatefulProcessor | Generator[AxisArray, AxisArray, None]]:
        return {
            "windowing": WindowTransformer(
                newaxis="win",
                window_dur=settings.window_dur,
                window_shift=settings.window_shift,
                zero_pad_until="shift" if settings.window_shift is not None else "input",
                anchor=settings.window_anchor,
            ),
            "spectrum": SpectrumTransformer(
                axis="time",
                window=settings.window,
                transform=settings.transform,
                output=settings.output,
                nfft=settings.nfft,
                fast_fft=settings.fast_fft,
            ),
            "modify_axis": ModifyAxisTransformer(settings=ModifyAxisSettings(name_map={"win": "time"})),
        }


class Spectrogram(BaseTransformerUnit[SpectrogramSettings, AxisArray, AxisArray, SpectrogramTransformer]):
    SETTINGS = SpectrogramSettings
    INPUT_SIGNAL = ez.InputStream(AxisArray)
    OUTPUT_SIGNAL = ez.OutputStream(AxisArray)

    @ez.subscriber(INPUT_SIGNAL)
    @ez.publisher(OUTPUT_SIGNAL)
    @profile_subpub(trace_oldest=False)
    async def on_signal(self, message: AxisArray) -> typing.AsyncGenerator:
        segment = getattr(message, "segment", None)
        config_id = getattr(message, "config_id", 0)
        new_segment = self._segment is not BaseTransformerUnit._segment and (
            segment != self._segment or config_id != self._config_id
        )
        if segment != self._segment or config_id != self._config_id:
            if self._segment is not BaseTransformerUnit._segment:
                tail = await self.processor.aflush()
                if tail is not None and not is_empty_along(tail, ("time",)):
                    yield self.OUTPUT_SIGNAL, tail
            self._segment = segment
            self._config_id = config_id
        result = await self.processor.__acall__(message)
        # Suppress empty-time batches between window steps (mirroring Window.on_signal),
        # while still letting a new-segment marker propagate downstream.
        if result is not None and (new_segment or not is_empty_along(result, ("time",))):
            yield self.OUTPUT_SIGNAL, result


def spectrogram(
    window_dur: float | None = None,
    window_shift: float | None = None,
    window_anchor: str | Anchor = Anchor.BEGINNING,
    window: str | WindowFunction = WindowFunction.HAMMING,
    transform: str | SpectralTransform = SpectralTransform.REL_DB,
    output: str | SpectralOutput = SpectralOutput.POSITIVE,
    nfft: int | None = None,
    fast_fft: bool = False,
) -> SpectrogramTransformer:
    return SpectrogramTransformer(
        SpectrogramSettings(
            window_dur=window_dur,
            window_shift=window_shift,
            window_anchor=window_anchor,
            window=window,
            transform=transform,
            output=output,
            nfft=nfft,
            fast_fft=fast_fft,
        )
    )
