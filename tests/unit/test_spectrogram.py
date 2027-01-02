import asyncio
import copy

import numpy as np
from ezmsg.util.messages.axisarray import AxisArray

from ezmsg.sigproc.spectrogram import SpectrogramTransformer
from ezmsg.sigproc.spectrum import SpectralOutput, SpectralTransform, WindowFunction
from tests.helpers.util import (
    assert_messages_equal,
    create_messages_with_periodic_signal,
)


def _debug_plot(ax_arr: AxisArray, sin_params: list[dict[str, float]] = None):
    import matplotlib.pyplot as plt

    t_ix = ax_arr.get_axis_idx("time")
    t_vec = ax_arr.axes["time"].offset + np.arange(ax_arr.data.shape[t_ix] * ax_arr.axes["time"].gain)
    t_vec -= ax_arr.axes["time"].gain / 2
    f_ix = ax_arr.get_axis_idx("freq")
    f_vec = ax_arr.axes["freq"].offset + np.arange(ax_arr.data.shape[f_ix] * ax_arr.axes["freq"].gain)
    f_vec -= ax_arr.axes["freq"].gain / 2
    plt.imshow(
        ax_arr.data[..., 0].T,
        origin="lower",
        aspect="auto",
        extent=(t_vec[0], t_vec[-1], f_vec[0], f_vec[-1]),
    )
    plt.xlabel("Time")
    plt.ylabel("Frequency")

    if sin_params is not None:
        for s_p in sin_params:
            xx = (
                s_p.get("offset", 0.0) + t_vec[0],
                s_p.get("offset", 0.0) + t_vec[0] + s_p["dur"],
            )
            yy = (s_p["f"], s_p["f"])
            plt.plot(xx, yy, linestyle="--", color="r", linewidth=1.0)


def test_spectrogram():
    win_dur = 1.0
    win_step_dur = 0.5
    fs = 1000.0
    seg_dur = 5.0
    sin_params = [
        {"f": 10.0, "dur": seg_dur, "offset": 0.0},
        {"f": 20.0, "dur": seg_dur, "offset": 0.0},
        {"f": 70.0, "dur": seg_dur, "offset": 0.0},
        {"f": 14.0, "dur": seg_dur, "offset": seg_dur},
        {"f": 35.0, "dur": seg_dur, "offset": seg_dur},
        {"f": 300.0, "dur": seg_dur, "offset": seg_dur},
    ]
    messages = create_messages_with_periodic_signal(
        sin_params=sin_params,
        fs=fs,
        msg_dur=0.4,
        win_step_dur=None,  # The spectrogram will do the windowing
    )
    backup = [copy.deepcopy(_) for _ in messages]

    proc = SpectrogramTransformer(
        window_dur=win_dur,
        window_shift=win_step_dur,
        window=WindowFunction.HANNING,
        transform=SpectralTransform.REL_DB,
        output=SpectralOutput.POSITIVE,
    )

    results = [proc(msg) for msg in messages]
    results = [_ for _ in results if _.data.size]  # Drop empty messages

    assert_messages_equal(messages, backup)

    # Check that the windows span the expected times.
    expected_t_span = 2 * seg_dur
    data_t_span = (results[-1].axes["time"].offset + win_step_dur) - results[0].axes["time"].offset
    assert np.abs(expected_t_span - data_t_span) < 1e-9
    all_deltas = np.diff([_.axes["time"].offset for _ in results])
    assert np.allclose(all_deltas, win_step_dur + np.zeros((len(results) - 1)))

    # result = AxisArray.concatenate(*results, dim="time")
    # TODO: Check spectral peaks change over time. _debug_plot is useful if not automatic.
    # _debug_plot(result, sin_params=sin_params)


def test_spectrogram_update_settings_preserves_same_type_children():
    """Composite.update_settings should delegate to matching children via their own update_settings."""
    from ezmsg.sigproc.spectrogram import SpectrogramSettings

    messages = create_messages_with_periodic_signal(
        sin_params=[{"f": 10.0, "dur": 1.0, "offset": 0.0}],
        fs=1000.0,
        msg_dur=0.4,
        win_step_dur=None,
    )

    proc = SpectrogramTransformer(
        window_dur=0.5,
        window_shift=0.25,
        window=WindowFunction.HANNING,
        transform=SpectralTransform.REL_DB,
        output=SpectralOutput.POSITIVE,
    )
    # Warm up to populate child state.
    for msg in messages:
        _ = proc(msg)

    windowing_before = proc._procs["windowing"]
    spectrum_before = proc._procs["spectrum"]

    # Change fields that still yield same-type children; instances must survive.
    proc.update_settings(
        SpectrogramSettings(
            window_dur=0.5,
            window_shift=0.25,
            window=WindowFunction.HAMMING,
            transform=SpectralTransform.REL_DB,
            output=SpectralOutput.POSITIVE,
        )
    )
    assert proc._procs["windowing"] is windowing_before
    assert proc._procs["spectrum"] is spectrum_before
    # Pipeline still runnable after the update.
    for msg in messages:
        _ = proc(msg)


def test_spectrogram_fast_fft_and_string_coercion():
    """SpectrogramSettings accepts string enum values and forwards fast_fft."""
    import scipy.fft as sp_fft

    from ezmsg.sigproc.spectrogram import SpectrogramSettings

    settings = SpectrogramSettings(
        window_dur=0.1009,  # 1009 samples @ 10 kHz (prime)
        window_shift=0.05,
        window="Hanning",
        transform="power_db",
        output="positive",
        fast_fft=True,
    )
    assert settings.window == WindowFunction.HANNING
    assert settings.transform == SpectralTransform.POWER_DB
    assert settings.output == SpectralOutput.POSITIVE

    proc = SpectrogramTransformer(settings)
    fs = 10000.0
    msg = AxisArray(
        np.random.default_rng(0).standard_normal((1200, 2)).astype(np.float32),
        dims=["time", "ch"],
        axes={"time": AxisArray.TimeAxis(fs=fs)},
        stream_dim="time",
        attrs={"unit": "uV"},
    )
    out = proc(msg)
    expected_nfft = sp_fft.next_fast_len(int(settings.window_dur * fs), real=True)
    assert out.data.shape[1] == expected_nfft // 2 + 1
    assert out.attrs["unit"] == "dB (uV²)"


def test_spectrogram_unit_suppresses_empty_windows():
    """Spectrogram unit suppresses zero-window intermediate chunks instead of spamming downstream."""
    import ezmsg.core as ez

    from ezmsg.sigproc.spectrogram import Spectrogram, SpectrogramSettings

    received: list[AxisArray] = []
    fs = 1000.0

    class _Src(ez.Unit):
        OUTPUT = ez.OutputStream(AxisArray)

        @ez.publisher(OUTPUT)
        async def run(self):
            for i in range(10):
                yield (
                    self.OUTPUT,
                    AxisArray(
                        np.zeros((25, 2), dtype=np.float32),
                        dims=["time", "ch"],
                        axes={"time": AxisArray.TimeAxis(fs=fs, offset=i * 0.025)},
                        stream_dim="time",
                    ),
                )
            # Terminating cancels whatever is still being processed, so wait for the output first.
            for _ in range(500):
                if len(received) >= 2:
                    break
                await asyncio.sleep(0.01)
            raise ez.NormalTermination

    class _Sink(ez.Unit):
        INPUT = ez.InputStream(AxisArray)

        @ez.subscriber(INPUT)
        async def on_msg(self, msg: AxisArray):
            received.append(msg)

    src = _Src()
    spec = Spectrogram(
        SpectrogramSettings(
            window_dur=0.2,
            window_shift=0.1,
            window="hanning",
            transform="rel_db",
            fast_fft=True,
        )
    )
    sink = _Sink()
    ez.run(
        components={"SRC": src, "SPEC": spec, "SINK": sink},
        connections=((src.OUTPUT, spec.INPUT_SIGNAL), (spec.OUTPUT_SIGNAL, sink.INPUT)),
    )
    # 10 chunks of 25ms = 250ms total; with window_shift=100ms, only 2 chunks yield windows (no empty spam).
    assert len(received) == 2
    assert all(m.data.shape[0] > 0 for m in received)
