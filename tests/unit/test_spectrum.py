import copy

import numpy as np
import pytest
import scipy.fft as sp_fft
import scipy.signal as sps
from ezmsg.util.messages.axisarray import AxisArray, slice_along_axis

from ezmsg.sigproc.spectrum import (
    SpectralOutput,
    SpectralTransform,
    SpectrumSettings,
    SpectrumTransformer,
    WindowFunction,
)
from tests.helpers.empty_time import FS, N_CH
from tests.helpers.util import (
    assert_messages_equal,
    create_messages_with_periodic_signal,
    requires_mlx,
)


def _debug_plot_welch(raw: AxisArray, result: AxisArray, welch_db: bool = True):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1)

    t_ax = raw.axes["time"]
    t_vec = t_ax.value(np.arange(raw.data.shape[raw.get_axis_idx("time")]))
    ch0_raw = raw.data[..., :, 0]
    if ch0_raw.ndim > 1:
        # For multi-win inputs
        ch0_raw = ch0_raw[0]
    ax[0].plot(t_vec, ch0_raw)
    ax[0].set_xlabel("Time (s)")

    f_ax = result.axes["freq"]
    f_vec = f_ax.value(np.arange(result.data.shape[result.get_axis_idx("freq")]))
    ch0_spec = result.data[..., :, 0]
    if ch0_spec.ndim > 1:
        ch0_spec = ch0_spec[0]
    ax[1].plot(f_vec, ch0_spec, label="calculated", linewidth=2.0)
    ax[1].set_xlabel("Frequency (Hz)")

    f, Pxx = sps.welch(ch0_raw, fs=1 / raw.axes["time"].gain, window="hamming", nperseg=len(ch0_raw))
    if welch_db:
        Pxx = 10 * np.log10(Pxx)
    ax[1].plot(f, Pxx, label="welch", color="tab:orange", linestyle="--")
    ax[1].set_ylabel("dB" if welch_db else "V**2/Hz")
    ax[1].legend()

    plt.tight_layout()
    plt.show()


@pytest.mark.parametrize("window", [WindowFunction.HANNING, WindowFunction.HAMMING])
@pytest.mark.parametrize("transform", [SpectralTransform.REL_DB, SpectralTransform.REL_POWER])
@pytest.mark.parametrize("output", [SpectralOutput.POSITIVE, SpectralOutput.NEGATIVE, SpectralOutput.FULL])
def test_spectrum_gen_multiwin(window: WindowFunction, transform: SpectralTransform, output: SpectralOutput):
    win_dur = 1.0
    win_step_dur = 0.5
    fs = 1000.0
    sin_params = [
        {"a": 1.0, "f": 10.0, "p": 0.0, "dur": 20.0},
        {"a": 0.5, "f": 20.0, "p": np.pi / 7, "dur": 20.0},
        {"a": 0.2, "f": 200.0, "p": np.pi / 11, "dur": 20.0},
    ]
    win_len = int(win_dur * fs)

    messages = create_messages_with_periodic_signal(
        sin_params=sin_params, fs=fs, msg_dur=win_dur, win_step_dur=win_step_dur
    )
    input_multiwin = AxisArray.concatenate(*messages, dim="win")
    input_multiwin.axes["win"] = AxisArray.TimeAxis(offset=0, fs=1 / win_step_dur)

    proc = SpectrumTransformer(SpectrumSettings(axis="time", window=window, transform=transform, output=output))
    result = proc(input_multiwin)
    # _debug_plot_welch(input_multiwin, result, welch_db=True)
    assert isinstance(result, AxisArray)
    assert "time" not in result.dims
    assert "time" not in result.axes
    assert "ch" in result.dims
    assert "win" in result.dims
    assert "ch" in result.axes  # We will not check anything else about axes["ch"].
    assert "freq" in result.axes
    assert result.axes["freq"].gain == 1 / win_dur
    assert "freq" in result.dims
    fax_ix = result.get_axis_idx("freq")
    f_len = win_len if output == SpectralOutput.FULL else (win_len // 2 + 1 - (win_len % 2))
    assert result.data.shape[fax_ix] == f_len
    f_vec = result.axes["freq"].value(np.arange(f_len))
    if output == SpectralOutput.NEGATIVE:
        f_vec = np.abs(f_vec)
    for s_p in sin_params:
        f_ix = np.argmin(np.abs(f_vec - s_p["f"]))
        peak_inds = np.argmax(
            slice_along_axis(result.data, slice(f_ix - 3, f_ix + 3), axis=fax_ix),
            axis=fax_ix,
        )
        assert np.all(peak_inds == 3)


@pytest.mark.parametrize("window", [WindowFunction.HANNING, WindowFunction.HAMMING])
@pytest.mark.parametrize("transform", [SpectralTransform.REL_DB, SpectralTransform.REL_POWER])
@pytest.mark.parametrize("output", [SpectralOutput.POSITIVE, SpectralOutput.NEGATIVE, SpectralOutput.FULL])
def test_spectrum_gen(window: WindowFunction, transform: SpectralTransform, output: SpectralOutput):
    win_dur = 1.0
    win_step_dur = 0.5
    fs = 1000.0
    sin_params = [
        {"a": 1.0, "f": 10.0, "p": 0.0, "dur": 20.0},
        {"a": 0.5, "f": 20.0, "p": np.pi / 7, "dur": 20.0},
        {"a": 0.2, "f": 200.0, "p": np.pi / 11, "dur": 20.0},
    ]
    messages = create_messages_with_periodic_signal(
        sin_params=sin_params, fs=fs, msg_dur=win_dur, win_step_dur=win_step_dur
    )
    backup = [copy.deepcopy(_) for _ in messages]

    proc = SpectrumTransformer(SpectrumSettings(axis="time", window=window, transform=transform, output=output))
    results = [proc(msg) for msg in messages]

    assert_messages_equal(messages, backup)

    assert "freq" in results[0].dims
    assert "ch" in results[0].dims
    assert "win" not in results[0].dims
    # _debug_plot_welch(messages[0], results[0], welch_db=True)


@pytest.mark.parametrize("complex", [False, True])
def test_spectrum_vs_sps_fft(complex: bool):
    # spectrum uses np.fft. Here we compare the output of spectrum against scipy.fft.fftn
    win_dur = 1.0
    win_step_dur = 0.5
    fs = 1000.0
    sin_params = [
        {"a": 1.0, "f": 10.0, "p": 0.0, "dur": 20.0},
        {"a": 0.5, "f": 20.0, "p": np.pi / 7, "dur": 20.0},
        {"a": 0.2, "f": 200.0, "p": np.pi / 11, "dur": 20.0},
    ]
    messages = create_messages_with_periodic_signal(
        sin_params=sin_params, fs=fs, msg_dur=win_dur, win_step_dur=win_step_dur
    )
    nfft = 1 << (messages[0].data.shape[0] - 1).bit_length()  # nextpow2

    proc = SpectrumTransformer(
        SpectrumSettings(
            axis="time",
            window=WindowFunction.NONE,
            transform=SpectralTransform.RAW_COMPLEX if complex else SpectralTransform.REAL,
            output=SpectralOutput.FULL if complex else SpectralOutput.POSITIVE,
            norm="backward",
            do_fftshift=False,
            nfft=nfft,
        )
    )
    results = [proc(msg) for msg in messages]
    test_spec = results[0].data
    if complex:
        sp_res = sp_fft.fft(messages[0].data, n=nfft, axis=0)
    else:
        sp_res = sp_fft.rfft(messages[0].data, n=nfft, axis=0).real
    assert np.allclose(test_spec, sp_res)


def test_spectrum_empty_after_init():
    """After processing normal windowed data, an empty-win message should pass through."""
    from frozendict import frozendict

    from ezmsg.sigproc.spectrum import SpectrumSettings, SpectrumTransformer

    window_samples = 10
    proc = SpectrumTransformer(SpectrumSettings(axis="time"))
    normal = AxisArray(
        data=np.random.randn(5, window_samples, N_CH).astype(np.float64),
        dims=["win", "time", "ch"],
        axes=frozendict(
            {
                "win": AxisArray.LinearAxis(gain=0.05, offset=0.0),
                "time": AxisArray.TimeAxis(fs=FS),
                "ch": AxisArray.CoordinateAxis(data=np.arange(N_CH).astype(str), dims=["ch"]),
            }
        ),
    )
    empty = AxisArray(
        data=np.random.randn(0, window_samples, N_CH).astype(np.float64),
        dims=["win", "time", "ch"],
        axes=frozendict(
            {
                "win": AxisArray.LinearAxis(gain=0.05, offset=0.0),
                "time": AxisArray.TimeAxis(fs=FS),
                "ch": AxisArray.CoordinateAxis(data=np.arange(N_CH).astype(str), dims=["ch"]),
            }
        ),
    )
    result1 = proc(normal)
    assert result1.data.shape[0] == 5
    result = proc(empty)
    assert result.data.shape[0] == 0
    assert result.data.shape[2] == N_CH
    result3 = proc(normal)
    assert result3.data.shape[0] == 5
    assert np.all(np.isfinite(result3.data))


def test_spectrum_empty_first():
    """Empty-win message as first input."""
    from frozendict import frozendict

    from ezmsg.sigproc.spectrum import SpectrumSettings, SpectrumTransformer

    window_samples = 10
    proc = SpectrumTransformer(SpectrumSettings(axis="time"))
    empty = AxisArray(
        data=np.random.randn(0, window_samples, N_CH).astype(np.float64),
        dims=["win", "time", "ch"],
        axes=frozendict(
            {
                "win": AxisArray.LinearAxis(gain=0.05, offset=0.0),
                "time": AxisArray.TimeAxis(fs=FS),
                "ch": AxisArray.CoordinateAxis(data=np.arange(N_CH).astype(str), dims=["ch"]),
            }
        ),
    )
    normal = AxisArray(
        data=np.random.randn(5, window_samples, N_CH).astype(np.float64),
        dims=["win", "time", "ch"],
        axes=frozendict(
            {
                "win": AxisArray.LinearAxis(gain=0.05, offset=0.0),
                "time": AxisArray.TimeAxis(fs=FS),
                "ch": AxisArray.CoordinateAxis(data=np.arange(N_CH).astype(str), dims=["ch"]),
            }
        ),
    )
    result = proc(empty)
    assert result.data.shape[0] == 0
    result2 = proc(normal)
    assert result2.data.shape[0] == 5
    assert np.all(np.isfinite(result2.data))


def test_spectrum_empty_along_stream_dim():
    """No samples along the transformed stream dim: an empty spectrum, and the state is left alone."""
    from ezmsg.util.messages.util import replace

    from tests.helpers.empty_time import make_empty_msg, make_msg

    normal, empty = replace(make_msg(), stream_dim="time"), replace(make_empty_msg(), stream_dim="time")
    proc = SpectrumTransformer(SpectrumSettings(axis="time"))
    expected = proc(normal)
    configs = proc.state.configs
    result = proc(empty)
    assert result.dims == ["freq", "ch"] and result.data.shape == (0, N_CH)
    assert result.stream_dim is None and result.axes["freq"].unit == "Hz"
    assert proc.state.configs is configs
    assert_messages_equal([proc(normal)], [expected])


def test_spectrum_single_bin():
    """A transformed axis of length 1 gives one bin, spaced fs / nfft."""
    from tests.helpers.empty_time import make_msg

    result = SpectrumTransformer(SpectrumSettings(axis="time"))(make_msg(n_time=1))
    assert result.data.shape == (1, N_CH)
    assert result.axes["freq"] == AxisArray.LinearAxis(unit="Hz", gain=FS, offset=0.0)


@pytest.mark.parametrize("b_complex", [False, True])
@pytest.mark.parametrize("nfft", [200, None, 30])
def test_spectrum_nfft_freq_axis(nfft: int | None, b_complex: bool):
    """Bins are spaced fs / nfft, whether nfft pads or truncates the input."""
    fs, n_samp, f_sig = 100.0, 50, 10.0
    t = np.arange(n_samp) / fs
    data = np.exp(2j * np.pi * f_sig * t) if b_complex else np.sin(2 * np.pi * f_sig * t)
    msg = AxisArray(data[:, None], dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})
    proc = SpectrumTransformer(
        SpectrumSettings(axis="time", window=WindowFunction.NONE, output=SpectralOutput.POSITIVE, nfft=nfft)
    )
    result = proc(msg)
    fax = result.axes["freq"]
    df = fs / (nfft or n_samp)
    assert fax.gain == pytest.approx(df)
    peak_freq = fax.value(np.argmax(result.data[:, 0]))
    assert abs(peak_freq - f_sig) <= df
    top_freq = fax.value(result.data.shape[0] - 1)
    assert fs / 2 - df < top_freq <= fs / 2


@requires_mlx
@pytest.mark.parametrize("transform", [SpectralTransform.REL_DB, SpectralTransform.REL_POWER])
@pytest.mark.parametrize("output", [SpectralOutput.POSITIVE, SpectralOutput.NEGATIVE, SpectralOutput.FULL])
def test_spectrum_mlx(transform: SpectralTransform, output: SpectralOutput):
    """SpectrumTransformer on MLX arrays should produce correct spectral peaks."""
    import mlx.core as mx

    win_dur = 1.0
    fs = 1000.0
    sin_params = [
        {"a": 1.0, "f": 10.0, "p": 0.0, "dur": 5.0},
        {"a": 0.5, "f": 20.0, "p": np.pi / 7, "dur": 5.0},
        {"a": 0.2, "f": 200.0, "p": np.pi / 11, "dur": 5.0},
    ]
    win_len = int(win_dur * fs)
    messages_np = create_messages_with_periodic_signal(sin_params=sin_params, fs=fs, msg_dur=win_dur, win_step_dur=None)
    msg_np_orig = messages_np[0]

    # Build an MLX message
    msg_mx = AxisArray(
        data=mx.array(msg_np_orig.data.astype(np.float32)),
        dims=msg_np_orig.dims,
        axes=msg_np_orig.axes,
    )

    settings = SpectrumSettings(axis="time", window=WindowFunction.HAMMING, transform=transform, output=output)

    proc_mx = SpectrumTransformer(settings)
    result = proc_mx(msg_mx)

    assert isinstance(result.data, mx.array), f"Expected mx.array, got {type(result.data)}"
    assert "freq" in result.dims
    assert "freq" in result.axes
    assert result.axes["freq"].gain == 1 / win_dur

    # Check correct spectral shape
    fax_ix = result.get_axis_idx("freq")
    f_len = win_len if output == SpectralOutput.FULL else (win_len // 2 + 1 - (win_len % 2))
    assert result.data.shape[fax_ix] == f_len

    # Verify peaks are at the expected frequencies
    result_np = np.asarray(result.data)
    f_vec = result.axes["freq"].value(np.arange(f_len))
    if output == SpectralOutput.NEGATIVE:
        f_vec = np.abs(f_vec)
    for s_p in sin_params:
        f_ix = np.argmin(np.abs(f_vec - s_p["f"]))
        peak_inds = np.argmax(
            slice_along_axis(result_np, slice(f_ix - 3, f_ix + 3), axis=fax_ix),
            axis=fax_ix,
        )
        assert np.all(peak_inds == 3), f"Peak not at expected freq {s_p['f']} Hz"


@requires_mlx
@pytest.mark.benchmark(group="spectrum")
@pytest.mark.parametrize("n_channels", [32, 256, 1024])
@pytest.mark.parametrize("backend", ["numpy", "mlx"])
def test_spectrum_benchmark(backend, n_channels, benchmark):
    """Benchmark SpectrumTransformer: numpy vs MLX on multi-window input."""
    fs = 1000.0
    win_dur = 1.0
    n_windows = 50
    win_samples = int(win_dur * fs)

    rng = np.random.default_rng(42)
    np_data = rng.standard_normal((n_windows, win_samples, n_channels)).astype(np.float32)

    settings = SpectrumSettings(axis="time", window=WindowFunction.HAMMING, transform=SpectralTransform.REL_DB)

    if backend == "mlx":
        import mlx.core as mx

        msg = AxisArray(
            data=mx.array(np_data),
            dims=["win", "time", "ch"],
            axes={
                "win": AxisArray.LinearAxis(gain=win_dur, offset=0.0),
                "time": AxisArray.TimeAxis(fs=fs),
            },
        )
    else:
        msg = AxisArray(
            data=np_data,
            dims=["win", "time", "ch"],
            axes={
                "win": AxisArray.LinearAxis(gain=win_dur, offset=0.0),
                "time": AxisArray.TimeAxis(fs=fs),
            },
        )

    proc = SpectrumTransformer(settings)

    # Warmup
    warmup = proc(msg)
    if backend == "mlx":
        mx.eval(warmup.data)

    def run():
        result = proc(msg)
        if backend == "mlx":
            mx.eval(result.data)
        return result

    result = benchmark(run)

    if backend == "mlx":
        import mlx.core as mx

        assert isinstance(result.data, mx.array)


@pytest.mark.parametrize("norm", ["forward", "backward", "ortho"])
@pytest.mark.parametrize("nfft", [None, 40, 49, 64, 65])
@pytest.mark.parametrize("output", [SpectralOutput.POSITIVE, SpectralOutput.FULL])
def test_power_is_periodogram_density(output, nfft, norm):
    """#285: power is scipy's density whatever norm and nfft are; POSITIVE of real input is one-sided."""
    fs = 100.0
    x = np.random.default_rng(0).standard_normal((50, 2))
    msg = AxisArray(x, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})
    out = SpectrumTransformer(
        SpectrumSettings(
            window=WindowFunction.HANNING,
            transform=SpectralTransform.REL_POWER,
            output=output,
            do_fftshift=False,
            norm=norm,
            nfft=nfft,
        )
    )(msg)
    _, ref = sps.periodogram(
        x,
        fs=fs,
        window=np.hanning(min(nfft or 50, 50)),
        nfft=nfft,
        detrend=False,
        return_onesided=output == SpectralOutput.POSITIVE,
        axis=0,
    )
    np.testing.assert_allclose(out.data, ref, rtol=1e-10)


def test_db_is_log_of_density():
    """REL_DB is 10*log10 of the REL_POWER density."""
    x = np.random.default_rng(1).standard_normal((64, 3)).astype(np.float32)
    msg = AxisArray(x, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=250.0)})
    power = SpectrumTransformer(SpectrumSettings(transform=SpectralTransform.REL_POWER))(msg)
    db = SpectrumTransformer(SpectrumSettings(transform=SpectralTransform.REL_DB))(msg)
    np.testing.assert_allclose(db.data, 10 * np.log10(power.data), rtol=1e-6)


def test_one_sided_power_integrates_to_variance():
    """Parseval: the one-sided density summed over frequency is the windowed signal's mean power."""
    fs = 100.0
    x = np.random.default_rng(2).standard_normal((1000, 1))
    msg = AxisArray(x, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})
    out = SpectrumTransformer(SpectrumSettings(window=WindowFunction.NONE, transform=SpectralTransform.REL_POWER))(msg)
    df = out.axes["freq"].gain
    np.testing.assert_allclose(out.data.sum() * df, np.mean(x**2), rtol=1e-10)


def test_complex_positive_odd_nfft_keeps_top_bin():
    """#285: complex input, POSITIVE output, odd nfft keeps every positive bin."""
    x = np.exp(2j * np.pi * np.arange(25)[:, None] / 4)
    msg = AxisArray(x, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=100.0)})
    out = SpectrumTransformer(SpectrumSettings(output=SpectralOutput.POSITIVE, nfft=25))(msg)
    assert out.data.shape[0] == 13  # 0 .. 48 Hz


def test_fast_fft_uses_next_fast_len():
    """fast_fft=True pads nfft to scipy.fft.next_fast_len when nfft is None."""
    fs, n_samp = 1000.0, 1009  # prime length -> next_fast_len(1009, real=True) > 1009
    expected_nfft = sp_fft.next_fast_len(n_samp, real=True)
    assert expected_nfft > n_samp
    x = np.random.default_rng(7).standard_normal((n_samp, 2))
    msg = AxisArray(x, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)})
    out = SpectrumTransformer(
        SpectrumSettings(window=WindowFunction.HANNING, transform=SpectralTransform.REL_POWER, fast_fft=True)
    )(msg)
    assert out.data.shape[0] == expected_nfft // 2 + 1
    assert out.axes["freq"].gain == pytest.approx(fs / expected_nfft)
    _, ref = sps.periodogram(
        x,
        fs=fs,
        window=np.hanning(n_samp),
        nfft=expected_nfft,
        detrend=False,
        return_onesided=True,
        scaling="density",
        axis=0,
    )
    np.testing.assert_allclose(out.data, ref, rtol=1e-10)


@pytest.mark.parametrize("nfft", [None, 64])
def test_power_spectrum_matches_scipy_periodogram_spectrum(nfft: int | None):
    """POWER matches scipy.signal.periodogram(scaling='spectrum'); POWER_DB is 10*log10(POWER); ASD is sqrt(PSD)."""
    fs = 200.0
    x = np.random.default_rng(11).standard_normal((50, 3))
    msg = AxisArray(x, dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=fs)}, attrs={"unit": "uV"})

    p_out = SpectrumTransformer(
        SpectrumSettings(window=WindowFunction.HANNING, transform=SpectralTransform.POWER, nfft=nfft)
    )(msg)
    _, ref_spec = sps.periodogram(
        x,
        fs=fs,
        window=np.hanning(50),
        nfft=nfft,
        detrend=False,
        return_onesided=True,
        scaling="spectrum",
        axis=0,
    )
    np.testing.assert_allclose(p_out.data, ref_spec, rtol=1e-10)
    assert p_out.attrs["unit"] == "uV²"

    pdb_out = SpectrumTransformer(
        SpectrumSettings(window=WindowFunction.HANNING, transform=SpectralTransform.POWER_DB, nfft=nfft)
    )(msg)
    np.testing.assert_allclose(pdb_out.data, 10.0 * np.log10(ref_spec), rtol=1e-10)
    assert pdb_out.attrs["unit"] == "dB (uV²)"

    asd_out = SpectrumTransformer(
        SpectrumSettings(window=WindowFunction.HANNING, transform=SpectralTransform.ASD, nfft=nfft)
    )(msg)
    _, ref_psd = sps.periodogram(
        x,
        fs=fs,
        window=np.hanning(50),
        nfft=nfft,
        detrend=False,
        return_onesided=True,
        scaling="density",
        axis=0,
    )
    np.testing.assert_allclose(asd_out.data, np.sqrt(ref_psd), rtol=1e-10)
    assert asd_out.attrs["unit"] == "uV/√Hz"


def test_db_zero_input_is_finite_and_string_settings_coerce():
    """Silent channels produce finite dB values; string enum names/values coerce cleanly."""
    msg = AxisArray(
        np.zeros((64, 2), dtype=np.float32),
        dims=["time", "ch"],
        axes={"time": AxisArray.TimeAxis(fs=250.0)},
        attrs={"unit": "uV"},
    )
    proc = SpectrumTransformer(
        SpectrumSettings(window="hanning", transform="Log Power (Relative dB)", output="positive")
    )
    assert proc.settings.window == WindowFunction.HANNING
    assert proc.settings.transform == SpectralTransform.REL_DB
    assert proc.settings.output == SpectralOutput.POSITIVE
    out = proc(msg)
    assert np.all(np.isfinite(out.data))
    assert out.attrs["unit"] == "dB (uV²/Hz)"
