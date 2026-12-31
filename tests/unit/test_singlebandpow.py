import warnings

import numpy as np
import pytest
import scipy.signal
from ezmsg.util.messages.axisarray import AxisArray

from ezmsg.sigproc.butterworthfilter import ButterworthFilterSettings
from ezmsg.sigproc.downsample import DownsampleSettings
from ezmsg.sigproc.materialize import MaterializeMode
from ezmsg.sigproc.singlebandpow import (
    RMSBandPowerSettings,
    RMSBandPowerTransformer,
    SquareLawBandPowerSettings,
    SquareLawBandPowerTransformer,
)
from tests.helpers.util import requires_mlx


def _make_sinusoid(
    freq: float = 50.0,
    amplitude: float = 1.0,
    fs: float = 1000.0,
    duration: float = 2.0,
    n_channels: int = 2,
) -> AxisArray:
    """Generate a multi-channel sinusoid as an AxisArray."""
    n_samples = int(fs * duration)
    t = np.arange(n_samples) / fs
    signal = amplitude * np.sin(2 * np.pi * freq * t)
    data = np.column_stack([signal] * n_channels)
    return AxisArray(
        data,
        dims=["time", "ch"],
        axes={"time": AxisArray.LinearAxis(gain=1.0 / fs, offset=0.0)},
    )


def test_rms_bandpower():
    """RMS band power of a sinusoid should approximate A / sqrt(2)."""
    freq = 50.0
    amplitude = 2.0
    fs = 1000.0
    duration = 2.0
    bin_duration = 0.1
    n_channels = 2

    msg_in = _make_sinusoid(freq=freq, amplitude=amplitude, fs=fs, duration=duration, n_channels=n_channels)

    xformer = RMSBandPowerTransformer(
        RMSBandPowerSettings(
            bandpass=ButterworthFilterSettings(order=4, coef_type="sos", cuton=30.0, cutoff=70.0),
            bin_duration=bin_duration,
            apply_sqrt=True,
        )
    )

    # Process in chunks to exercise stateful behavior
    chunk_size = 100
    outputs = []
    for i in range(0, msg_in.data.shape[0], chunk_size):
        chunk_data = msg_in.data[i : i + chunk_size]
        chunk = AxisArray(
            chunk_data,
            dims=["time", "ch"],
            axes={"time": AxisArray.LinearAxis(gain=1.0 / fs, offset=i / fs)},
        )
        result = xformer(chunk)
        if result.data.size > 0:
            outputs.append(result)

    assert len(outputs) > 0

    all_data = np.concatenate([o.data for o in outputs], axis=0)

    # Output should have dims (time, ch)
    assert all_data.ndim == 2
    assert all_data.shape[1] == n_channels

    # Check the output axis is "time" (renamed from "bin")
    assert "time" in outputs[-1].dims

    # After the filter settles, RMS of sinusoid should be ~ A / sqrt(2)
    expected_rms = amplitude / np.sqrt(2)
    # Use the second half of the output to let the filter settle
    settled = all_data[all_data.shape[0] // 2 :]
    mean_rms = np.mean(settled)
    assert abs(mean_rms - expected_rms) < 0.15 * expected_rms, f"Expected RMS ~{expected_rms:.3f}, got {mean_rms:.3f}"


def test_rms_bandpower_no_sqrt():
    """With apply_sqrt=False, output should be mean-square power ~ A^2 / 2."""
    freq = 50.0
    amplitude = 2.0
    fs = 1000.0
    duration = 2.0
    bin_duration = 0.1

    msg_in = _make_sinusoid(freq=freq, amplitude=amplitude, fs=fs, duration=duration, n_channels=1)

    xformer = RMSBandPowerTransformer(
        RMSBandPowerSettings(
            bandpass=ButterworthFilterSettings(order=4, coef_type="sos", cuton=30.0, cutoff=70.0),
            bin_duration=bin_duration,
            apply_sqrt=False,
        )
    )

    chunk_size = 100
    outputs = []
    for i in range(0, msg_in.data.shape[0], chunk_size):
        chunk_data = msg_in.data[i : i + chunk_size]
        chunk = AxisArray(
            chunk_data,
            dims=["time", "ch"],
            axes={"time": AxisArray.LinearAxis(gain=1.0 / fs, offset=i / fs)},
        )
        result = xformer(chunk)
        if result.data.size > 0:
            outputs.append(result)

    assert len(outputs) > 0

    all_data = np.concatenate([o.data for o in outputs], axis=0)

    # Mean-square power of sinusoid: A^2 / 2
    expected_ms = amplitude**2 / 2
    settled = all_data[all_data.shape[0] // 2 :]
    mean_ms = np.mean(settled)
    assert abs(mean_ms - expected_ms) < 0.15 * expected_ms, (
        f"Expected mean-square ~{expected_ms:.3f}, got {mean_ms:.3f}"
    )


def test_squarelaw_bandpower():
    """Square-law band power should track signal power and downsample correctly."""
    freq = 50.0
    amplitude = 3.0
    fs = 1000.0
    duration = 2.0
    target_rate = 100.0
    n_channels = 2

    msg_in = _make_sinusoid(freq=freq, amplitude=amplitude, fs=fs, duration=duration, n_channels=n_channels)

    xformer = SquareLawBandPowerTransformer(
        SquareLawBandPowerSettings(
            bandpass=ButterworthFilterSettings(order=4, coef_type="sos", cuton=30.0, cutoff=70.0),
            lowpass=ButterworthFilterSettings(order=4, coef_type="sos", cutoff=10.0),
            downsample=DownsampleSettings(target_rate=target_rate),
        )
    )

    chunk_size = 100
    outputs = []
    for i in range(0, msg_in.data.shape[0], chunk_size):
        chunk_data = msg_in.data[i : i + chunk_size]
        chunk = AxisArray(
            chunk_data,
            dims=["time", "ch"],
            axes={"time": AxisArray.LinearAxis(gain=1.0 / fs, offset=i / fs)},
        )
        result = xformer(chunk)
        if result.data.size > 0:
            outputs.append(result)

    assert len(outputs) > 0

    all_data = np.concatenate([o.data for o in outputs], axis=0)

    # Output should have dims (time, ch) and be downsampled
    assert all_data.ndim == 2
    assert all_data.shape[1] == n_channels

    # Check output rate: should be approximately target_rate
    out_axis = outputs[-1].get_axis("time")
    out_rate = 1.0 / out_axis.gain
    assert abs(out_rate - target_rate) < 1.0, f"Expected rate ~{target_rate}, got {out_rate}"

    # After settling, the mean power should track A^2/2
    expected_ms = amplitude**2 / 2
    settled = all_data[all_data.shape[0] // 2 :]
    mean_power = np.mean(settled)
    assert abs(mean_power - expected_ms) < 0.25 * expected_ms, (
        f"Expected power ~{expected_ms:.3f}, got {mean_power:.3f}"
    )


@requires_mlx
@pytest.mark.benchmark(group="rms-bandpower")
@pytest.mark.parametrize("n_channels", [32, 256, 1024])
@pytest.mark.parametrize("backend", ["numpy", "mlx"])
def test_rms_bandpower_benchmark(backend, n_channels, benchmark):
    """Benchmark RMSBandPowerTransformer with numpy vs MLX backends."""
    freq, amplitude, fs = 50.0, 2.0, 30_000.0
    bin_duration = 0.05
    chunk_samples = int(0.005 * fs)  # 50 samples — one bin per chunk
    n_chunks = 20

    bandpass = ButterworthFilterSettings(order=4, coef_type="sos", cuton=30.0, cutoff=70.0)

    settings = RMSBandPowerSettings(
        bandpass=bandpass,
        bin_duration=bin_duration,
        apply_sqrt=True,
    )

    # Pre-generate all chunk messages
    chunks = []
    for i in range(n_chunks + 1):  # +1 for warmup
        t = (np.arange(chunk_samples) + i * chunk_samples) / fs
        data = amplitude * np.sin(2 * np.pi * freq * t[:, None] * np.ones((1, n_channels)))
        axes = {"time": AxisArray.LinearAxis(gain=1.0 / fs, offset=i * chunk_samples / fs)}
        if backend == "mlx":
            import mlx.core as mx

            data = mx.array(data.astype(np.float32))
        chunks.append(AxisArray(data, dims=["time", "ch"], axes=axes))

    xformer = RMSBandPowerTransformer(settings)
    warmup = xformer(chunks[0])
    if backend == "mlx":
        import mlx.core as mx

        if warmup is not None and hasattr(warmup.data, "__array__"):
            mx.eval(warmup.data)

    def process_all_chunks():
        outputs = [xformer(chunk) for chunk in chunks[1:]]
        if backend == "mlx":
            mx.eval(*[o.data for o in outputs if o.data.size > 0])
        return outputs

    benchmark(process_all_chunks)


def test_materialize_defaults_to_async():
    """A node may not force a device stall its settings do not describe."""
    assert RMSBandPowerSettings().materialize is MaterializeMode.ASYNC


@requires_mlx
@pytest.mark.parametrize("mode", list(MaterializeMode))
def test_materialize_mode_does_not_change_values(mode):
    """The mode governs *when* the graph is evaluated, never the result."""
    mx = pytest.importorskip("mlx.core")
    msg_np = _make_sinusoid(freq=50.0, amplitude=2.0, fs=1000.0, duration=2.0, n_channels=2)

    def run(m):
        msg = AxisArray(mx.array(msg_np.data.astype(np.float32)), dims=msg_np.dims, axes=msg_np.axes)
        xformer = RMSBandPowerTransformer(
            RMSBandPowerSettings(
                bandpass=ButterworthFilterSettings(order=4, coef_type="sos", cuton=30.0, cutoff=70.0),
                bin_duration=0.1,
                apply_sqrt=True,
                materialize=m,
            )
        )
        return np.asarray(xformer(msg).data)

    np.testing.assert_allclose(run(mode), run(MaterializeMode.SYNC), rtol=1e-6, atol=1e-6)


def test_rms_bandpower_no_self_inflicted_deprecation():
    """The internally configured window must not warn a user who set no axis."""
    msg = _make_sinusoid(freq=5.0, duration=0.2)
    with warnings.catch_warnings():  # not a mark: addopts disables the warnings plugin
        warnings.simplefilter("error", FutureWarning)
        xformer = RMSBandPowerTransformer(
            RMSBandPowerSettings(
                bandpass=ButterworthFilterSettings(order=4, coef_type="sos", cuton=30.0, cutoff=70.0),
            )
        )
        result = xformer(msg)

    sos = scipy.signal.butter(4, (30.0, 70.0), btype="bandpass", output="sos", fs=1000.0)
    filtered = scipy.signal.sosfilt(sos, msg.data, axis=0)
    expected = np.sqrt((filtered**2).reshape(4, 50, 2).mean(axis=1))
    np.testing.assert_allclose(result.data, expected)
