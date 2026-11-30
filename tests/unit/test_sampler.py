import copy

import numpy as np
from ezmsg.util.messages.axisarray import AxisArray
from frozendict import frozendict

from ezmsg.sigproc.sampler import SamplerSettings, SamplerTransformer
from ezmsg.sigproc.util.message import SampleTriggerMessage
from tests.helpers.util import assert_messages_equal


def test_sampler():
    data_dur = 10.0
    chunk_period = 0.1
    fs = 500.0
    n_chans = 3

    # The sampler is a bit complicated as it requires 2 different inputs: signal and triggers
    # Prepare signal data
    n_data = int(data_dur * fs)
    data = np.arange(n_chans * n_data).reshape(n_chans, n_data)
    offsets = np.arange(n_data) / fs
    n_chunks = int(np.ceil(data_dur / chunk_period))
    n_per_chunk = int(np.ceil(n_data / n_chunks))
    signal_msgs = [
        AxisArray(
            data=data[:, ix * n_per_chunk : (ix + 1) * n_per_chunk],
            dims=["ch", "time"],
            axes=frozendict(
                {
                    "time": AxisArray.TimeAxis(fs=fs, offset=offsets[ix * n_per_chunk]),
                    "ch": AxisArray.CoordinateAxis(data=np.arange(n_chans).astype(str), dims=["ch"]),
                }
            ),
            key="test_sampler_gen",
        )
        for ix in range(n_chunks)
    ]
    backup_signal = [copy.deepcopy(_) for _ in signal_msgs]

    # Prepare triggers
    n_trigs = 7
    trig_ts = np.linspace(0.1, data_dur - 1.0, n_trigs) + np.random.randn(n_trigs) / fs
    period = (-0.01, 0.74)
    trigger_msgs = [
        SampleTriggerMessage(timestamp=_ts, period=period, value=["Start", "Stop"][_ix % 2])
        for _ix, _ts in enumerate(trig_ts)
    ]
    backup_trigger = [copy.deepcopy(_) for _ in trigger_msgs]

    # Mix the messages and sort by time
    msg_ts = [_.axes["time"].offset for _ in signal_msgs] + [_.timestamp for _ in trigger_msgs]
    mix_msgs = signal_msgs + trigger_msgs
    mix_msgs = [mix_msgs[_] for _ in np.argsort(msg_ts)]

    # Create the sample-generator
    period_dur = period[1] - period[0]
    buffer_dur = 2 * max(period_dur, period[1])
    proc = SamplerTransformer(
        settings=SamplerSettings(buffer_dur, axis="time", period=None, value=None, estimate_alignment=True)
    )

    # Run the messages through the generator and collect samples.
    samples = []
    for msg_ix, msg in enumerate(mix_msgs):
        samples.extend(proc(msg))

    assert_messages_equal(signal_msgs, backup_signal)
    assert_messages_equal(trigger_msgs, backup_trigger)

    assert len(samples) == n_trigs
    # Check sample data size. The sampler preserves the input layout, and the
    # input here is time-last (["ch", "time"]), so the output is too.
    assert all([_.dims == ["ch", "time"] for _ in samples])
    assert all([_.data.shape == (n_chans, int(fs * period_dur)) for _ in samples])
    # Compare the sample window slice against the trigger timestamps
    latencies = [_.axes["time"].offset - (_.attrs["trigger"].timestamp + _.attrs["trigger"].period[0]) for _ in samples]
    assert all([0 <= _ < 1 / fs for _ in latencies])
    # Check the sample trigger value matches the trigger input.
    assert all([_.attrs["trigger"].value == ["Start", "Stop"][ix % 2] for ix, _ in enumerate(samples)])


def test_sample_survives_later_writes():
    """A sample is a copy, not a view into the ring buffer that later writes overwrite."""
    x = np.arange(1000.0)[:, None]

    def chunk(i):
        return AxisArray(
            x[i : i + 100], dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=100.0, offset=i / 100)}
        )

    proc = SamplerTransformer(SamplerSettings(buffer_dur=1.0, period=(-0.1, 0.2)))
    proc(chunk(0))
    proc(SampleTriggerMessage(timestamp=1.5))
    (sample,) = proc(chunk(100))
    expected = sample.data.copy()
    for i in range(200, 1000, 100):
        proc(chunk(i))
    np.testing.assert_array_equal(sample.data, expected)


def test_sample_irregular_coordinate_axis():
    """Sampling works along an irregular CoordinateAxis (#44); the sample keeps its timestamps."""
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.005, 0.015, size=400))  # ~100 Hz, irregular
    x = np.arange(400.0)[:, None]

    def chunk(i):
        sl = slice(i, i + 100)
        return AxisArray(
            x[sl], dims=["time", "ch"], axes={"time": AxisArray.CoordinateAxis(data=t[sl], dims=["time"], unit="s")}
        )

    proc = SamplerTransformer(SamplerSettings(buffer_dur=5.0, period=(-0.1, 0.2)))
    proc(chunk(0))
    proc(SampleTriggerMessage(timestamp=t[150]))
    (sample,) = proc(chunk(100))
    in_period = (t > t[150] - 0.1) & (t <= t[150] + 0.2)
    np.testing.assert_array_equal(sample.axes["time"].data, t[in_period])
    np.testing.assert_array_equal(sample.data[:, 0], x[in_period, 0])
