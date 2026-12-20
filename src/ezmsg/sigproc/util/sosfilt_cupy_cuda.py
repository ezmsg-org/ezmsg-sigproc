"""SOS biquad filtering on NVIDIA GPUs via CuPy + a CUDA kernel.

This module exposes one public function, :func:`sosfilt_cupy`, a drop-in for
:func:`scipy.signal.sosfilt` on CuPy arrays: same signature, same ``zi`` layout
(``(n_sections, ..., 2, ...)``, transposed direct-form II state) and float64
arithmetic. Inputs, outputs and state stay on the device.

Why not :func:`cupyx.scipy.signal.sosfilt`? Three reasons, measured with
CuPy 14.2 on a Tesla T4:

* Its ``zi`` is not scipy's: it holds each section's last two inputs and
  outputs (``(n_sections, ..., 4, ...)``), so code that builds scipy state
  (e.g. a closed-form steady state) cannot hand it over.
* For N-D input it returns ``zf`` with the state axis moved to ``axis``
  instead of ``axis + 1``, so the returned state cannot be passed back in.
* It parallelises over time blocks and launches several kernels per section
  per call. For an 85-section notch cascade streamed in 174-sample segments
  (one mains period at 10.4 kHz, as :class:`~ezmsg.sigproc.adaptive_lnc.AdaptiveLNCTransformer`
  walks it) over 240 channels it ran at 0.69 s per second of data, slower
  than scipy's 0.50 s; in float32 its block scan was off by up to 1.5 on an
  input of RMS 212 for poles at radius 0.9997.

The kernel here pipelines a channel's sections over a group of lanes: each
lane owns a contiguous run of sections, with their taps and DF-II-T state in
registers, and a sample moves one lane down the group per step by a warp
shuffle. The group is the smallest power of two that gives each lane at most
one section, up to a whole warp, so short cascades pack several channels into
a warp (a 4-section Butterworth: 8 channels per warp) instead of leaving most
lanes idle. Each section runs scipy's recurrence in scipy's order with FMA
contraction disabled, so the output and the final state are bit-identical to
scipy's float64 result. Time stays sequential per channel; the parallelism is
over sections and channels.

Measured on a T4 (scipy on a loaded 4-core host, so its times are generous):

* 85-section notch cascade, 1 s at 10.4 kHz: 43 ms for 8 channels, 61 ms for
  240, 264 ms for 1024; scipy took 39 ms, 1.5 s and 6.5 s.
* 4-section Butterworth band-pass, one 3000-sample chunk: 3.4 ms for 32
  channels, 2.3 ms for 1024; one channel per warp took 4.9 and 10.4 ms.

The GPU pays off from tens of channels up; for a handful of channels scipy on
the host is as fast.

Layout: time may be on any ``axis``; it is moved to the front and the other
axes are flattened into channels, which must be C-contiguous after the move
(a copy is made if not).
"""

from __future__ import annotations

import functools

import numpy as np

_GROUP: int | None = None  # lanes per channel; None picks it from the section count (testing hook)
_PREFETCH = 16  # input samples per load block (lane 0 of each group), double-buffered in registers
_MAX_SECTIONS_PER_LANE = 32  # 32 lanes x 32 sections: up to 1024 sections; state and taps live in registers

_SOURCE = r"""
// A warp is split into 32/GRP groups of GRP lanes, one channel per group. Lane g of a group owns sections
// [g*SPL, (g+1)*SPL) and keeps their taps and DF-II-T state in registers; lanes past the last section pass their
// input through. Samples flow down the group one lane per step: at step s lane g filters sample t = s - g, taking
// lane g-1's output from step s-1 by a warp shuffle. Each section still runs scipy's recurrence in scipy's order,
// so the result is the same to the bit.
extern "C" __global__ void sosfilt_warp_pipeline(
    const double* __restrict__ sos,   // (N_SEC, 6), a0 == 1
    const IN_T* __restrict__ x,       // (n_t, n_ch), C-contiguous
    double* __restrict__ y,           // (n_t, n_ch)
    double* __restrict__ zi,          // (N_SEC, 2, n_ch), updated in place
    const long long n_t,
    const long long n_ch)
{
    const int lane = threadIdx.x & 31;
    const int g = lane % GRP;
    const long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const long long c = warp * (32 / GRP) + lane / GRP;
    if (warp * (32 / GRP) >= n_ch) return;  // whole warps only: blockDim is a multiple of 32
    const bool valid = c < n_ch;  // a warp's last groups may have no channel; they still take part in the shuffles

    double b0[SPL], b1[SPL], b2[SPL], a1[SPL], a2[SPL], z0[SPL], z1[SPL];
    #pragma unroll
    for (int j = 0; j < SPL; j++) {
        const int k = g * SPL + j;
        if (k < N_SEC && valid) {
            b0[j] = sos[k * 6 + 0]; b1[j] = sos[k * 6 + 1]; b2[j] = sos[k * 6 + 2];
            a1[j] = sos[k * 6 + 4]; a2[j] = sos[k * 6 + 5];
            z0[j] = zi[(2LL * k) * n_ch + c];
            z1[j] = zi[(2LL * k + 1) * n_ch + c];
        } else {
            b0[j] = 1.0; b1[j] = 0.0; b2[j] = 0.0; a1[j] = 0.0; a2[j] = 0.0; z0[j] = 0.0; z1[j] = 0.0;
        }
    }
    const int n_owned = valid ? max(0, min(SPL, N_SEC - g * SPL)) : 0;

    // Lane 0 of a group reads the input PF samples at a time, the next block's loads issued before
    // the current block is filtered, so a global load's latency (hundreds of cycles, which a few
    // warps per SM cannot hide) is paid once per block, not once per sample. Registers only: xs
    // is indexed by unrolled constants.
    const long long n_steps = n_t + GRP - 1;
    double cur[PF], nxt[PF];
    #pragma unroll
    for (int k = 0; k < PF; k++) cur[k] = (g == 0 && valid && k < n_t) ? (double)x[(long long)k * n_ch + c] : 0.0;

    double out_prev = 0.0;  // this lane's output from the previous step
    for (long long base = 0; base < n_steps; base += PF) {
        #pragma unroll
        for (int k = 0; k < PF; k++) {
            const long long tn = base + PF + k;
            nxt[k] = (g == 0 && valid && tn < n_t) ? (double)x[tn * n_ch + c] : 0.0;
        }
        #pragma unroll
        for (int k = 0; k < PF; k++) {
        const long long step = base + k;
        if (step >= n_steps) break;  // the same step on every lane of the warp
        const double from_left = __shfl_up_sync(0xffffffffu, out_prev, 1, GRP);
        const long long t = step - g;
        if (valid && t >= 0 && t < n_t) {
            double v = (g == 0) ? cur[k] : from_left;
            #pragma unroll
            for (int j = 0; j < SPL; j++) {
                if (j < n_owned) {
                    const double out = b0[j] * v + z0[j];
                    z0[j] = b1[j] * v - a1[j] * out + z1[j];
                    z1[j] = b2[j] * v - a2[j] * out;
                    v = out;
                }
            }
            out_prev = v;
            if (g == GRP - 1) y[t * n_ch + c] = v;
        }
        }
        #pragma unroll
        for (int k = 0; k < PF; k++) cur[k] = nxt[k];
    }
    #pragma unroll
    for (int j = 0; j < SPL; j++) {
        const int k = g * SPL + j;
        if (k < N_SEC && valid) {
            zi[(2LL * k) * n_ch + c] = z0[j];
            zi[(2LL * k + 1) * n_ch + c] = z1[j];
        }
    }
}
"""

_IN_TYPES = {np.dtype(np.float32): "float", np.dtype(np.float64): "double"}


def _group_size(n_sections: int) -> int:
    """Lanes per channel: the smallest power of two that gives each lane at most one section, at most a warp."""
    grp = 1
    while grp < min(n_sections, 32):
        grp *= 2
    return grp


@functools.lru_cache(maxsize=64)
def _kernel(n_sections: int, in_dtype: np.dtype, grp: int):
    import cupy as cp

    spl = -(-n_sections // grp)
    src = (
        _SOURCE.replace("N_SEC", str(n_sections))
        .replace("SPL", str(spl))
        .replace("IN_T", _IN_TYPES[in_dtype])
        .replace("GRP", str(grp))
        .replace("PF", str(_PREFETCH))
    )
    # No FMA contraction: the same rounding as scipy's C loop, so float64 output is bit-identical.
    return cp.RawKernel(src, "sosfilt_warp_pipeline", options=("--fmad=false",))


def sosfilt_cupy(sos, x, axis: int = -1, zi=None):
    """Filter ``x`` (a CuPy array) with the SOS cascade ``sos`` along ``axis``.

    Same contract as :func:`scipy.signal.sosfilt`: returns ``y``, or ``(y, zf)``
    when ``zi`` is given, with ``zi``/``zf`` shaped ``(n_sections, ..., 2, ...)``
    (``x.shape`` with ``x.shape[axis]`` replaced by 2). ``sos`` and ``zi`` may be
    numpy or CuPy; the result is float64 (float32/float64 input) on the device.
    Sections are normalised by ``a0``.
    """
    import cupy as cp

    sos = cp.asarray(sos, dtype=cp.float64)
    if sos.ndim != 2 or sos.shape[1] != 6:
        raise ValueError(f"sos must be (n_sections, 6), got {sos.shape}")
    n_sec = int(sos.shape[0])
    if n_sec > 32 * _MAX_SECTIONS_PER_LANE:
        raise ValueError(f"at most {32 * _MAX_SECTIONS_PER_LANE} sections, got {n_sec}")
    sos = sos / sos[:, 3:4]

    x = cp.asarray(x)
    if x.dtype.kind == "c":
        raise TypeError("complex input is not supported")
    if np.dtype(x.dtype) not in _IN_TYPES:
        x = x.astype(cp.float64)
    axis = axis % x.ndim
    xt = cp.ascontiguousarray(cp.moveaxis(x, axis, 0))
    n_t = xt.shape[0]
    rest = xt.shape[1:]
    n_ch = int(np.prod(rest)) if rest else 1
    x2 = xt.reshape(n_t, n_ch)

    if zi is None:
        z = cp.zeros((n_sec, 2, n_ch), dtype=cp.float64)
    else:
        zi = cp.asarray(zi, dtype=cp.float64)
        expect = (n_sec,) + x.shape[:axis] + (2,) + x.shape[axis + 1 :]
        if zi.shape != expect:
            raise ValueError(f"zi must have shape {expect}, got {zi.shape}")
        # A copy: the kernel updates the state in place, and the caller's array must not change.
        z = cp.moveaxis(zi, axis + 1, 1).reshape(n_sec, 2, n_ch).copy()

    y2 = cp.empty((n_t, n_ch), dtype=cp.float64)
    if n_t and n_ch:
        grp = _group_size(n_sec) if _GROUP is None else _GROUP
        n_warps = -(-n_ch // (32 // grp))
        per_block = 4  # warps
        _kernel(n_sec, np.dtype(x2.dtype), grp)(
            (-(-n_warps // per_block),), (32 * per_block,), (sos, x2, y2, z, np.int64(n_t), np.int64(n_ch))
        )
    y = cp.moveaxis(y2.reshape((n_t,) + rest), 0, axis)
    if zi is None:
        return y
    zf = cp.moveaxis(z.reshape((n_sec, 2) + rest), 1, axis + 1)
    return y, zf
