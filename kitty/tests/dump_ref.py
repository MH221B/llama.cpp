#!/usr/bin/env python3
"""Deterministic case generator and reference dumper for the Kitty KV format.

Writes two files into --out:

  cases.bin  inputs only (read by dump_cpp so both sides see identical bytes)
  ref.bin    the Python reference's layout numbers, packed bytes and decoded
             values, in the same container format dump_cpp writes to cpp.bin

Container formats are documented below and mirrored in dump_cpp.cpp.  All
integers are little-endian; there is no byte-swapping layer (header: "little-
endian ... a big-endian host is not supported in Phase A").

cases.bin
    u8   magic[8]   "KITTYC01"
    u32  ncases
    per case:
        u32  name_len
        u8   name[name_len]
        u32  G, D, K_boost, heads, groups
        u32  valid[groups]
        f32  x[sum_g valid[g]*heads*D]        order: g, h, t, c
        u32  corrupt_kind                    0 none, 1 index, 2 param field
        u32  a, b, c                          kind1: slot,value,-  kind2: channel,field,bits

out.bin
    u8   magic[8]   "KITTYO01"
    u32  ncases
    per case:
        u32  name_len
        u8   name[name_len]
        u32  G, D, K_boost, heads, groups
        u32  valid[groups]
        u32  W
        u64  dense_bytes_slice, sparse_bytes_slice, indices_bytes_slice,
             params_bytes_slice
        u64  dense_bytes, sparse_bytes, indices_bytes, params_bytes, total_bytes
        u64  off[6]       element byte offsets; 0xffffffffffffffff = rejected
        per g, per h:
            u32  enc_status
            if enc_status == 0:
                u32  dense[D*W]
                u32  sparse[K*W]
                u32  indices[K]
                u16  params[2*D]
                u32  dec_status
                if dec_status == 0:  f32 y[valid[g]*D]

The six sampled offsets, in order, are
    0 dense (groups-1, heads-1, D-1, W-1)
    1 dense (0, 0, 0, 0)
    2 sparse(groups-1, heads-1, K-1, W-1)   [rejected when K_boost == 0]
    3 index (groups-1, heads-1, K-1)        [rejected when K_boost == 0]
    4 param (groups-1, heads-1, D-1, 1)
    5 param (0, 0, 0, 0)
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np

import ref_kitty as rk

CASES_MAGIC = b"KITTYC01"
OUT_MAGIC = b"KITTYO01"
OFF_REJECTED = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Deterministic generators.  Every case is a pure function of an explicit seed,
# and cases.bin stores the resulting bytes, so reproduction never depends on a
# library's RNG stream staying stable.
# ---------------------------------------------------------------------------


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def gen_gauss(sigma=1.0):
    def f(rng, n, D, g, h):
        return _f32(rng.standard_normal((n, D)) * np.float32(sigma))
    return f


def gen_scaled_gauss(center, sigma):
    def f(rng, n, D, g, h):
        return _f32(np.float32(center) + rng.standard_normal((n, D)) * np.float32(sigma))
    return f


def gen_heavy(df=2.0, sigma=1.0):
    """Heavy-tailed: Student t, finite but with very large excursions."""
    def f(rng, n, D, g, h):
        return _f32(rng.standard_t(df, size=(n, D)) * np.float32(sigma))
    return f


def gen_outlier(D_out=None):
    """Gaussian with exactly one channel scaled up by 1e3 so it dominates."""
    def f(rng, n, D, g, h):
        x = rng.standard_normal((n, D))
        c = 0 if D_out is None else D_out
        x[:, c] *= 1000.0
        return _f32(x)
    return f


_CONST_VALUES = [
    -7.5, 0.0, -0.0, 3.25, 65504.0, -65504.0, 0.5, -1.125,
    1.0, -2.0, 1e-5, -1e-5, 123.456, -0.0625, 2.5, 7.0,
]


def gen_all_constant(values=None):
    """Every channel constant (min == max), a different constant per channel."""
    vals = _CONST_VALUES if values is None else values
    def f(rng, n, D, g, h):
        x = np.empty((n, D), dtype=np.float32)
        for c in range(D):
            x[:, c] = np.float32(vals[c % len(vals)])
        return x
    return f


def gen_mixed_const():
    """Even channels constant, odd channels Gaussian: both arms in one slice."""
    def f(rng, n, D, g, h):
        x = _f32(rng.standard_normal((n, D)))
        for c in range(0, D, 2):
            x[:, c] = np.float32(_CONST_VALUES[c % len(_CONST_VALUES)])
        return x
    return f


def gen_nan():
    def f(rng, n, D, g, h):
        x = _f32(rng.standard_normal((n, D)))
        x[n // 2, D // 3] = np.float32("nan")
        return x
    return f


def gen_inf():
    def f(rng, n, D, g, h):
        x = _f32(rng.standard_normal((n, D)))
        x[n // 2, D // 3] = np.float32("inf")
        if D > 1:
            x[0, 1] = np.float32("-inf")
        return x
    return f


def gen_literal(rows):
    """A fully literal slice; must already be (n, D)."""
    arr = _f32(rows)
    def f(rng, n, D, g, h):
        assert arr.shape == (n, D), (arr.shape, (n, D))
        return arr.copy()
    return f


def transform(inner, fn):
    def f(rng, n, D, g, h):
        return _f32(fn(inner(rng, n, D, g, h)))
    return f


class Case:
    __slots__ = ("name", "G", "D", "K", "heads", "groups", "valid", "make",
                 "corrupt", "expect")

    def __init__(self, name, G, D, K, heads, groups, valid, make, corrupt=None,
                 expect=None):
        self.name = name
        self.G, self.D, self.K = int(G), int(D), int(K)
        self.heads, self.groups = int(heads), int(groups)
        self.valid = [int(v) for v in valid]
        assert len(self.valid) == self.groups
        assert all(1 <= v <= self.G for v in self.valid)
        self.make = make
        self.corrupt = corrupt or (0, 0, 0, 0)
        # Optional self-check: ("enc", code) means every slice must fail to
        # encode with `code`; ("dec", code) means encode succeeds everywhere and
        # decode fails with `code`.  This makes the "named for the reason it
        # fails" property an assertion instead of a comment.
        self.expect = expect


def build_cases():
    cases = []

    def add(name, G, D, K, heads, groups, valid, make, corrupt=None, expect=None):
        cases.append(Case(name, G, D, K, heads, groups, valid, make, corrupt,
                          expect))

    # ------------------------------------------------------------------
    # Spec default geometry G=128, D=128, K_boost=32
    # ------------------------------------------------------------------
    add("default_gauss_K32", 128, 128, 32, 2, 2, [128, 96], gen_gauss(0.5))
    add("default_heavy_tail", 128, 128, 32, 1, 1, [128], gen_heavy(2.0, 0.3))
    add("default_outlier_channel", 128, 128, 32, 1, 1, [128], gen_outlier())
    add("default_all_constant", 128, 128, 32, 1, 2, [128, 128], gen_all_constant())
    add("default_mixed_const", 128, 128, 32, 1, 1, [128], gen_mixed_const())
    add("default_neg_zero_const", 128, 128, 32, 1, 1, [128],
        gen_all_constant([-0.0, 0.0, -3.5, 0.0, -0.0, 1.5]))
    add("default_boost_0", 128, 128, 0, 1, 1, [128], gen_gauss(1.0))
    add("default_boost_1", 128, 128, 1, 1, 1, [128], gen_gauss(1.0))
    add("default_boost_127", 128, 128, 127, 1, 1, [128], gen_gauss(1.0))
    add("default_boost_D", 128, 128, 128, 1, 1, [128], gen_gauss(1.0))
    add("default_nan_input", 128, 128, 32, 2, 1, [128], gen_nan(),
        expect=("enc", rk.ERR_NONFINITE_INPUT))
    add("default_inf_input", 128, 128, 32, 2, 1, [128], gen_inf(),
        expect=("enc", rk.ERR_NONFINITE_INPUT))
    add("default_dc_offset", 128, 128, 32, 1, 1, [128],
        gen_scaled_gauss(30.0, 1.0))
    # Large DC offset relative to the channel spread: z = -min/s overflows FP16
    # (|z| > 65504) even though every input value is an ordinary number.
    add("err_zero_point_overflow", 128, 128, 32, 1, 1, [128],
        gen_scaled_gauss(1000.0, 0.01), expect=("enc", rk.ERR_NONFINITE_PARAM))

    # Every valid-token count for G=128 (W = 8, last word partial at n % 16).
    for n in range(1, 129):
        add("default_partial_n%03d" % n, 128, 128, 32, 1, 1, [n], gen_gauss(1.0))

    # ------------------------------------------------------------------
    # Odd geometry G=17, D=4, K_boost=2 (G not divisible by 16, W = 2)
    # ------------------------------------------------------------------
    add("odd_gauss_multi", 17, 4, 2, 2, 3, [17, 5, 1], gen_gauss(1.0))
    add("odd_heavy", 17, 4, 2, 1, 1, [17], gen_heavy(1.0))
    add("odd_outlier", 17, 4, 2, 1, 1, [17], gen_outlier(D_out=1))
    add("odd_all_constant", 17, 4, 2, 1, 1, [17], gen_all_constant())
    add("odd_boost_0", 17, 4, 0, 1, 1, [17], gen_gauss(1.0))
    add("odd_boost_1", 17, 4, 1, 1, 1, [17], gen_gauss(1.0))
    add("odd_boost_3", 17, 4, 3, 1, 1, [17], gen_gauss(1.0))
    add("odd_boost_D", 17, 4, 4, 1, 1, [17], gen_gauss(1.0))
    for n in range(1, 18):
        add("odd_partial_n%02d" % n, 17, 4, 2, 2, 1, [n], gen_gauss(1.0))

    # ------------------------------------------------------------------
    # Other geometries: W = 1, W = 2 with full groups, tiny D
    # ------------------------------------------------------------------
    add("g16_W1", 16, 8, 3, 2, 2, [16, 16], gen_gauss(1.0))
    add("g16_partial_W1", 16, 8, 3, 1, 1, [9], gen_gauss(1.0))
    add("g32_W2", 32, 8, 3, 2, 2, [32, 7], gen_gauss(1.0))
    add("g4_tiny", 4, 2, 1, 1, 1, [4], gen_gauss(1.0))
    add("g4_D1", 4, 1, 1, 2, 1, [4], gen_gauss(1.0))
    add("g8_D3_K0", 8, 3, 0, 1, 1, [8], gen_gauss(1.0))
    add("g1_single_token", 1, 4, 2, 1, 1, [1], gen_gauss(1.0))
    add("g5_W1_partial", 5, 3, 1, 2, 2, [5, 2], gen_gauss(1.0))

    # ------------------------------------------------------------------
    # Boundary fixtures: values that sit on a 2-bit code or a ranking edge
    # ------------------------------------------------------------------

    # Ties that survive the stored-parameter path.  The code is computed with
    # the FP16-stored (scale, zero), so a tie only exists if IF16(s) and
    # IF16(z) are exact.  Here s = 1 and z = 1 exactly, so w = x + 1 lands on
    # .5 for x in {-0.5, 1.5}: round-half-to-even must give 0 and 2.
    add("tie_half_even_L3", 8, 2, 0, 1, 1, [8],
        gen_literal([[-1.0, 0.0],
                     [2.0, 1.0],
                     [0.5, 0.25],
                     [-0.5, 0.5],
                     [1.5, 0.75],
                     [0.0, 1.0],
                     [1.0, 0.5],
                     [-1.0, 0.0]]))

    # Same test on the promoted L=15 path: channel 0 spans [0,15] so s15 = 1
    # exactly and z = -0.0, leaving codes at 0.5, 7.5 and 14.5 on the boundary.
    # Channel 1 quantizes with zero error (L=3, s=1), so channel 0 is promoted.
    add("tie_half_even_L15", 8, 2, 1, 1, 1, [8],
        gen_literal([[0.0, 0.0],
                     [15.0, 1.0],
                     [0.5, 2.0],
                     [14.5, 3.0],
                     [7.5, 0.0],
                     [1.0, 1.0],
                     [14.0, 2.0],
                     [3.0, 3.0]]))

    # Every channel identical -> all scores tie exactly, so the promoted set is
    # the ascending prefix 0..K-1.
    _A = [0.0, 1.0, 0.3, 0.7, 0.0, 1.0, 0.3, 0.7]
    add("tie_topk_all_equal", 8, 8, 3, 1, 1, [8],
        gen_literal([[_A[t]] * 8 for t in range(8)]))

    # Channels 3 and 4 are identical and tie exactly at ranks K and K+1 for
    # K=4, so index 3 must be taken and 4 dropped.  Channel 2 is strictly worse
    # and channel 5 strictly better, so the tie really is on the boundary.
    _chan = [[v * k for v in _A] for k in (5.0, 3.5, 2.0)]
    _chan += [_A, _A]
    _chan += [[v * 0.25 for v in _A] for _ in range(3)]
    add("tie_topk_boundary", 8, 8, 4, 1, 1, [8],
        gen_literal([[_chan[c][t] for c in range(8)] for t in range(8)]))

    # FP16 rounding of (scale, zero) changes a 2-bit code: with min/max below,
    # the exact binary32 scale gives code 1 and the stored FP16 scale gives 2.
    _flip_rows = [
        [7.368547439575195, 0.0, -1.0, 0.0],
        [7.730659008026123, 0.0, 1.0, 0.0],
        [7.48640775680542, 0.0, 1.0, 0.0],
        [7.442162036895752, 0.0, 1.0, 0.0],
        [7.373505115509033, 0.0, 1.0, 0.0],
        [7.549269199371338, 0.0, 1.0, 0.0],
        [7.5, 0.0, 1.0, 0.0],
        [7.4, 0.0, 1.0, 0.0],
    ]
    add("fp16_code_flip", 8, 4, 1, 1, 1, [8], gen_literal(_flip_rows))

    # FP16 rounding of (scale, zero) changes the top-K ranking: with exact
    # binary32 parameters channel 1 has the larger error, with the stored FP16
    # parameters it is channel 0.
    _rank_rows = [
        [0.6875, -1.5],
        [-2.375, 2.25],
        [2.625, 2.6875],
        [-3.125, -0.5625],
        [1.4375, -1.375],
        [-1.375, 2.0],
        [3.125, -0.9375],
    ]
    add("fp16_rank_flip", 8, 2, 1, 1, 1, [7], gen_literal(_rank_rows))

    # Scale becomes an FP16 subnormal (still nonzero, so no error).
    add("fp16_subnormal_scale", 8, 2, 1, 1, 1, [8],
        gen_literal([[0.0, 1.0], [1e-4, 1.5], [5e-5, 2.0], [2.5e-5, 2.5],
                     [7.5e-5, 3.0], [0.0, 1.0], [1.25e-4, 1.5], [6e-5, 2.0]]))

    # Mixed +0.0 / -0.0 inside one constant channel: min == max numerically but
    # the two signs are different bit patterns.  This probes which occurrence
    # the implementation keeps (see AMBIGUITIES).
    add("signed_zero_probe", 4, 2, 1, 1, 1, [4],
        gen_literal([[0.0, 1.0], [-0.0, 2.0], [0.0, 3.0], [-0.0, 4.0]]))

    # ------------------------------------------------------------------
    # Documented failures
    # ------------------------------------------------------------------

    # max - min = 6e-8: the binary32 scale (2e-8) is nonzero but rounds to zero
    # in FP16, while z = -0.0 stays finite, so the failure is ERR_ZERO_SCALE.
    add("err_zero_scale", 4, 2, 1, 1, 1, [4],
        gen_literal([[0.0, 1.0], [6e-8, 1.5], [0.0, 2.0], [0.0, 2.5]]),
        expect=("enc", rk.ERR_ZERO_SCALE))

    def _tiny_first_channel(x):
        # Column 0 alternates between +0.0 and 6e-8, so min != max but
        # (max-min)/3 rounds to zero in FP16.
        x = x.copy()
        x[:, 0] = np.where(x[:, 0] > 0, np.float32(6e-8), np.float32(0.0))
        return x
    add("err_zero_scale_odd", 17, 4, 2, 1, 1, [17],
        transform(gen_gauss(1.0), _tiny_first_channel),
        expect=("enc", rk.ERR_ZERO_SCALE))

    # max - min overflows binary32: 3e38 - (-3e38) = Inf -> non-finite parameter.
    add("err_nonfinite_param_range", 4, 2, 1, 1, 1, [4],
        gen_literal([[-3e38, 1.0], [3e38, 1.5], [0.0, 2.0], [1.0, 2.5]]),
        expect=("enc", rk.ERR_NONFINITE_PARAM))

    # A constant that is finite in binary32 but overflows FP16.
    add("err_const_f16_overflow", 4, 2, 1, 1, 1, [4],
        gen_literal([[1e6, 1.0], [1e6, 1.5], [1e6, 2.0], [1e6, 2.5]]),
        expect=("enc", rk.ERR_NONFINITE_PARAM))
    add("err_const_f16_overflow_neg", 4, 2, 1, 1, 1, [4],
        gen_literal([[-70000.0, 1.0], [-70000.0, 1.5],
                     [-70000.0, 2.0], [-70000.0, 2.5]]),
        expect=("enc", rk.ERR_NONFINITE_PARAM))

    # ------------------------------------------------------------------
    # Deliberate decode corruption: exactly one documented failure each
    # ------------------------------------------------------------------
    add("corrupt_bad_index", 8, 4, 2, 1, 1, [8], gen_gauss(1.0),
        corrupt=(1, 0, 4, 0), expect=("dec", rk.ERR_BAD_INDEX))
    add("corrupt_scale_inf", 8, 4, 2, 1, 1, [8], gen_gauss(1.0),
        corrupt=(2, 0, 0, 0x7C00), expect=("dec", rk.ERR_NONFINITE_PARAM))
    add("corrupt_zero_inf", 8, 4, 2, 1, 1, [8], gen_gauss(1.0),
        corrupt=(2, 0, 1, 0x7C00), expect=("dec", rk.ERR_NONFINITE_PARAM))
    add("corrupt_scale_nan", 8, 4, 2, 1, 1, [8], gen_gauss(1.0),
        corrupt=(2, 1, 0, 0x7E00), expect=("dec", rk.ERR_NONFINITE_PARAM))

    return cases


# ---------------------------------------------------------------------------
# Encoding a whole case (all groups/heads) with the Python reference
# ---------------------------------------------------------------------------


def _sample_offsets(layout, groups, heads):
    last_g, last_h = groups - 1, heads - 1
    out = []
    probes = [
        ("dense", last_g, last_h, layout.D - 1, layout.W - 1),
        ("dense", 0, 0, 0, 0),
        ("sparse", last_g, last_h, layout.K - 1, layout.W - 1),
        ("index", last_g, last_h, layout.K - 1, 0),
        ("param", last_g, last_h, layout.D - 1, 1),
        ("param", 0, 0, 0, 0),
    ]
    for kind, g, h, a, b in probes:
        try:
            if kind == "dense":
                out.append(layout.dense_byte_offset(groups, heads, g, h, a, b))
            elif kind == "sparse":
                out.append(layout.sparse_byte_offset(groups, heads, g, h, a, b))
            elif kind == "index":
                out.append(layout.index_byte_offset(groups, heads, g, h, a))
            else:
                out.append(layout.param_byte_offset(groups, heads, g, h, a, b))
        except rk.KittyErr:
            out.append(OFF_REJECTED)
    return out


def apply_corruption(corrupt, dense, sparse, indices, params):
    kind, a, b, c = corrupt
    if kind == 0:
        return dense, sparse, indices, params
    dense = dense.copy()
    sparse = sparse.copy()
    indices = indices.copy()
    params = params.copy()
    if kind == 1:
        if indices.size and a < indices.size:
            indices[a] = np.uint32(b)
    elif kind == 2:
        if a < params.shape[0]:
            params[a, b] = np.uint16(c)
    else:
        raise AssertionError("bad corrupt kind %d" % kind)
    return dense, sparse, indices, params


def run_case(case, seed):
    """Return (layout, x_by_slice, per-slice results) for one case."""
    rng = np.random.default_rng(seed)
    layout = rk.Layout(case.G, case.D, case.K)
    x_by_slice = []
    for g in range(case.groups):
        row = []
        for h in range(case.heads):
            row.append(case.make(rng, case.valid[g], case.D, g, h))
        x_by_slice.append(row)

    results = []
    for g in range(case.groups):
        grow = []
        for h in range(case.heads):
            x = x_by_slice[g][h]
            if x.shape != (case.valid[g], case.D):
                raise AssertionError("%s: generator produced %r for %r"
                                     % (case.name, x.shape,
                                        (case.valid[g], case.D)))
            rec = {}
            try:
                enc = rk.encode_slice(layout, x, group=g)
            except rk.KittyErr as e:
                rec.update(enc=e.code, dec=rk.ERR_NOT_RUN, err=e)
                grow.append(rec)
                continue
            rec["enc"] = rk.OK
            d, s, i, p = apply_corruption(case.corrupt, enc.dense, enc.sparse,
                                          enc.indices, enc.params)
            rec.update(dense=d, sparse=s, indices=i, params=p, err=None)
            try:
                rec["y"] = rk.decode_slice(layout, d, s, i, p, case.valid[g])
                rec["dec"] = rk.OK
            except rk.KittyErr as e:
                rec["dec"] = e.code
                rec["dec_err"] = e
            grow.append(rec)
        results.append(grow)
    return layout, x_by_slice, results


def check_expectations(cases, generated):
    """The named failure cases must fail for the reason in their name."""
    problems = []
    for case, (_, _, results) in zip(cases, generated):
        if case.expect is None:
            continue
        where, code = case.expect
        for g, row in enumerate(results):
            for h, rec in enumerate(row):
                if where == "enc":
                    if rec["enc"] != code:
                        problems.append("%s[g%d,h%d]: expected encode status %s, got %s"
                                        % (case.name, g, h, rk.status_name(code),
                                           rk.status_name(rec["enc"])))
                else:
                    if rec["enc"] != rk.OK:
                        problems.append("%s[g%d,h%d]: encode failed (%s) but the case "
                                        "expects a decode failure"
                                        % (case.name, g, h,
                                           rk.status_name(rec["enc"])))
                    elif rec["dec"] != code:
                        problems.append("%s[g%d,h%d]: expected decode status %s, got %s"
                                        % (case.name, g, h, rk.status_name(code),
                                           rk.status_name(rec["dec"])))
    if problems:
        raise SystemExit("case self-check failed:\n  " + "\n  ".join(problems))


def check_fixture_properties(cases, generated):
    """Boundary fixtures must actually be load-bearing for what they name."""
    by_name = {c.name: (c, gen) for c, gen in zip(cases, generated)}
    problems = []

    def stored_scores(x):
        """The L=3 score the encoder ranks on: FP16-stored parameters."""
        mn, mx = rk._channel_minmax(x)
        s, z = rk._l3_params(mn, mx)
        s = rk.f16_read(rk.f16_bits(s))
        z = rk.f16_read(rk.f16_bits(z))
        return rk._score_from_stored(x, s, z, mn == mx)

    # fp16_code_flip: the stored FP16 scale must move a 2-bit code that the
    # exact binary32 scale put on the other side of a rounding boundary.
    case, (layout, xs, res) = by_name["fp16_code_flip"]
    x = xs[0][0]
    mn, mx = rk._channel_minmax(x)
    s32, z32 = rk._l3_params(mn, mx)
    s16 = rk.f16_read(rk.f16_bits(s32))
    z16 = rk.f16_read(rk.f16_bits(z32))
    q32 = rk._quantize_codes(x, s32, z32, np.full(case.D, 3, np.float32))
    q16 = rk._quantize_codes(x, s16, z16, np.full(case.D, 3, np.float32))
    if not np.any(q32 != q16):
        problems.append("fp16_code_flip: FP16 rounding of (scale, zero) changes "
                        "no code, so the case is not load-bearing")
    del layout, res

    # fp16_rank_flip: exact binary32 parameters rank the two channels the other
    # way round from the stored FP16 parameters.
    case, (layout, xs, res) = by_name["fp16_rank_flip"]
    x = xs[0][0]
    mn, mx = rk._channel_minmax(x)
    const = mn == mx
    s32, z32 = rk._l3_params(mn, mx)
    sc32 = rk._score_from_stored(x, s32, z32, const)
    s16 = rk.f16_read(rk.f16_bits(s32))
    z16 = rk.f16_read(rk.f16_bits(z32))
    sc16 = rk._score_from_stored(x, s16, z16, const)
    if (sc32[0] < sc32[1]) == (sc16[0] < sc16[1]):
        problems.append("fp16_rank_flip: exact and stored parameters rank the "
                        "same way (%r vs %r), so the case is not load-bearing"
                        % (sc32.tolist(), sc16.tolist()))
    del layout, res

    # tie_topk_all_equal: every score must tie bit-exactly, and the promoted set
    # must be the ascending prefix.
    case, (layout, xs, res) = by_name["tie_topk_all_equal"]
    sc = stored_scores(xs[0][0])
    if not np.all(sc == sc[0]):
        problems.append("tie_topk_all_equal: scores are not all equal: %r"
                        % sc.tolist())
    got = res[0][0]["indices"].tolist()
    want = list(range(case.K))
    if got != want:
        problems.append("tie_topk_all_equal: indices %r, expected %r" % (got, want))
    del layout

    # tie_topk_boundary: ranks K-1 and K must tie bit-exactly with strictly
    # worse/better neighbours, so the tie-break decides which one is promoted.
    case, (layout, xs, res) = by_name["tie_topk_boundary"]
    sc = stored_scores(xs[0][0])
    if not (sc[3] == sc[4] and sc[2] > sc[3] and sc[4] > sc[5]):
        problems.append("tie_topk_boundary: no exact tie on the K boundary: %r"
                        % sc.tolist())
    got = res[0][0]["indices"].tolist()
    if got != [0, 1, 2, 3]:
        problems.append("tie_topk_boundary: indices %r, expected [0, 1, 2, 3] "
                        "(index 3 must win the tie over 4)" % (got,))
    del layout

    # tie_half_even_L3 / _L15: the stored parameters must leave at least one
    # value exactly on a .5 boundary, and ties-to-even must differ from
    # ties-away-from-zero there.  (The earlier version of this fixture used a
    # channel that got promoted, which replaced s = 1 with s = 0.2 and destroyed
    # the tie - the case was named for an effect it no longer produced.)
    for name in ("tie_half_even_L3", "tie_half_even_L15"):
        case, (layout, xs, res) = by_name[name]
        x = xs[0][0]
        enc = rk.encode_slice(layout, x)
        levels = np.full(case.D, 3, dtype=np.float32)
        for c in np.asarray(enc.indices, dtype=np.int64):
            levels[c] = np.float32(15.0)
        with np.errstate(all="ignore"):
            q_even = rk._quantize_codes(x, enc.scale, enc.zero, levels)
            w = x / enc.scale + enc.zero
            q_away = np.clip(np.floor(w + np.float32(0.5)), np.float32(0.0), levels)
        if not np.any(q_even != q_away):
            problems.append("%s: no value sits on a .5 boundary under the stored "
                            "parameters, so ties-to-even is not exercised" % name)
        if not np.any(np.isfinite(w) & (np.abs(w - np.floor(w) - np.float32(0.5)) == 0)):
            problems.append("%s: no exact half-integer occurrence found" % name)
        del res

    if problems:
        raise SystemExit("fixture self-check failed:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# Binary container writers
# ---------------------------------------------------------------------------


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")

    def u32(self, v):
        self.f.write(struct.pack("<I", int(v) & 0xFFFFFFFF))

    def u64(self, v):
        self.f.write(struct.pack("<Q", int(v) & 0xFFFFFFFFFFFFFFFF))

    def raw(self, b):
        self.f.write(b)

    def name(self, s):
        b = s.encode("ascii")
        self.u32(len(b))
        self.raw(b)

    def u32s(self, a):
        self.raw(np.ascontiguousarray(a, dtype="<u4").tobytes())

    def u16s(self, a):
        self.raw(np.ascontiguousarray(a, dtype="<u2").tobytes())

    def f32s(self, a):
        self.raw(np.ascontiguousarray(a, dtype="<f4").tobytes())

    def close(self):
        self.f.close()


def write_cases(path, cases, generated):
    with open(path, "wb") as f:
        buf = bytearray()
        buf += CASES_MAGIC
        buf += struct.pack("<I", len(cases))
        for case, (layout, x_by_slice, _) in zip(cases, generated):
            nb = case.name.encode("ascii")
            buf += struct.pack("<I", len(nb)) + nb
            buf += struct.pack("<IIIII", case.G, case.D, case.K, case.heads,
                               case.groups)
            buf += struct.pack("<%dI" % case.groups, *case.valid)
            flat = np.concatenate([x.reshape(-1) for row in x_by_slice for x in row])
            buf += np.ascontiguousarray(flat, dtype="<f4").tobytes()
            kind, a, b, c = case.corrupt
            buf += struct.pack("<IIII", kind, a, b, c)
        f.write(bytes(buf))


def write_ref(path, cases, generated):
    w = Writer(path)
    try:
        w.raw(OUT_MAGIC)
        w.u32(len(cases))
        for case, (layout, x_by_slice, results) in zip(cases, generated):
            w.name(case.name)
            w.u32(case.G)
            w.u32(case.D)
            w.u32(case.K)
            w.u32(case.heads)
            w.u32(case.groups)
            for v in case.valid:
                w.u32(v)
            w.u32(layout.W)
            sizes = layout.sizes(case.groups, case.heads)
            w.u64(layout.dense_bytes_slice)
            w.u64(layout.sparse_bytes_slice)
            w.u64(layout.indices_bytes_slice)
            w.u64(layout.param_bytes_slice)
            for key in ("dense_bytes", "sparse_bytes", "indices_bytes",
                        "params_bytes", "total_bytes"):
                w.u64(sizes[key])
            for off in _sample_offsets(layout, case.groups, case.heads):
                w.u64(off)
            for g in range(case.groups):
                for h in range(case.heads):
                    rec = results[g][h]
                    w.u32(rec["enc"])
                    if rec["enc"] != rk.OK:
                        continue
                    w.u32s(rec["dense"].reshape(-1))
                    w.u32s(rec["sparse"].reshape(-1))
                    w.u32s(rec["indices"].reshape(-1))
                    w.u16s(rec["params"].reshape(-1))
                    w.u32(rec["dec"])
                    if rec["dec"] == rk.OK:
                        w.f32s(rec["y"].reshape(-1))
    finally:
        w.close()


def build_and_write(outdir):
    os.makedirs(outdir, exist_ok=True)
    cases = build_cases()

    generated = []
    for idx, case in enumerate(cases):
        generated.append(run_case(case, 1000 + idx))

    check_expectations(cases, generated)
    check_fixture_properties(cases, generated)

    cases_path = os.path.join(outdir, "cases.bin")
    ref_path = os.path.join(outdir, "ref.bin")
    write_cases(cases_path, cases, generated)
    write_ref(ref_path, cases, generated)
    return cases_path, ref_path, cases, generated


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out"),
                    help="output directory for cases.bin and ref.bin")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv[1:])

    cases_path, ref_path, cases, generated = build_and_write(args.out)
    if not args.quiet:
        n_err = 0
        n_dec_err = 0
        for name, (layout, _, results) in zip([c.name for c in cases], generated):
            for row in results:
                for rec in row:
                    if rec["enc"] != rk.OK:
                        n_err += 1
                    elif rec["dec"] != rk.OK:
                        n_dec_err += 1
        print("cases:      %d" % len(cases))
        print("slices:     %d" % sum(c.heads * c.groups for c in cases))
        print("encode err: %d   decode err: %d" % (n_err, n_dec_err))
        print("wrote %s" % cases_path)
        print("wrote %s" % ref_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
