#!/usr/bin/env python3
"""Independent Python/NumPy reference implementation of the Kitty KV 2-bit format.

This file was written from the written contract only:

  * specs/KITTY-KV-SPEC.md   ("Quantization contract", "Cache lifecycle")
  * specs/KITTY-IMPL-PLAN.md ("Layout contract", "Decisions", Phase B)
  * kitty/kitty_format.h     (the comment block is the format contract)

The C++ implementation (kitty_quant.cpp, kitty_dequant.cpp) and its tests were
deliberately not read.  Where the written sources are ambiguous the reading
chosen here is recorded in AMBIGUITIES at the bottom of this file and reported
by dump_ref.py / compare.py, so a disagreement is traceable to a reading rather
than silently "fixed" on one side.

Arithmetic rules (IMPL-PLAN decision 6, header "Conformance requirements"):

  * every named operation is IEEE binary32, round-to-nearest-even;
  * no FMA, no reassociation: each multiply / add below is its own NumPy
    float32 operation on float32 inputs;
  * squared error accumulates in ascending valid-token order, one rounded
    multiply (d*d) and one rounded add per token;
  * FP16 parameter stores round to nearest even and are read back as binary32
    before they are used for encoding, decoding or scoring;
  * the 2-bit code rounds to an integer with round-half-to-even.

Python float (float64) is never used for an intermediate value the contract
puts in binary32.  NumPy scalars/arrays are pinned to np.float32.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Status codes - same numbering as kitty::Status in kitty/kitty_format.h
# ---------------------------------------------------------------------------

OK = 0
ERR_INVALID_ARG = 1
ERR_OVERFLOW = 2
ERR_NONFINITE_INPUT = 3
ERR_NONFINITE_PARAM = 4
ERR_ZERO_SCALE = 5
ERR_BAD_INDEX = 6
ERR_UNSUPPORTED_FPENV = 7
ERR_ALLOC_FAILED = 8
ERR_NOT_RUN = 0xFFFFFFFF  # dump-file sentinel: decode not attempted

STATUS_NAMES = {
    OK: "ok",
    ERR_INVALID_ARG: "invalid argument",
    ERR_OVERFLOW: "size overflow",
    ERR_NONFINITE_INPUT: "non-finite input",
    ERR_NONFINITE_PARAM: "non-finite stored parameter",
    ERR_ZERO_SCALE: "zero stored scale",
    ERR_BAD_INDEX: "bad boost index",
    ERR_UNSUPPORTED_FPENV: "fp environment is not round-to-nearest",
    ERR_ALLOC_FAILED: "allocation failed",
    ERR_NOT_RUN: "not run",
}


def status_name(code: int) -> str:
    return STATUS_NAMES.get(code, "unknown(%d)" % code)


# ---------------------------------------------------------------------------
# Format limits (header "Format limits")
# ---------------------------------------------------------------------------

MAX_GROUP_TOKENS = 1 << 20
MAX_HEAD_DIM = 1 << 20

_U64_MAX = (1 << 64) - 1


class KittyErr(Exception):
    """A status code plus the failure context the header's Error struct carries."""

    def __init__(self, code, message="", group=-1, channel=-1, slot=-1):
        super().__init__(message or status_name(code))
        self.code = int(code)
        self.message = message
        self.group = int(group)
        self.channel = int(channel)
        self.slot = int(slot)

    def __str__(self):
        ctx = []
        if self.group >= 0:
            ctx.append("group=%d" % self.group)
        if self.channel >= 0:
            ctx.append("channel=%d" % self.channel)
        if self.slot >= 0:
            ctx.append("slot=%d" % self.slot)
        where = (" [" + ", ".join(ctx) + "]") if ctx else ""
        return "%s: %s%s" % (status_name(self.code), self.message, where)


def _mul_checked(a: int, b: int) -> int:
    """size_t product with the overflow check the plan requires."""
    r = a * b
    if r > _U64_MAX:
        raise KittyErr(ERR_OVERFLOW, "%d * %d overflows size_t" % (a, b))
    return r


def _add_checked(a: int, b: int) -> int:
    r = a + b
    if r > _U64_MAX:
        raise KittyErr(ERR_OVERFLOW, "%d + %d overflows size_t" % (a, b))
    return r


# ---------------------------------------------------------------------------
# FP16 (IEEE binary16) store and re-read
#
# Conversion is NumPy's IEEE binary16 cast, i.e. a single round-to-nearest-even
# from the exact binary32 value.  (f32 -> f64 -> f16 would double-round and is
# never used here.)  No NaN payload is ever produced: non-finite inputs and
# non-finite parameters are rejected before a store matters.
# ---------------------------------------------------------------------------


def f16_bits(values) -> np.ndarray:
    """binary32 -> binary16 bit patterns, round-to-nearest-even."""
    a = np.ascontiguousarray(values, dtype=np.float32)
    with np.errstate(all="ignore"):
        h = a.astype(np.float16)
    return np.ascontiguousarray(h).view(np.uint16).copy()


def f16_read(bits) -> np.ndarray:
    """binary16 bit patterns -> binary32 values (exact widening)."""
    b = np.ascontiguousarray(bits, dtype=np.uint16)
    with np.errstate(all="ignore"):
        return b.view(np.float16).astype(np.float32)


# ---------------------------------------------------------------------------
# Layout (plan "Layout contract", header comment block "Layout")
# ---------------------------------------------------------------------------


class Layout:
    """Derived geometry for one (group, head) slice; mirrors kitty::Layout.

    Element strides, per-slice element counts and per-slice byte sizes are
    exactly those written in the header:

        W = ceil(G / 16)
        dense    uint32 [group][head][channel][word]   D * W words
        sparse   uint32 [group][head][slot][word]      K * W words
        indices  uint32 [group][head][slot]            K entries
        params   uint16 [group][head][channel][2]      2 * D fields
    """

    def __init__(self, group_tokens, head_dim, boost):
        G, D, K = int(group_tokens), int(head_dim), int(boost)
        if not (1 <= G <= MAX_GROUP_TOKENS):
            raise KittyErr(ERR_INVALID_ARG, "group_tokens %d outside [1, 2^20]" % G)
        if not (1 <= D <= MAX_HEAD_DIM):
            raise KittyErr(ERR_INVALID_ARG, "head_dim %d outside [1, 2^20]" % D)
        if not (0 <= K <= D):
            raise KittyErr(ERR_INVALID_ARG, "boost %d outside [0, head_dim]" % K)
        self.G = G
        self.D = D
        self.K = K
        self.W = (G + 15) // 16  # words_per_channel

        self.dense_words_slice = _mul_checked(D, self.W)
        self.sparse_words_slice = _mul_checked(K, self.W)
        self.indices_slice = K
        self.param_fields_slice = _mul_checked(2, D)

        self.dense_bytes_slice = _mul_checked(self.dense_words_slice, 4)
        self.sparse_bytes_slice = _mul_checked(self.sparse_words_slice, 4)
        self.indices_bytes_slice = _mul_checked(self.indices_slice, 4)
        self.param_bytes_slice = _mul_checked(self.param_fields_slice, 2)

    def __repr__(self):
        return "Layout(G=%d, D=%d, K=%d, W=%d)" % (self.G, self.D, self.K, self.W)

    def group_count(self, valid_tokens):
        """ceil(valid / G), with valid_tokens >= 0."""
        v = int(valid_tokens)
        if v < 0:
            raise KittyErr(ERR_INVALID_ARG, "negative token count")
        return 0 if v == 0 else (v + self.G - 1) // self.G

    def sizes(self, groups, heads):
        """Full [group][head] plane sizes, including the checked total.

        Planes are separate allocations; `total` is what a caller must reserve
        in total.  Mirrors kitty::Sizes.
        """
        g, h = int(groups), int(heads)
        if h < 1:
            raise KittyErr(ERR_INVALID_ARG, "heads must be >= 1")
        if g < 0:
            raise KittyErr(ERR_INVALID_ARG, "groups must be >= 0")
        gl = _mul_checked(g, h)
        dense = _mul_checked(self.dense_bytes_slice, gl)
        sparse = _mul_checked(self.sparse_bytes_slice, gl)
        indices = _mul_checked(self.indices_bytes_slice, gl)
        params = _mul_checked(self.param_bytes_slice, gl)
        total = dense
        for part in (sparse, indices, params):
            total = _add_checked(total, part)
        return {
            "dense_bytes": dense,
            "sparse_bytes": sparse,
            "indices_bytes": indices,
            "params_bytes": params,
            "total_bytes": total,
        }

    def _slice_base(self, groups, heads, group, head):
        if not (0 <= group < groups):
            raise KittyErr(ERR_INVALID_ARG, "group %d outside [0,%d)" % (group, groups))
        if not (0 <= head < heads):
            raise KittyErr(ERR_INVALID_ARG, "head %d outside [0,%d)" % (head, heads))
        return group * heads + head

    def dense_byte_offset(self, groups, heads, group, head, channel, word):
        if not (0 <= channel < self.D):
            raise KittyErr(ERR_INVALID_ARG, "channel out of range")
        if not (0 <= word < self.W):
            raise KittyErr(ERR_INVALID_ARG, "word out of range")
        base = _mul_checked(self._slice_base(groups, heads, group, head),
                            self.dense_bytes_slice)
        idx = _mul_checked(_mul_checked(channel, self.W) + int(word), 4)
        return _add_checked(base, idx)

    def sparse_byte_offset(self, groups, heads, group, head, slot, word):
        if self.K == 0:
            raise KittyErr(ERR_INVALID_ARG, "no boost slot when K_boost == 0")
        if not (0 <= slot < self.K):
            raise KittyErr(ERR_INVALID_ARG, "slot out of range")
        if not (0 <= word < self.W):
            raise KittyErr(ERR_INVALID_ARG, "word out of range")
        base = _mul_checked(self._slice_base(groups, heads, group, head),
                            self.sparse_bytes_slice)
        idx = _mul_checked(_mul_checked(slot, self.W) + int(word), 4)
        return _add_checked(base, idx)

    def index_byte_offset(self, groups, heads, group, head, slot):
        if self.K == 0:
            raise KittyErr(ERR_INVALID_ARG, "no boost slot when K_boost == 0")
        if not (0 <= slot < self.K):
            raise KittyErr(ERR_INVALID_ARG, "slot out of range")
        base = _mul_checked(self._slice_base(groups, heads, group, head),
                            self.indices_bytes_slice)
        return _add_checked(base, _mul_checked(int(slot), 4))

    def param_byte_offset(self, groups, heads, group, head, channel, field):
        if not (0 <= channel < self.D):
            raise KittyErr(ERR_INVALID_ARG, "channel out of range")
        if not (0 <= field < 2):
            raise KittyErr(ERR_INVALID_ARG, "param field out of range")
        base = _mul_checked(self._slice_base(groups, heads, group, head),
                            self.param_bytes_slice)
        idx = _mul_checked(_mul_checked(channel, 2) + int(field), 2)
        return _add_checked(base, idx)


# ---------------------------------------------------------------------------
# Phase 1 helpers: statistics, stored parameters, score
# ---------------------------------------------------------------------------


def _channel_minmax(x):
    """FP32 channel min/max over valid tokens, ascending token order.

    Written as an explicit ascending fold so a tie between +0.0 and -0.0 keeps
    the first token (the natural reading of `if (x[t] < mn) mn = x[t]`).
    """
    n, D = x.shape
    mn = x[0].copy()
    mx = x[0].copy()
    for t in range(1, n):
        xt = x[t]
        mn = np.where(xt < mn, xt, mn).astype(np.float32)
        mx = np.where(xt > mx, xt, mx).astype(np.float32)
    return mn, mx


def _l3_params(mn, mx):
    """Exact FP32 (scale, zero) of the L=3 candidate: s=(max-min)/L, z=-min/s.

    Returns raw binary32 values.  Division by zero only happens for constant
    channels, whose parameters are replaced by the constant convention.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s = (mx - mn) / np.float32(3.0)
        z = (-mn) / s
    return np.asarray(s, dtype=np.float32), np.asarray(z, dtype=np.float32)


def _quantize_codes(x, s, z, levels, constant_mask=None):
    """q = clamp(roundEven(x/s_stored + z_stored), 0, L) in binary32.

    x: (n, D); s, z: (D,) stored-and-reread values; levels: (D,) as 3 or 15.
    Two rounded binary32 operations (divide, add), then round-half-to-even,
    then clamp.  Constant channels have s == 0 and are forced to q = 0 by the
    caller; their division is masked out here so no NaN reaches the cast.
    """
    n, D = x.shape
    s = np.asarray(s, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    levels = np.asarray(levels, dtype=np.float32)
    if constant_mask is None:
        constant_mask = np.zeros(D, dtype=bool)
    live = ~constant_mask
    q = np.zeros((n, D), dtype=np.float32)
    if live.any():
        xs = x[:, live]
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            y = xs / s[live]
            w = y + z[live]
            r = np.rint(w)  # ties to even, float32 result
            r = np.clip(r, np.float32(0.0), levels[live])
            q[:, live] = np.asarray(r, dtype=np.float32)
    return q


def _score_from_stored(x, s, z, constant_mask):
    """FP32 squared reconstruction error of the stored L=3 parameter set.

    d = x - ((q - z) * s), error = sum over valid tokens in ascending order of
    one rounded multiply d*d and one rounded add.  A constant channel scores
    exactly 0 by the format definition (header, "Very short groups", states that
    for a 1-token group, where every channel is constant, every score is exactly
    zero even though the stored constant is the FP16 rounding of the token).
    """
    n, D = x.shape
    score = np.zeros(D, dtype=np.float32)
    live = ~constant_mask
    if not live.any():
        return score
    q = _quantize_codes(x, s, z, np.full(D, 3, dtype=np.float32), constant_mask)
    sl = s[live]
    zl = z[live]
    xs = x[:, live]
    for t in range(n):
        recon = (q[t, live] - zl) * sl           # subtract, then multiply
        d = xs[t] - recon
        e = d * d
        score[live] = score[live] + e            # one rounded add
    return np.asarray(score, dtype=np.float32)


# ---------------------------------------------------------------------------
# Encode
# ---------------------------------------------------------------------------


class EncodedSlice:
    """The four planes of one (group, head) slice."""

    __slots__ = ("dense", "sparse", "indices", "params", "scale", "zero", "codes")

    def __init__(self, dense, sparse, indices, params, scale, zero, codes):
        self.dense = dense        # (D, W) uint32
        self.sparse = sparse      # (K, W) uint32
        self.indices = indices    # (K,)   uint32, descending score / ascending index
        self.params = params      # (D, 2) uint16: [scale, zero-or-constant]
        self.scale = scale        # (D,) float32, read back from params
        self.zero = zero          # (D,) float32, read back from params
        self.codes = codes        # (n, D) uint32 q values actually packed


def _pack_plane(codes, rows, W):
    """Bit-split packing: word w holds tokens 16w..16w+15, token i at bits 2i..2i+1.

    `codes` is (n, rows) and each row contributes the same 2-bit plane; tokens
    at or beyond n stay zero, which is the required deterministic padding.
    """
    n = codes.shape[0]
    out = np.zeros((rows, W), dtype=np.uint32)
    for w in range(W):
        lo = 16 * w
        hi = min(16 * w + 16, n)
        acc = np.zeros(rows, dtype=np.uint32)
        for i in range(hi - lo):
            acc = acc | ((codes[lo + i] & np.uint32(3)) << np.uint32(2 * i))
        out[:, w] = acc
    return out


def encode_slice(layout: Layout, x, group=0) -> EncodedSlice:
    """Encode n valid rows (token-major x[t*D + c]) of one (group, head) slice.

    Validation order (all of it happens before anything is produced):

      1. shape / parameter validity                      -> ERR_INVALID_ARG
      2. any non-finite input value (ascending channel)   -> ERR_NONFINITE_INPUT
      3. per-channel stored parameter check, ascending
         channel: non-finite stored field              -> ERR_NONFINITE_PARAM
                  nonconstant channel with stored s==0 -> ERR_ZERO_SCALE
    """
    G, D, K, W = layout.G, layout.D, layout.K, layout.W
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != D:
        raise KittyErr(ERR_INVALID_ARG, "input must be (n, %d)" % D)
    n = int(x.shape[0])
    if not (1 <= n <= G):
        raise KittyErr(ERR_INVALID_ARG, "n_tokens %d outside [1, %d]" % (n, G))

    bad = ~np.isfinite(x)
    if bad.any():
        t, c = np.argwhere(bad)[0]
        raise KittyErr(ERR_NONFINITE_INPUT,
                       "non-finite input at token %d channel %d" % (t, c),
                       group=group, channel=int(c))

    mn, mx = _channel_minmax(x)
    constant = np.asarray(mn == mx)

    # --- L=3 candidate, FP16-stored, read back (ranking uses these) ----------
    s3, z3 = _l3_params(mn, mx)
    s3_bits = f16_bits(s3)
    z3_bits = f16_bits(z3)
    s3 = f16_read(s3_bits)      # stored value, read back as binary32
    z3 = f16_read(z3_bits)

    # Stored-parameter validation for the L=3 set, ascending channel.  Every
    # nonconstant channel stores an L=3 or L=15 pair; an L=3 pair that is
    # non-finite or whose scale underflowed to zero cannot be repaired by
    # promotion (s15 = s3/5 is smaller and z15 = 5*z3 is larger in magnitude),
    # so rejecting here never rejects a channel that promotion would have saved.
    badp = ~np.isfinite(s3) | ~np.isfinite(z3)
    badz = (~constant) & (s3 == np.float32(0.0))
    for c in range(D):
        if constant[c]:
            continue
        if badp[c]:
            raise KittyErr(ERR_NONFINITE_PARAM,
                           "stored L=3 parameter of channel %d is not finite" % c,
                           group=group, channel=c)
        if badz[c]:
            raise KittyErr(ERR_ZERO_SCALE,
                           "channel %d is nonconstant but stored scale is 0" % c,
                           group=group, channel=c)

    score = _score_from_stored(x, s3, z3, constant)

    # --- deterministic top-K: error descending, ties by ascending channel ----
    # Stable ascending argsort on -score is exactly that total order.
    order = np.argsort(np.asarray(-score, dtype=np.float32), kind="stable")
    promoted = np.asarray(order[:K], dtype=np.int64)
    is_promoted = np.zeros(D, dtype=bool)
    is_promoted[promoted] = True

    # --- final stored parameters: L=15 for promoted, L=3 otherwise ----------
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s15 = (mx - mn) / np.float32(15.0)
        z15 = (-mn) / s15
    s15_bits = f16_bits(s15)
    z15_bits = f16_bits(z15)
    s15 = f16_read(s15_bits)
    z15 = f16_read(z15_bits)

    params = np.zeros((D, 2), dtype=np.uint16)
    scale = np.zeros(D, dtype=np.float32)
    zero = np.zeros(D, dtype=np.float32)
    levels = np.full(D, 3, dtype=np.float32)

    for c in range(D):
        if constant[c]:
            # Constant channel: scale = 0, second field carries the constant.
            cb = f16_bits(np.asarray([mn[c]], dtype=np.float32))[0]
            if not np.isfinite(f16_read(np.asarray([cb], dtype=np.uint16))[0]):
                raise KittyErr(ERR_NONFINITE_PARAM,
                               "constant channel %d has non-finite FP16 value" % c,
                               group=group, channel=c)
            params[c, 0] = np.uint16(0)     # +0.0
            params[c, 1] = cb
        else:
            if is_promoted[c]:
                sb, zb = s15_bits[c], z15_bits[c]
                sv, zv = s15[c], z15[c]
                levels[c] = np.float32(15.0)
            else:
                sb, zb = s3_bits[c], z3_bits[c]
                sv, zv = s3[c], z3[c]
            # The L=3 pair was already validated; only a promoted channel can
            # still fail here (its L=15 scale underflowing to zero).
            if not np.isfinite(sv) or not np.isfinite(zv):
                raise KittyErr(ERR_NONFINITE_PARAM,
                               "stored parameter of channel %d is not finite" % c,
                               group=group, channel=c)
            if sv == 0.0:
                raise KittyErr(ERR_ZERO_SCALE,
                               "channel %d is nonconstant but stored scale is 0" % c,
                               group=group, channel=c)
            params[c, 0] = sb
            params[c, 1] = zb
        scale[c] = f16_read(np.asarray([params[c, 0]], dtype=np.uint16))[0]
        zero[c] = f16_read(np.asarray([params[c, 1]], dtype=np.uint16))[0]

    # --- codes ---------------------------------------------------------------
    q = _quantize_codes(x, scale, zero, levels, constant)
    codes = np.asarray(q, dtype=np.uint32)

    # --- bit-split packing, zero padded to the full G-token layout -----------
    dense = _pack_plane(codes, D, W)
    if K:
        # Sparse plane is indexed by boost slot: column j of codes[:, promoted]
        # is slot j, so the same packer produces [slot][word].
        sparse_bits = (codes[:, promoted] >> np.uint32(2)) & np.uint32(3)
        sparse = _pack_plane(sparse_bits, K, W)
        indices = np.asarray(promoted, dtype=np.uint32)
    else:
        sparse = np.zeros((0, W), dtype=np.uint32)
        indices = np.zeros((0,), dtype=np.uint32)

    return EncodedSlice(dense, sparse, indices, params, scale, zero, codes)


# ---------------------------------------------------------------------------
# Decode (branchless format: q = (sparse << 2) | dense; constant arm on s == 0)
# ---------------------------------------------------------------------------


def decode_slice(layout: Layout, dense, sparse, indices, params, n_tokens):
    """Decode n valid rows of one (group, head) slice.

    Validation before any output, in this order (see AMBIGUITIES):

      1. every stored parameter field finite          -> ERR_NONFINITE_PARAM
      2. every boost index in [0, D)                  -> ERR_BAD_INDEX

    Then, per token and channel:

        q      = (uint32(sparse_word >> shift) << 2) | (dense_word >> shift & 3)
        result = (s == 0) ? constant_field : (float(q) - z) * s

    `sparse_word` is 0 for an unboosted channel, which makes the boost bit
    implicit and lets the same expression serve both cases.
    """
    G, D, K, W = layout.G, layout.D, layout.K, layout.W
    n = int(n_tokens)
    if not (1 <= n <= G):
        raise KittyErr(ERR_INVALID_ARG, "n_tokens %d outside [1, %d]" % (n, G))

    dense = np.ascontiguousarray(dense, dtype=np.uint32).reshape(D, W)
    if K:
        sparse = np.ascontiguousarray(sparse, dtype=np.uint32).reshape(K, W)
        indices = np.ascontiguousarray(indices, dtype=np.uint32).reshape(K)
    else:
        sparse = np.zeros((0, W), dtype=np.uint32)
        indices = np.zeros((0,), dtype=np.uint32)
    params = np.ascontiguousarray(params, dtype=np.uint16).reshape(D, 2)

    pv = f16_read(params)  # (D, 2) binary32
    bad = ~np.isfinite(pv)
    if bad.any():
        c = int(np.argwhere(bad)[0][0])
        raise KittyErr(ERR_NONFINITE_PARAM,
                       "stored parameter of channel %d is not finite" % c, channel=c)
    if K:
        bad_idx = np.argwhere(indices >= np.uint32(D))
        if bad_idx.size:
            s = int(bad_idx[0][0])
            raise KittyErr(ERR_BAD_INDEX,
                           "boost index %d >= head_dim %d" % (int(indices[s]), D),
                           slot=s)

    scale = np.asarray(pv[:, 0], dtype=np.float32)
    zero = np.asarray(pv[:, 1], dtype=np.float32)
    is_const = scale == np.float32(0.0)

    slot_of = np.full(D, -1, dtype=np.int64)
    for k in range(K):
        slot_of[int(indices[k])] = k
    promoted_ch = np.where(slot_of >= 0)[0]
    promoted_slot = slot_of[promoted_ch]

    out = np.empty((n, D), dtype=np.float32)
    for t in range(n):
        w = t >> 4
        sh = (t & 15) * 2
        dq = (dense[:, w] >> np.uint32(sh)) & np.uint32(3)
        if K:
            sq = np.zeros(D, dtype=np.uint32)
            sq[promoted_ch] = (sparse[promoted_slot, w] >> np.uint32(sh)) & np.uint32(3)
            q = (sq << np.uint32(2)) | dq
        else:
            q = dq
        affine = (np.asarray(q, dtype=np.float32) - zero) * scale
        out[t] = np.where(is_const, zero, affine)
    return out


# ---------------------------------------------------------------------------
# Notes on ambiguity
#
# Every entry below is a place where the written contract admits two reasonable
# readings.  The reading this reference implements is stated; a byte mismatch
# against the C++ core in one of these areas is an ambiguity finding, not
# automatically a defect on either side.
# ---------------------------------------------------------------------------

AMBIGUITIES = {
    "constant_score": (
        "A channel whose valid-token min == max is 'constant' and its 2-bit score "
        "is exactly 0.0, not sum((x - f16(x))^2). Read from the header's "
        "'Very short groups' note: for 1 valid token every channel is constant, "
        "'Every score is exactly 0', and the stored constant is the FP16 rounding "
        "of that token - so the score is defined, not measured."
    ),
    "constant_field_source": (
        "For a constant channel the second field is f16 of the constant value "
        "(min == max).  With mixed +0.0/-0.0 in one channel min and max are equal "
        "as numbers but differ in sign bit; this reference keeps the first "
        "occurrence, matching an ascending `if (x[t] < mn)` fold.  Mixed signed "
        "zeros are reported separately by the probe case."
    ),
    "zero_point_signed_zero": (
        "z = -min/s is read with unary negation, so min == +0.0 and s > 0 produce "
        "z = -0.0 (bits 0x8000).  Writing `(0 - min)/s` would produce +0.0 "
        "(bits 0x0000) and a one-bit parameter difference with identical "
        "arithmetic.  The spec's formula `z=-min/s` is read literally."
    ),
    "stored_scale_zero_sign": (
        "The constant convention's scale is stored as +0.0 (bits 0x0000).  -0.0 "
        "would decode identically (s == 0 is true for both) but differ in bytes."
    ),
    "param_error_precedence": (
        "Per channel, a non-finite stored field is reported before a zero scale. "
        "Across channels, the lowest channel index wins.  When a group has both "
        "hazard classes on different channels, the reported code can differ "
        "between implementations that both validate correctly; no case in the "
        "matrix mixes the two classes."
    ),
    "decode_validation_order": (
        "decode validates all parameters (ERR_NONFINITE_PARAM) before boost "
        "indices (ERR_BAD_INDEX).  The header fixes only 'before writing "
        "anything', not the order between the two classes; no corruption case "
        "triggers both."
    ),
    "duplicate_indices": (
        "The encoder must emit distinct indices ('Require 32 distinct indices'). "
        "Decode does not reject duplicates; this reference's channel->slot map "
        "keeps the highest slot, while a linear find_slot keeps the first.  No "
        "case emits or corrupts to a duplicate, so the difference is unreachable "
        "in the matrix."
    ),
    "unpromoted_l15_unchecked": (
        "Only the parameters actually stored are validated: an unpromoted "
        "channel's L=15 candidate is never computed, so it cannot fail the flush. "
        "The plan's 'then FP16-round every parameter' is read as 'every parameter "
        "that is stored'."
    ),
}
