#!/usr/bin/env python3
"""Diff the independent Python reference against the C++ core, byte for byte.

Runs dump_ref.py and the dump_cpp binary (unless --no-run), parses ref.bin and
cpp.bin, and reports PASS/FAIL per case plus a summary.  Exits non-zero on any
mismatch.

Acceptance (Phase B):
  * packed bytes identical for every case both accept;
  * reconstruction agreement within 1e-6 where values are finite;
  * every adversarial case either matches or fails with the same documented
    status code.

A mismatch is *not* repaired here: this program only reports, and names the
first differing element so the divergence can be diagnosed as a spec ambiguity,
a Python bug or a C++ defect.

Boost selection scope: ref_kitty.py ranks by reconstruction error only, so
dump_cpp.cpp pins the subject to ReconstructionError.  The production default
(Magnitude) is not compared here; kitty_tests' magnitude golden covers the
ranking rule and the CPU/GPU byte-equality pack test covers the encoder.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys

import numpy as np

from ref_kitty import STATUS_NAMES

OK = 0
ERR_NOT_RUN = 0xFFFFFFFF
OFF_REJECTED = (1 << 64) - 1
TOL = 1e-6


class Reader:
    def __init__(self, data):
        self.d = data
        self.pos = 0

    def need(self, n):
        if self.pos + n > len(self.d):
            raise EOFError("unexpected end of file at %d (+%d)" % (self.pos, n))

    def raw(self, n):
        self.need(n)
        b = self.d[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self):
        self.need(4)
        (v,) = struct.unpack_from("<I", self.d, self.pos)
        self.pos += 4
        return v

    def u64(self):
        self.need(8)
        (v,) = struct.unpack_from("<Q", self.d, self.pos)
        self.pos += 8
        return v

    def name(self):
        n = self.u32()
        return self.raw(n).decode("ascii")

    def u32s(self, n):
        self.need(4 * n)
        a = np.frombuffer(self.d, dtype="<u4", count=n, offset=self.pos).copy()
        self.pos += 4 * n
        return a

    def u16s(self, n):
        self.need(2 * n)
        a = np.frombuffer(self.d, dtype="<u2", count=n, offset=self.pos).copy()
        self.pos += 2 * n
        return a

    def f32s(self, n):
        self.need(4 * n)
        a = np.frombuffer(self.d, dtype="<f4", count=n, offset=self.pos).copy()
        self.pos += 4 * n
        return a


def parse_out(path):
    with open(path, "rb") as f:
        data = f.read()
    r = Reader(data)
    magic = r.raw(8)
    if magic != b"KITTYO01":
        raise SystemExit("%s: bad magic %r" % (path, magic))
    ncases = r.u32()
    cases = []
    for _ in range(ncases):
        c = {}
        c["name"] = r.name()
        c["G"] = r.u32()
        c["D"] = r.u32()
        c["K"] = r.u32()
        c["heads"] = r.u32()
        c["groups"] = r.u32()
        c["valid"] = [r.u32() for _ in range(c["groups"])]
        W = r.u32()
        c["W"] = W
        c["slices"] = [r.u64() for _ in range(4)]
        c["planes"] = [r.u64() for _ in range(5)]
        c["offs"] = [r.u64() for _ in range(6)]
        recs = []
        for g in range(c["groups"]):
            for h in range(c["heads"]):
                rec = {"enc": r.u32()}
                if rec["enc"] == OK:
                    D, K, n = c["D"], c["K"], c["valid"][g]
                    rec["dense"] = r.u32s(D * W)
                    rec["sparse"] = r.u32s(K * W)
                    rec["indices"] = r.u32s(K)
                    rec["params"] = r.u16s(2 * D)
                    rec["dec"] = r.u32()
                    if rec["dec"] == OK:
                        rec["y"] = r.f32s(n * D)
                recs.append(rec)
        c["recs"] = recs
        cases.append(c)
    if r.pos != len(data):
        raise SystemExit("%s: %d trailing bytes" % (path, len(data) - r.pos))
    return cases


def first_diff_u32(a, b):
    if a.shape != b.shape:
        return "shape %r vs %r" % (a.shape, b.shape)
    neq = np.nonzero(a != b)[0]
    if neq.size == 0:
        return None
    i = int(neq[0])
    return "index %d: ref 0x%08x cpp 0x%08x (%d of %d words differ)" % (
        i, int(a[i]), int(b[i]), int(neq.size), a.size)


def first_diff_u16(a, b):
    if a.shape != b.shape:
        return "shape %r vs %r" % (a.shape, b.shape)
    neq = np.nonzero(a != b)[0]
    if neq.size == 0:
        return None
    i = int(neq[0])
    return "field %d (channel %d, %s): ref 0x%04x cpp 0x%04x (%d of %d differ)" % (
        i, i // 2, "scale" if i % 2 == 0 else "zero/constant",
        int(a[i]), int(b[i]), int(neq.size), a.size)


def compare_case(ref, cpp):
    """Return (ok, list_of_problem_strings, stats)."""
    problems = []
    stats = {"slices": 0, "enc_ok": 0, "enc_err": 0, "dec_err": 0,
             "bytes_equal": 0, "max_abs": 0.0, "bit_equal": True}

    if ref["name"] != cpp["name"]:
        return False, ["case name mismatch: ref %r cpp %r" % (ref["name"], cpp["name"])], stats
    for key in ("G", "D", "K", "heads", "groups", "valid", "W"):
        if ref[key] != cpp[key]:
            problems.append("%s: ref %r cpp %r" % (key, ref[key], cpp[key]))
    for key in ("slices", "planes", "offs"):
        if ref[key] != cpp[key]:
            problems.append("%s: ref %r cpp %r" % (key, ref[key], cpp[key]))

    n = len(ref["recs"])
    if len(cpp["recs"]) != n:
        problems.append("slice count: ref %d cpp %d" % (n, len(cpp["recs"])))
        return False, problems, stats

    for i in range(n):
        g, h = divmod(i, ref["heads"])
        a, b = ref["recs"][i], cpp["recs"][i]
        stats["slices"] += 1
        if a["enc"] != b["enc"]:
            problems.append("g%d h%d enc_status: ref %s cpp %s"
                            % (g, h, a["enc"], b["enc"]))
            continue
        if a["enc"] != OK:
            stats["enc_err"] += 1
            continue
        stats["enc_ok"] += 1
        detail = None
        for plane in ("dense", "sparse", "indices", "params"):
            fn = first_diff_u16 if plane == "params" else first_diff_u32
            d = fn(a[plane], b[plane])
            if d is not None:
                detail = "%s %s" % (plane, d)
                break
        if detail is None:
            stats["bytes_equal"] += 1
        else:
            problems.append("g%d h%d packed bytes: %s" % (g, h, detail))

        if a["dec"] != b["dec"]:
            problems.append("g%d h%d dec_status: ref %s cpp %s" % (g, h, a["dec"], b["dec"]))
            continue
        if a["dec"] != OK:
            stats["dec_err"] += 1
            continue
        ya, yb = a["y"], b["y"]
        if ya.shape != yb.shape:
            problems.append("g%d h%d decoded shape %r vs %r" % (g, h, ya.shape, yb.shape))
            continue
        bits_equal = np.array_equal(ya.view(np.uint32), yb.view(np.uint32))
        stats["bit_equal"] = stats["bit_equal"] and bool(bits_equal)
        finite = np.isfinite(ya) & np.isfinite(yb)
        if finite.any():
            diff = np.abs(ya[finite].astype(np.float64) - yb[finite].astype(np.float64))
            m = float(diff.max())
        else:
            m = 0.0
            neq = np.nonzero(ya.view(np.uint32) != yb.view(np.uint32))[0]
            if neq.size:
                problems.append("g%d h%d decoded non-finite values differ at index %d"
                                % (g, h, int(neq[0])))
        stats["max_abs"] = max(stats["max_abs"], m)
        if m > TOL:
            i_bad = int(np.argmax(np.abs(ya.astype(np.float64) - yb.astype(np.float64))))
            problems.append(
                "g%d h%d decoded max|diff| = %.3e > %.0e at token %d channel %d "
                "(ref %.9g, cpp %.9g)"
                % (g, h, m, TOL, i_bad // ref["D"], i_bad % ref["D"],
                   float(ya.reshape(-1)[i_bad]), float(yb.reshape(-1)[i_bad])))
        elif not bits_equal and problems == []:
            # Above tolerance is the acceptance rule; note bit differences only.
            pass

    return (not problems), problems, stats


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "out"))
    ap.add_argument("--exe", default=os.path.join(here, "..", "build", "dump_cpp.exe"))
    ap.add_argument("--no-run", action="store_true",
                    help="compare the existing cases.bin/ref.bin/cpp.bin only")
    args = ap.parse_args(argv[1:])

    out = args.out
    if not args.no_run:
        print("$ python dump_ref.py --out %s" % out)
        r = subprocess.run([sys.executable, os.path.join(here, "dump_ref.py"),
                            "--out", out], check=False)
        if r.returncode != 0:
            print("dump_ref.py failed (exit %d)" % r.returncode)
            return r.returncode
        cases_bin = os.path.join(out, "cases.bin")
        cpp_bin = os.path.join(out, "cpp.bin")
        print("$ %s %s %s" % (os.path.abspath(args.exe), cases_bin, cpp_bin))
        r = subprocess.run([os.path.abspath(args.exe), cases_bin, cpp_bin], check=False)
        if r.returncode != 0:
            print("dump_cpp failed (exit %d)" % r.returncode)
            return r.returncode

    ref_cases = parse_out(os.path.join(out, "ref.bin"))
    cpp_cases = parse_out(os.path.join(out, "cpp.bin"))

    if len(ref_cases) != len(cpp_cases):
        print("case count mismatch: ref %d cpp %d" % (len(ref_cases), len(cpp_cases)))
        return 1

    print()
    print("%-34s %s" % ("case", "result"))
    print("-" * 78)
    nfail = 0
    tot = {"cases": 0, "slices": 0, "enc_ok": 0, "enc_err": 0, "dec_err": 0,
           "bytes_equal": 0, "max_abs": 0.0, "bit_equal": True}
    enc_hist = {}
    dec_hist = {}
    failures = []
    for ref, cpp in zip(ref_cases, cpp_cases):
        ok, problems, st = compare_case(ref, cpp)
        tot["cases"] += 1
        for k in ("slices", "enc_ok", "enc_err", "dec_err", "bytes_equal"):
            tot[k] += st[k]
        tot["max_abs"] = max(tot["max_abs"], st["max_abs"])
        tot["bit_equal"] = tot["bit_equal"] and st["bit_equal"]
        for rec in ref["recs"]:
            enc_hist[rec["enc"]] = enc_hist.get(rec["enc"], 0) + 1
            if rec["enc"] == OK:
                dec_hist[rec["dec"]] = dec_hist.get(rec["dec"], 0) + 1
        if ok:
            print("%-34s PASS" % ref["name"])
        else:
            nfail += 1
            print("%-34s FAIL" % ref["name"])
            for p in problems:
                print("    %s" % p)
            failures.append((ref["name"], problems))

    print()
    print("= compare summary " + "=" * 60)
    print("cases:                 %d" % tot["cases"])
    print("slices:                %d" % tot["slices"])
    print("  encoded ok:          %d" % tot["enc_ok"])
    print("  encode rejected:     %d" % tot["enc_err"])
    print("  decode rejected:     %d" % tot["dec_err"])
    print("  packed bytes equal:  %d of %d encoded slices"
          % (tot["bytes_equal"], tot["enc_ok"]))
    print("max |decoded diff|:    %.3e (tolerance %.0e)" % (tot["max_abs"], TOL))
    print("decoded bits equal:    %s" % ("yes" if tot["bit_equal"] else "no"))
    print("mismatched cases:      %d" % nfail)
    print("encode statuses:       " + ", ".join(
        "%s=%d" % (STATUS_NAMES.get(k, str(k)), v)
        for k, v in sorted(enc_hist.items())))
    print("decode statuses:       " + ", ".join(
        "%s=%d" % (STATUS_NAMES.get(k, str(k)), v)
        for k, v in sorted(dec_hist.items())))
    if nfail:
        print("failed: " + ", ".join(n for n, _ in failures))
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
