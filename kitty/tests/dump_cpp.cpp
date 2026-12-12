// dump_cpp.cpp - emit the C++ core's packed bytes and decoded values for the
// cases written by dump_ref.py, in the same container format as ref.bin.
//
// The file format is documented at the top of dump_ref.py; it is mirrored here
// exactly.  This program deliberately uses only the public contract in
// kitty_format.h (make_layout, layout_sizes, slice_planes, the byte-offset
// helpers, encode_group, decode_group) so the comparison exercises the core's
// public surface rather than its internals.

#include "kitty_format.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char kCasesMagic[8] = {'K', 'I', 'T', 'T', 'Y', 'C', '0', '1'};
const char kOutMagic[8] = {'K', 'I', 'T', 'T', 'Y', 'O', '0', '1'};
const uint64_t kOffRejected = ~0ull;

struct Reader {
    const std::vector<uint8_t>& buf;
    size_t pos = 0;
    bool ok = true;

    explicit Reader(const std::vector<uint8_t>& b) : buf(b) {}

    bool need(size_t n) {
        if (pos + n > buf.size()) {
            ok = false;
            return false;
        }
        return true;
    }
    uint32_t u32() {
        uint32_t v = 0;
        if (!need(4)) return 0;
        std::memcpy(&v, &buf[pos], 4);
        pos += 4;
        return v;
    }
    void raw(void* dst, size_t n) {
        if (!need(n)) return;
        std::memcpy(dst, &buf[pos], n);
        pos += n;
    }
};

bool read_file(const char* path, std::vector<uint8_t>* out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    if (n < 0) {
        std::fclose(f);
        return false;
    }
    std::fseek(f, 0, SEEK_SET);
    out->resize(static_cast<size_t>(n));
    size_t got = n ? std::fread(out->data(), 1, static_cast<size_t>(n), f) : 0;
    std::fclose(f);
    return got == static_cast<size_t>(n);
}

struct Writer {
    std::FILE* f = nullptr;
    explicit Writer(std::FILE* file) : f(file) {}
    void u32(uint32_t v) { std::fwrite(&v, 4, 1, f); }
    void u64(uint64_t v) { std::fwrite(&v, 8, 1, f); }
    void raw(const void* p, size_t n) {
        if (n) std::fwrite(p, 1, n, f);
    }
    void name(const std::string& s) {
        u32(static_cast<uint32_t>(s.size()));
        raw(s.data(), s.size());
    }
};

struct CaseInput {
    std::string name;
    uint32_t G = 0, D = 0, K = 0, heads = 0, groups = 0;
    std::vector<uint32_t> valid;
    std::vector<float> x;
    uint32_t corrupt_kind = 0, ca = 0, cb = 0, cc = 0;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s cases.bin out.bin\n", argv[0]);
        return 2;
    }

    std::vector<uint8_t> in;
    if (!read_file(argv[1], &in)) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    Reader r(in);
    char magic[8];
    r.raw(magic, 8);
    if (!r.ok || std::memcmp(magic, kCasesMagic, 8) != 0) {
        std::fprintf(stderr, "bad cases magic\n");
        return 2;
    }
    const uint32_t ncases = r.u32();

    std::FILE* fout = std::fopen(argv[2], "wb");
    if (!fout) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 2;
    }
    Writer w(fout);
    w.raw(kOutMagic, 8);
    w.u32(ncases);

    uint32_t written = 0;
    for (uint32_t ci = 0; ci < ncases; ++ci) {
        CaseInput c;
        uint32_t name_len = r.u32();
        if (!r.need(name_len)) break;
        c.name.assign(reinterpret_cast<const char*>(&in[r.pos]), name_len);
        r.pos += name_len;
        c.G = r.u32();
        c.D = r.u32();
        c.K = r.u32();
        c.heads = r.u32();
        c.groups = r.u32();
        c.valid.resize(c.groups);
        for (uint32_t g = 0; g < c.groups; ++g) c.valid[g] = r.u32();
        size_t total_vals = 0;
        for (uint32_t g = 0; g < c.groups; ++g)
            total_vals += static_cast<size_t>(c.valid[g]) * c.heads * c.D;
        c.x.resize(total_vals);
        r.raw(c.x.data(), total_vals * sizeof(float));
        c.corrupt_kind = r.u32();
        c.ca = r.u32();
        c.cb = r.u32();
        c.cc = r.u32();
        if (!r.ok) break;

        kitty::Params p;
        p.group_tokens = c.G;
        p.head_dim = c.D;
        p.boost = c.K;
        // The Python reference ranks boost channels by reconstruction error only,
        // so the subject must use the same rule; Params defaults to magnitude.
        // Comparing the defaults would compare two different encoders.
        p.boost_selection = kitty::BoostSelection::ReconstructionError;
        kitty::Layout layout;
        kitty::Error err;
        kitty::Status st = kitty::make_layout(p, &layout, &err);
        if (st != kitty::OK) {
            std::fprintf(stderr, "case %s: make_layout failed: %s\n", c.name.c_str(),
                         kitty::status_name(st));
            std::fclose(fout);
            return 3;
        }
        kitty::Sizes sizes;
        st = kitty::layout_sizes(layout, c.groups, c.heads, &sizes, &err);
        if (st != kitty::OK) {
            std::fprintf(stderr, "case %s: layout_sizes failed: %s\n", c.name.c_str(),
                         kitty::status_name(st));
            std::fclose(fout);
            return 3;
        }

        // Full [group][head] allocation, one buffer per plane.  A zero-size
        // plane keeps a one-element dummy so no null pointer is ever formed.
        std::vector<uint32_t> dense(std::max<size_t>(1, sizes.dense_bytes / 4));
        std::vector<uint32_t> sparse(std::max<size_t>(1, sizes.sparse_bytes / 4));
        std::vector<uint32_t> idx(std::max<size_t>(1, sizes.indices_bytes / 4));
        std::vector<uint16_t> params(std::max<size_t>(1, sizes.params_bytes / 2));

        kitty::Planes planes;
        planes.dense = dense.data();
        planes.sparse = sparse.data();
        planes.indices = idx.data();
        planes.params = params.data();
        planes.groups = c.groups;
        planes.heads = c.heads;

        w.name(c.name);
        w.u32(c.G);
        w.u32(c.D);
        w.u32(c.K);
        w.u32(c.heads);
        w.u32(c.groups);
        for (uint32_t g = 0; g < c.groups; ++g) w.u32(c.valid[g]);
        w.u32(layout.words);
        w.u64(layout.dense_bytes_slice);
        w.u64(layout.sparse_bytes_slice);
        w.u64(layout.indices_bytes_slice);
        w.u64(layout.param_bytes_slice);
        w.u64(sizes.dense_bytes);
        w.u64(sizes.sparse_bytes);
        w.u64(sizes.indices_bytes);
        w.u64(sizes.params_bytes);
        w.u64(sizes.total_bytes);

        const uint32_t lg = c.groups - 1, lh = c.heads - 1;
        const uint32_t W = layout.words;
        uint64_t offs[6];
        size_t o = 0;
        {
            size_t v = 0;
            offs[o++] = kitty::dense_byte_offset(layout, planes, lg, lh, c.D - 1, W - 1,
                                                 &v, &err) == kitty::OK
                            ? v
                            : kOffRejected;
            offs[o++] = kitty::dense_byte_offset(layout, planes, 0, 0, 0, 0, &v, &err) ==
                                kitty::OK
                            ? v
                            : kOffRejected;
            offs[o++] = kitty::sparse_byte_offset(layout, planes, lg, lh, c.K - 1, W - 1,
                                                  &v, &err) == kitty::OK
                            ? v
                            : kOffRejected;
            offs[o++] = kitty::index_byte_offset(layout, planes, lg, lh, c.K - 1, &v,
                                                 &err) == kitty::OK
                            ? v
                            : kOffRejected;
            offs[o++] = kitty::param_byte_offset(layout, planes, lg, lh, c.D - 1, 1, &v,
                                                 &err) == kitty::OK
                            ? v
                            : kOffRejected;
            offs[o++] = kitty::param_byte_offset(layout, planes, 0, 0, 0, 0, &v, &err) ==
                                kitty::OK
                            ? v
                            : kOffRejected;
        }
        for (size_t i = 0; i < 6; ++i) w.u64(offs[i]);

        size_t x_base = 0;
        for (uint32_t g = 0; g < c.groups; ++g) {
            for (uint32_t h = 0; h < c.heads; ++h) {
                const uint32_t n = c.valid[g];
                kitty::Slice sl;
                st = kitty::slice_planes(layout, planes, g, h, &sl, &err);
                if (st != kitty::OK) {
                    std::fprintf(stderr, "case %s: slice_planes failed: %s\n",
                                 c.name.c_str(), kitty::status_name(st));
                    std::fclose(fout);
                    return 3;
                }
                const float* xp = c.x.data() + x_base;
                x_base += static_cast<size_t>(n) * c.D;

                kitty::Status enc = kitty::encode_group(layout, static_cast<int32_t>(g),
                                                        xp, n, sl, &err);
                w.u32(static_cast<uint32_t>(enc));
                if (enc != kitty::OK) continue;

                if (c.corrupt_kind == 1) {
                    if (c.K > 0 && c.ca < c.K) sl.indices[c.ca] = c.cb;
                } else if (c.corrupt_kind == 2) {
                    if (c.ca < c.D) sl.params[2 * c.ca + c.cb] = static_cast<uint16_t>(c.cc);
                }

                w.raw(sl.dense, layout.dense_bytes_slice);
                w.raw(sl.sparse, layout.sparse_bytes_slice);
                w.raw(sl.indices, layout.indices_bytes_slice);
                w.raw(sl.params, layout.param_bytes_slice);

                std::vector<float> y(static_cast<size_t>(n) * c.D);
                kitty::Status dec = kitty::decode_group(layout, sl, n, y.data(), &err);
                w.u32(static_cast<uint32_t>(dec));
                if (dec == kitty::OK) w.raw(y.data(), y.size() * sizeof(float));
            }
        }
        ++written;
    }

    std::fclose(fout);
    if (!r.ok || written != ncases) {
        std::fprintf(stderr, "input ended after %u of %u cases\n", written, ncases);
        return 2;
    }
    std::printf("wrote %u cases to %s\n", written, argv[2]);
    return 0;
}
