// Kitty Phase C, task C-2: prefill-only measurement harness.
//
// Loads the target GGUF on the stock Vulkan backend, decodes a fixed prompt in
// G-aligned slices, and for every completed group replaces the committed K rows
// in the F32 cache tensor with their Kitty reconstruction. Reports the three
// gates from specs/KITTY-PHASE-C-DESIGN.md:
//
//   1. in-situ reconstruction: write-back equals decode_group output bit for bit
//   2. attention equivalence: engine flash-attention output at one layer and one
//      query token versus an FP32 oracle over the same Q, K, V, mask and scale
//   3. quality: full-vocabulary KL of final-token logits against a stock run
//
// Nothing here modifies the engine or the kitty core. The kitty core is linked
// from its own sources; this file only calls its public API.
//
// Run:
//   kitty-check -m model.gguf --n 2048 --g 128 --boost 16

#include "llama.h"
#include "llama-kv-cache.h"

#include "ggml-backend.h"
#include "ggml-quants.h"

#include "kitty_format.h"
#include "kitty_ref_attn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// options
// ---------------------------------------------------------------------------

struct options {
    std::string model_path;
    std::string text_file;

    std::string cache_k  = "f32";  // K cache type: f32, f16, q5_1, q4_0 ...
    std::string cache_v  = "f32";  // V cache type
    std::string probe_k  = "";     // round-trip K rows through this format in the
                                   // F32 cache instead of Kitty: isolates the
                                   // format from the quantised-cache code path
    std::string ref_path;          // compare against logits saved by an earlier run
    std::string save_logits;       // write this run's reference logits here

    int n            = 2048;  // prompt length, multiple of G
    int g            = 128;   // Kitty group length
    int boost        = 16;    // standard Kitty; 32 is Kitty-Pro
    int n_gpu_layers = 999;
    int threads      = 12;

    int eval_stride  = 64;    // every eval_stride-th position gets logits
    int gate2_layer  = 0;     // model layer used for the attention spot-check
    int gate2_slice  = 1;     // slice whose attention is captured (1 = one packed group)

    bool no_pack     = false;  // control: read K rows but never write reconstructions back
    bool ref_only    = false;  // produce/save reference logits and stop
};

static const char * kDefaultText =
    "The quick brown fox jumps over the lazy dog. Packing a key cache into "
    "two-bit groups changes how a decoder attends to its own past, and the "
    "only honest way to find out how much it costs is to run the model and "
    "measure the divergence from the reference run. Attention is a weighted "
    "average over keys, so an error in a key becomes an error in a weight. "
    "A group of one hundred and twenty eight tokens is quantised together, "
    "which means its parameters may depend on tokens that arrive later in the "
    "same group; that breaks causality unless the group is only packed once it "
    "is complete. Until then every token in it stays raw. The tail of a prompt "
    "is therefore always raw, and a packed group is immutable for the lifetime "
    "of the sequence. This paragraph exists only to produce a stable, varied "
    "token stream long enough to fill two thousand and forty eight positions "
    "without needing an external corpus file. It is repeated as many times as "
    "necessary and then truncated. Reference implementations disagree in the "
    "last bits, so the comparison reports both a maximum absolute difference "
    "and a divergence measure over the full vocabulary. Nothing in this file "
    "is optimised; the point is to measure, not to ship. ";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

static void die(const std::string & msg) {
    std::fprintf(stderr, "kitty-check: fatal: %s\n", msg.c_str());
    std::exit(1);
}

// main() exits non-zero when a gate reported a failure.
static int g_failures = 0;

static std::string read_file(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    std::string out;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return out;
}

static const char * kCacheTypes = "f32|f16|q8_0|q5_1|q5_0|q4_1|q4_0";

// Shared by --cache-k, --cache-v, --probe-k and --help, so a name is advertised
// exactly when it is accepted.
static ggml_type parse_cache_type(const std::string & name) {
    if (name == "f32")  return GGML_TYPE_F32;
    if (name == "f16")  return GGML_TYPE_F16;
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q5_1") return GGML_TYPE_Q5_1;
    if (name == "q5_0") return GGML_TYPE_Q5_0;
    if (name == "q4_1") return GGML_TYPE_Q4_1;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    die("unknown cache type '" + name + "' (use " + kCacheTypes + ")");
    return GGML_TYPE_F32;
}

// Round-trip one cache row through the storage format of a real quantised
// cache. The KV cache quantises each row of ne[0] elements in blocks, so a row
// here is exactly what that cache would have kept. Used by --probe-k: the K
// error of e.g. q5_1 is injected into an F32 cache, on the same code path that
// Kitty uses, so the two can be compared without the quantised cache's
// different rope/store arithmetic.
static void probe_round_trip(ggml_type type, float * row, int64_t k,
                             std::vector<uint8_t> * scratch) {
    const int64_t blk = ggml_blck_size(type);
    if (k % blk != 0) die("probe-k: row length is not a multiple of the block size");
    scratch->resize((size_t) (k / blk) * ggml_type_size(type));

    switch (type) {
        case GGML_TYPE_F16:
            ggml_fp32_to_fp16_row(row, (ggml_fp16_t *) scratch->data(), k);
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) scratch->data(), row, k);
            break;
        case GGML_TYPE_Q8_0:
            quantize_row_q8_0_ref(row, (block_q8_0 *) scratch->data(), k);
            dequantize_row_q8_0((const block_q8_0 *) scratch->data(), row, k);
            break;
        case GGML_TYPE_Q5_1:
            quantize_row_q5_1_ref(row, (block_q5_1 *) scratch->data(), k);
            dequantize_row_q5_1((const block_q5_1 *) scratch->data(), row, k);
            break;
        case GGML_TYPE_Q5_0:
            quantize_row_q5_0_ref(row, (block_q5_0 *) scratch->data(), k);
            dequantize_row_q5_0((const block_q5_0 *) scratch->data(), row, k);
            break;
        case GGML_TYPE_Q4_1:
            quantize_row_q4_1_ref(row, (block_q4_1 *) scratch->data(), k);
            dequantize_row_q4_1((const block_q4_1 *) scratch->data(), row, k);
            break;
        case GGML_TYPE_Q4_0:
            quantize_row_q4_0_ref(row, (block_q4_0 *) scratch->data(), k);
            dequantize_row_q4_0((const block_q4_0 *) scratch->data(), row, k);
            break;
        default:
            die("probe-k: unsupported type " + std::string(ggml_type_name(type)));
    }
}

// Reference logits are stored so that every configuration can be measured
// against exactly the same baseline run, in a separate process if need be.
static const uint32_t kLogitMagic = 0x314C4B47u;  // "GKL1"

static void save_logits(const std::string & path,
                        const std::map<int, std::vector<float>> & logits, int n_vocab) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write " + path);
    const int32_t n_pos = (int32_t) logits.size();
    std::fwrite(&kLogitMagic, sizeof kLogitMagic, 1, f);
    std::fwrite(&n_vocab, sizeof n_vocab, 1, f);
    std::fwrite(&n_pos, sizeof n_pos, 1, f);
    for (const auto & kvp : logits) {
        const int32_t pos = kvp.first;
        std::fwrite(&pos, sizeof pos, 1, f);
        std::fwrite(kvp.second.data(), sizeof(float), (size_t) n_vocab, f);
    }
    std::fclose(f);
}

static void load_logits(const std::string & path,
                        std::map<int, std::vector<float>> * logits, int n_vocab) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    uint32_t magic = 0;
    int32_t stored_vocab = 0, n_pos = 0;
    if (std::fread(&magic, sizeof magic, 1, f) != 1 || magic != kLogitMagic)
        die("bad logits file " + path);
    if (std::fread(&stored_vocab, sizeof stored_vocab, 1, f) != 1 ||
        std::fread(&n_pos, sizeof n_pos, 1, f) != 1) {
        die("truncated logits file " + path);
    }
    if (stored_vocab != n_vocab) die("logits file vocabulary does not match the model");
    for (int i = 0; i < n_pos; ++i) {
        int32_t pos = 0;
        if (std::fread(&pos, sizeof pos, 1, f) != 1) die("truncated logits file " + path);
        std::vector<float> v((size_t) n_vocab);
        if (std::fread(v.data(), sizeof(float), (size_t) n_vocab, f) != (size_t) n_vocab)
            die("truncated logits file " + path);
        (*logits)[pos] = std::move(v);
    }
    std::fclose(f);
}

// Read the bytes covered by a (possibly strided) tensor view. ggml_nbytes is the
// stride-aware extent, and the backend copies linearly from tensor->data, which
// for a view is the underlying buffer position. The returned buffer is indexed
// with the tensor's own nb[].
static std::vector<uint8_t> read_tensor(ggml_tensor * t) {
    std::vector<uint8_t> out(ggml_nbytes(t));
    if (!out.empty()) ggml_backend_tensor_get(t, out.data(), 0, out.size());
    return out;
}

// A snapshot of a tensor's layout. The captured ggml_tensor objects belong to a
// per-decode graph context and are gone once the graph is reset, so only the
// metadata may outlive the capture.
struct tmeta {
    size_t nb0 = 0, nb1 = 0, nb2 = 0;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = {0, 0, 0, 0};
};

static tmeta meta_of(const ggml_tensor * t) {
    tmeta m;
    m.nb0 = t->nb[0]; m.nb1 = t->nb[1]; m.nb2 = t->nb[2];
    m.type = t->type;
    for (int i = 0; i < 4; ++i) m.ne[i] = t->ne[i];
    return m;
}

static inline float tensor_at(const std::vector<uint8_t> & buf, const tmeta & m,
                              int i0, int i1, int i2) {
    const size_t off = (size_t) i0 * m.nb0 + (size_t) i1 * m.nb1 + (size_t) i2 * m.nb2;
    if (m.type == GGML_TYPE_F16) {
        ggml_fp16_t h;
        std::memcpy(&h, buf.data() + off, sizeof h);
        return ggml_fp16_to_fp32(h);
    }
    float v;
    std::memcpy(&v, buf.data() + off, sizeof v);
    return v;
}

static inline uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// ---------------------------------------------------------------------------
// gate 2 capture: the flash-attention node of one layer, from the live graph
// ---------------------------------------------------------------------------

struct capture_state {
    bool armed = false;
    bool asking = false;
    bool done  = false;
    int  target_layer = 0;
    int  seen = 0;    // flash-attn nodes asked since arming
    int  total = 0;

    int  n_tokens = 0;
    int  n_kv = 0;
    int  n_heads_q = 0;
    int  n_heads_kv = 0;
    int  head_dim = 0;
    float scale = 0.0f;
    bool has_rows = false;

    std::vector<uint8_t> q, k, v, out;
    tmeta q_m, k_m, v_m, o_m;
};

static bool capture_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * c = static_cast<capture_state *>(ud);
    if (!c->armed) return false;
    if (t->op != GGML_OP_FLASH_ATTN_EXT) return false;

    if (!ask) {
        // ask == false: this node was materialised because we asked for it.
        // Returning true means "keep going".
        if (!c->asking || c->done) return true;

        ggml_tensor * q = t->src[0];
        ggml_tensor * k = t->src[1];
        ggml_tensor * v = t->src[2];

        std::memcpy(&c->scale, t->op_params, sizeof(float));

        c->has_rows = t->src[3] != nullptr;
        c->q   = read_tensor(q);
        c->k   = read_tensor(k);
        c->v   = read_tensor(v);
        c->out = read_tensor(t);

        c->q_m = meta_of(q);
        c->k_m = meta_of(k);
        c->v_m = meta_of(v);
        c->o_m = meta_of(t);

        c->head_dim   = (int) q->ne[0];
        c->n_tokens   = (int) q->ne[1];
        c->n_heads_q  = (int) q->ne[2];
        c->n_kv       = (int) k->ne[1];
        c->n_heads_kv = (int) k->ne[2];

        c->done = true;
        return true;
    }

    const int idx = c->seen++;
    c->asking = (idx == c->target_layer);
    return c->asking;
}

// ---------------------------------------------------------------------------
// a single-query FP32 oracle, transcribed from kitty::ref_attention so that it
// is bit-identical on inputs that kitty_ref_attn can represent. It differs only
// in that K and V are supplied as raw arrays, which is what lets this gate cover
// the raw tail that the packed-plane API cannot express.
// ---------------------------------------------------------------------------

static void oracle_one_query(int n_heads_q, int n_heads_kv, int head_dim, int group_tokens,
                             float scale, const float * q_row, int q_pos,
                             const float * k, const float * v, int n_valid,
                             float * out) {
    const int G = group_tokens;
    const int ratio = n_heads_q / n_heads_kv;
    const int n_groups = (n_valid + G - 1) / G;

    std::vector<float> score(G);

    for (int h = 0; h < n_heads_kv; ++h) {
        std::vector<float> m(ratio), l(ratio);
        std::vector<float> acc((size_t) ratio * head_dim);

        for (int g = 0; g < n_groups; ++g) {
            const int base = g * G;
            if (base > q_pos) break;

            const int remaining = n_valid - base;
            const int valid = remaining < G ? remaining : G;

            for (int t = 0; t < ratio; ++t) {
                const int hq = h * ratio + t;
                const float * qrow = q_row + (size_t) hq * head_dim;

                const int want = q_pos - base;
                const int jmax = want < valid ? want : valid - 1;

                float block_max = -INFINITY;
                for (int j = 0; j <= jmax; ++j) {
                    const float * krow = k + ((size_t) (base + j) * n_heads_kv + h) * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) dot = dot + qrow[d] * krow[d];
                    const float s = dot * scale;
                    score[j] = s;
                    if (s > block_max) block_max = s;
                }

                float * arow = acc.data() + (size_t) t * head_dim;
                const bool first = (l[t] == 0.0f);
                const float m_new = first ? block_max : (m[t] > block_max ? m[t] : block_max);
                const float corr = first ? 0.0f : std::exp(m[t] - m_new);
                float l_new = l[t] * corr;
                for (int d = 0; d < head_dim; ++d) arow[d] = arow[d] * corr;

                float sum = 0.0f;
                for (int j = 0; j <= jmax; ++j) {
                    const float e = std::exp(score[j] - m_new);
                    sum = sum + e;
                    const float * vrow = v + ((size_t) (base + j) * n_heads_kv + h) * head_dim;
                    for (int d = 0; d < head_dim; ++d) arow[d] = arow[d] + e * vrow[d];
                }

                l[t] = l_new + sum;
                m[t] = m_new;
            }
        }

        for (int t = 0; t < ratio; ++t) {
            const int hq = h * ratio + t;
            const float denom = l[t];
            float * orow = out + (size_t) hq * head_dim;
            if (denom == 0.0f) {
                for (int d = 0; d < head_dim; ++d) orow[d] = 0.0f;
            } else {
                for (int d = 0; d < head_dim; ++d) orow[d] = acc[(size_t) t * head_dim + d] / denom;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// per-layer Kitty planes
// ---------------------------------------------------------------------------

struct layer_planes {
    std::vector<uint32_t> dense;
    std::vector<uint32_t> sparse;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> params;
    kitty::Planes planes;
};

static void alloc_planes(const kitty::Layout & layout, uint32_t groups, uint32_t heads,
                         layer_planes * out) {
    kitty::Sizes sz{};
    kitty::Error err{};
    if (kitty::layout_sizes(layout, groups, heads, &sz, &err) != kitty::OK) {
        die(std::string("layout_sizes: ") + kitty::status_name(err.code));
    }

    out->dense.assign(sz.dense_bytes / sizeof(uint32_t), 0);
    out->sparse.assign(sz.sparse_bytes / sizeof(uint32_t), 0);
    out->indices.assign(sz.indices_bytes / sizeof(uint32_t), 0);
    out->params.assign(sz.params_bytes / sizeof(uint16_t), 0);

    out->planes.dense   = out->dense.empty()   ? nullptr : out->dense.data();
    out->planes.sparse  = out->sparse.empty()  ? nullptr : out->sparse.data();
    out->planes.indices = out->indices.empty() ? nullptr : out->indices.data();
    out->planes.params  = out->params.empty()  ? nullptr : out->params.data();
    out->planes.groups  = groups;
    out->planes.heads   = heads;
}

static kitty::Slice plane_slice(const kitty::Layout & layout, const layer_planes & lp,
                                uint32_t group, uint32_t head, const char * what) {
    kitty::Slice s{};
    kitty::Error err{};
    if (kitty::slice_planes(layout, lp.planes, group, head, &s, &err) != kitty::OK) {
        die(std::string("slice_planes(") + what + "): " + kitty::status_name(err.code));
    }
    return s;
}

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

struct harness {
    const options * opt = nullptr;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_kv_cache * kv = nullptr;

    int n_vocab = 0;
    int E = 0;
    int D = 0;
    int Hkv = 0;
    int Hq = 0;
    std::vector<uint32_t> layer_ids;

    int cur_pos = 0;
};

static void check_cells(const llama_kv_cache * kv, int from, int to, const char * when) {
    const llama_kv_cells & cells = kv->get_cells(0);
    if ((int) cells.size() < to) die(std::string("cell table shorter than expected at ") + when);
    for (int i = from; i < to; ++i) {
        if (cells.pos_get((uint32_t) i) != (llama_pos) i) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "cell/position identity broken at %s: cell %d holds position %d",
                          when, i, (int) cells.pos_get((uint32_t) i));
            die(buf);
        }
    }
}

static void decode_slice(harness & h, const llama_token * tokens,
                         const std::map<int, bool> & want_logits,
                         std::map<int, std::vector<float>> * out_logits) {
    const int G = h.opt->g;
    const int pos0 = h.cur_pos;

    std::vector<llama_token> tok(G);
    std::vector<llama_pos>   ps(G);
    std::vector<int32_t>     ns(G);
    std::vector<llama_seq_id> s0(G, 0);
    std::vector<llama_seq_id *> sp(G);
    std::vector<int8_t>      lg(G);

    for (int i = 0; i < G; ++i) {
        tok[i] = tokens[i];
        ps[i]  = pos0 + i;
        ns[i]  = 1;
        sp[i]  = &s0[i];
        lg[i]  = want_logits.count(pos0 + i) ? 1 : 0;
    }

    llama_batch batch{};
    batch.n_tokens = G;
    batch.token    = tok.data();
    batch.pos      = ps.data();
    batch.n_seq_id = ns.data();
    batch.seq_id   = sp.data();
    batch.logits   = lg.data();

    const int rc = llama_decode(h.ctx, batch);
    if (rc != 0) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "llama_decode failed with %d at position %d", rc, pos0);
        die(buf);
    }
    llama_synchronize(h.ctx);

    if (out_logits) {
        const float * logits = llama_get_logits(h.ctx);
        if (logits) {
            int oi = 0;
            for (int i = 0; i < G; ++i) {
                if (!lg[i]) continue;
                const int pos = pos0 + i;
                (*out_logits)[pos].assign(logits + (size_t) oi * h.n_vocab,
                                          logits + (size_t) (oi + 1) * h.n_vocab);
                ++oi;
            }
        }
    }

    h.cur_pos += G;
}

// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    options opt;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * name) -> std::string {
            if (i + 1 >= argc) die(std::string("missing value for ") + name);
            return argv[++i];
        };
        if      (a == "-m" || a == "--model")  opt.model_path = next("--model");
        else if (a == "--text-file")           opt.text_file = next("--text-file");
        else if (a == "--cache-k")             opt.cache_k = next("--cache-k");
        else if (a == "--cache-v")             opt.cache_v = next("--cache-v");
        else if (a == "--probe-k")             opt.probe_k = next("--probe-k");
        else if (a == "--ref")                 opt.ref_path = next("--ref");
        else if (a == "--save-logits")         opt.save_logits = next("--save-logits");
        else if (a == "--n")                   opt.n = std::stoi(next("--n"));
        else if (a == "--g")                   opt.g = std::stoi(next("--g"));
        else if (a == "--boost")               opt.boost = std::stoi(next("--boost"));
        else if (a == "--ngl")                 opt.n_gpu_layers = std::stoi(next("--ngl"));
        else if (a == "--threads")             opt.threads = std::stoi(next("--threads"));
        else if (a == "--eval-stride")         opt.eval_stride = std::stoi(next("--eval-stride"));
        else if (a == "--gate2-layer")         opt.gate2_layer = std::stoi(next("--gate2-layer"));
        else if (a == "--gate2-slice")         opt.gate2_slice = std::stoi(next("--gate2-slice"));
        else if (a == "--no-pack")             opt.no_pack = true;
        else if (a == "--ref-only")            opt.ref_only = true;
        else if (a == "-h" || a == "--help") {
            std::printf("usage: kitty-check -m model.gguf [--n 2048] [--g 128] [--boost 16]\n"
                        "                   [--text-file path] [--eval-stride 64]\n"
                        "                   [--cache-k %s] [--cache-v %s]\n"
                        "                   [--ref logits.bin] [--save-logits logits.bin]\n"
                        "                   [--gate2-layer 0] [--gate2-slice 1] [--no-pack]\n"
                        "                   [--ref-only]\n"
                        "                   [--probe-k f16|q8_0|q5_1|q5_0|q4_1|q4_0]\n"
                        "\n"
                        "exit code: 0 when every gate passes, 1 when any gate fails\n",
                        kCacheTypes, kCacheTypes);
            return 0;
        } else {
            die("unknown argument " + a);
        }
    }

    if (opt.model_path.empty()) die("--model is required");
    if (opt.g < 1) die("--g must be >= 1");
    if (opt.n < opt.g) die("--n must be at least --g");
    if (opt.n % opt.g != 0) die("--n must be a multiple of --g");
    if (opt.gate2_slice < 0 || opt.gate2_slice >= opt.n / opt.g) {
        die("--gate2-slice must be in [0, --n/--g); there is no slice to capture otherwise");
    }

    llama_backend_init();

    // ---- model ----------------------------------------------------------
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = opt.n_gpu_layers;

    llama_model * model = llama_model_load_from_file(opt.model_path.c_str(), mparams);
    if (!model) die("failed to load model " + opt.model_path);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // ---- prompt ---------------------------------------------------------
    std::string text = opt.text_file.empty() ? std::string(kDefaultText) : read_file(opt.text_file);
    if (text.empty()) text = kDefaultText;

    std::vector<llama_token> prompt;
    {
        std::string corpus;
        while ((int) corpus.size() < opt.n * 8 + 1024) corpus += text;
        prompt.resize(corpus.size() + 8);
        const int cnt = llama_tokenize(vocab, corpus.data(), (int32_t) corpus.size(),
                                       prompt.data(), (int32_t) prompt.size(), true, false);
        if (cnt < 0) die("llama_tokenize failed");
        prompt.resize(cnt);
        if (cnt < opt.n) die("prompt produced fewer tokens than requested");
        prompt.resize(opt.n);
    }

    const bool do_pack = !opt.no_pack;

    // --probe-k: instead of Kitty, round-trip each K row through a plain
    // quantised format inside the F32 cache. Same write-back path, same rope
    // precision, so the only variable is the format itself.
    const ggml_type probe_k = opt.probe_k.empty()
                            ? GGML_TYPE_COUNT : parse_cache_type(opt.probe_k);
    if (probe_k == GGML_TYPE_F32) die("--probe-k f32 is a no-op; use --no-pack for that control");
    if (probe_k != GGML_TYPE_COUNT && !do_pack) die("--probe-k needs write-back; drop --no-pack");

    // ---- context --------------------------------------------------------
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = opt.n;
    cparams.n_batch         = opt.g;
    cparams.n_ubatch        = opt.g;   // one ubatch per decode call: no internal split
    cparams.n_seq_max       = 1;
    cparams.n_outputs_max   = opt.g;
    cparams.type_k          = parse_cache_type(opt.cache_k);
    cparams.type_v          = parse_cache_type(opt.cache_v);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.offload_kqv     = true;
    cparams.no_perf         = true;
    cparams.n_threads       = opt.threads;
    cparams.n_threads_batch = opt.threads;

    if (do_pack && !opt.ref_only && cparams.type_k != GGML_TYPE_F32) {
        die("Kitty write-back needs an F32 K cache; --cache-k " + opt.cache_k +
            " cannot hold the reconstruction losslessly");
    }

    static capture_state cap;
    cap.target_layer = opt.gate2_layer;
    cparams.cb_eval = capture_cb;
    cparams.cb_eval_user_data = &cap;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) die("failed to create context");

    llama_kv_cache * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx));
    if (!kv) die("memory is not a llama_kv_cache; this harness only supports the standard cache");

    if (kv->type_k() != cparams.type_k) {
        die(std::string("engine changed the K cache type: asked for ") +
            ggml_type_name(cparams.type_k) + ", got " + ggml_type_name(kv->type_k()));
    }
    if (kv->get_size() < (uint32_t) opt.n) die("KV cache smaller than the prompt");
    if (kv->get_n_stream() != 1) die("expected a single KV stream");

    // ---- geometry -------------------------------------------------------
    const int Hq  = llama_model_n_head(model);
    const int Hkv = llama_model_n_head_kv(model);

    std::vector<uint32_t> layer_ids = kv->get_layer_ids();
    if (layer_ids.empty()) die("no KV layers");

    int E = -1, D = -1;
    for (uint32_t il : layer_ids) {
        const ggml_tensor * k = kv->get_k_storage((int32_t) il);
        if (!k) die("missing K storage for layer " + std::to_string(il));
        if (do_pack && !opt.ref_only && k->type != GGML_TYPE_F32) die("layer K storage is not F32");
        if (E < 0) {
            E = (int) k->ne[0];
            D = E / Hkv;
        }
        if ((int) k->ne[0] != E) die("layers disagree on n_embd_k_gqa");
        if ((int) k->ne[1] < opt.n) die("K storage has fewer rows than the prompt");
    }

    // ---- kitty layout ---------------------------------------------------
    kitty::Params kp;
    kp.group_tokens  = (uint32_t) opt.g;
    kp.head_dim      = (uint32_t) D;
    kp.boost         = (uint32_t) opt.boost;
    kp.sink_tokens   = 0;
    kp.window_tokens = 0;

    kitty::Layout layout{};
    {
        kitty::Error err{};
        if (kitty::make_layout(kp, &layout, &err) != kitty::OK) {
            die(std::string("make_layout: ") + kitty::status_name(err.code));
        }
    }

    const int n_groups = opt.n / opt.g;

    std::printf("kitty-check\n");
    std::printf("  model           : %s\n", opt.model_path.c_str());
    std::printf("  n_ctx / n / G   : %d / %d / %d\n", opt.n, opt.n, opt.g);
    std::printf("  KV layers       : %zu logical layers\n", layer_ids.size());
    std::printf("  heads q / kv    : %d / %d\n", Hq, Hkv);
    std::printf("  head dim        : %d (n_embd_k_gqa = %d)\n", D, E);
    std::printf("  cache types     : K=%s V=%s  flash_attn=on\n",
                ggml_type_name(kv->type_k()), ggml_type_name(kv->type_v()));
    std::printf("  kitty           : G=%u D=%u boost=%u sink=%u\n",
                layout.p.group_tokens, layout.p.head_dim, layout.p.boost, layout.p.sink_tokens);
    std::printf("  groups          : %d\n", n_groups);
    std::fflush(stdout);

    // ---- eval positions -------------------------------------------------
    std::map<int, bool> want;
    for (int p = 0; p < opt.n; ++p) {
        if (p % opt.eval_stride == opt.eval_stride - 1 || p == opt.n - 1) want[p] = true;
    }

    harness h{};
    h.opt = &opt; h.model = model; h.ctx = ctx; h.kv = kv;
    h.n_vocab = n_vocab; h.E = E; h.D = D; h.Hkv = Hkv; h.Hq = Hq;
    h.layer_ids = layer_ids;

    std::vector<std::vector<float>> shadow;
    if (do_pack) {
        shadow.assign(layer_ids.size(), std::vector<float>((size_t) opt.n * E, 0.0f));
    }

    // =====================================================================
    // reference logits: either loaded from disk, or produced by a no-packing
    // run with the current cache types (config A when those are f32)
    // =====================================================================
    std::map<int, std::vector<float>> ref_logits;

    if (!opt.ref_path.empty()) {
        load_logits(opt.ref_path, &ref_logits, n_vocab);
        std::printf("\n[ref] %zu positions loaded from %s\n",
                    ref_logits.size(), opt.ref_path.c_str());
        std::fflush(stdout);
    } else {
        std::printf("\n[ref] decoding %d tokens in %d slices of %d (K=%s V=%s, no packing)\n",
                    opt.n, n_groups, opt.g,
                    ggml_type_name(kv->type_k()), ggml_type_name(kv->type_v()));
        std::fflush(stdout);
        for (int s = 0; s < n_groups; ++s) {
            decode_slice(h, prompt.data() + (size_t) s * opt.g, want, &ref_logits);
        }
        check_cells(kv, 0, opt.n, "end of reference run");
        std::printf("[ref] done, %zu positions with logits\n", ref_logits.size());
        std::fflush(stdout);

        if (!opt.save_logits.empty()) {
            save_logits(opt.save_logits, ref_logits, n_vocab);
            std::printf("[ref] logits written to %s\n", opt.save_logits.c_str());
        }

        llama_memory_clear(llama_get_memory(ctx), true);
        {
            const llama_kv_cells & cells = kv->get_cells(0);
            for (int i = 0; i < opt.n; ++i) {
                if (!cells.is_empty(i)) die("cache did not clear");
            }
        }
    }

    if (opt.ref_only) {
        std::printf("[ref] --ref-only, stopping after the reference pass\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // =====================================================================
    // candidate run: packs each completed group when do_pack
    // =====================================================================
    std::vector<layer_planes> planes(layer_ids.size());
    for (size_t i = 0; i < layer_ids.size(); ++i) {
        alloc_planes(layout, (uint32_t) n_groups, (uint32_t) Hkv, &planes[i]);
    }

    std::map<int, std::vector<float>> cand_logits;
    long long g1_floats = 0, g1_mismatch = 0, g1_groups = 0;

    std::printf("\n[cand] decoding %d tokens in %d slices of %d (K=%s V=%s, %s)\n",
                opt.n, n_groups, opt.g,
                ggml_type_name(kv->type_k()), ggml_type_name(kv->type_v()),
                probe_k != GGML_TYPE_COUNT ? (std::string("probe ") + ggml_type_name(probe_k) +
                                              " K round-trip").c_str() : (do_pack ? "Kitty write-back on" : "no packing"));
    std::fflush(stdout);

    std::vector<float> group_k((size_t) opt.g * E);
    std::vector<float> group_rec((size_t) opt.g * E);
    std::vector<float> head_x((size_t) opt.g * D);
    std::vector<float> head_y((size_t) opt.g * D);
    std::vector<uint8_t> readback;
    std::vector<uint8_t> probe_scratch;

    const int capture_slice = opt.gate2_slice;

    h.cur_pos = 0;

    for (int s = 0; s < n_groups; ++s) {
        if (s == capture_slice) {
            cap.armed = true;
            cap.asking = false;
            cap.done  = false;
            cap.seen  = 0;
        }

        decode_slice(h, prompt.data() + (size_t) s * opt.g, want, &cand_logits);

        if (s == capture_slice) {
            cap.armed = false;
            cap.total = cap.seen;
            if (!cap.done) {
                std::fprintf(stderr,
                             "kitty-check: warning: attention capture did not fire "
                             "(saw %d flash-attn nodes)\n", cap.total);
            }
        }

        check_cells(kv, s * opt.g, (s + 1) * opt.g, "group completion");

        if (!do_pack) {
            if ((s + 1) % 8 == 0 || s + 1 == n_groups) {
                std::printf("[cand] slice %d/%d\n", s + 1, n_groups);
                std::fflush(stdout);
            }
            continue;
        }

        for (size_t li = 0; li < layer_ids.size(); ++li) {
            const int il = (int) layer_ids[li];
            ggml_tensor * kt = kv->get_k_storage(il);

            const size_t off = (size_t) (s * opt.g) * kt->nb[1];
            const size_t len = (size_t) opt.g * E * sizeof(float);

            ggml_backend_tensor_get(kt, group_k.data(), off, len);
            std::memcpy(shadow[li].data() + (size_t) s * opt.g * E, group_k.data(), len);
            std::memcpy(group_rec.data(), group_k.data(), len);

            if (probe_k != GGML_TYPE_COUNT) {
                for (int t = 0; t < opt.g; ++t) {
                    probe_round_trip(probe_k, group_rec.data() + (size_t) t * E, E, &probe_scratch);
                }
            } else
            for (int head = 0; head < Hkv; ++head) {
                for (int t = 0; t < opt.g; ++t) {
                    std::memcpy(head_x.data() + (size_t) t * D,
                                group_k.data() + (size_t) t * E + (size_t) head * D,
                                (size_t) D * sizeof(float));
                }

                const kitty::Slice slice = plane_slice(layout, planes[li], (uint32_t) s,
                                                       (uint32_t) head, "encode");

                kitty::Error err{};
                if (kitty::encode_group(layout, s, head_x.data(), (uint32_t) opt.g, slice, &err)
                        != kitty::OK) {
                    die(std::string("encode_group: ") + kitty::status_name(err.code));
                }
                if (kitty::decode_group(layout, slice, (uint32_t) opt.g, head_y.data(), &err)
                        != kitty::OK) {
                    die(std::string("decode_group: ") + kitty::status_name(err.code));
                }

                for (int t = 0; t < opt.g; ++t) {
                    std::memcpy(group_rec.data() + (size_t) t * E + (size_t) head * D,
                                head_y.data() + (size_t) t * D,
                                (size_t) D * sizeof(float));
                }
            }

            ggml_backend_tensor_set(kt, group_rec.data(), off, len);

            // gate 1: read back and compare bit for bit
            readback.resize(len);
            ggml_backend_tensor_get(kt, readback.data(), off, len);
            const float * rb = reinterpret_cast<const float *>(readback.data());
            for (size_t i = 0; i < (size_t) opt.g * E; ++i) {
                if (bits_of(group_rec[i]) != bits_of(rb[i])) ++g1_mismatch;
            }
            g1_floats += (long long) opt.g * E;
        }

        ++g1_groups;

        if ((s + 1) % 4 == 0 || s + 1 == n_groups) {
            std::printf("[kitty] group %d/%d packed\n", s + 1, n_groups);
            std::fflush(stdout);
        }
    }

    check_cells(kv, 0, opt.n, "end of kitty run");

    // =====================================================================
    // gate 1
    // =====================================================================
    std::printf("\n=== gate 1: in-situ reconstruction ===\n");
    if (!do_pack) {
        std::printf("  SKIPPED: no packing in this run, nothing was written back\n");
    } else {
        const bool ok = g1_mismatch == 0;
        std::printf("  groups flushed      : %lld\n", g1_groups);
        std::printf("  floats compared     : %lld\n", g1_floats);
        std::printf("  bit mismatches      : %lld\n", g1_mismatch);
        std::printf("  result              : %s\n",
                    ok ? "PASS (bit-exact)" : "FAIL (mismatch)");
        if (!ok) ++g_failures;
    }
    std::fflush(stdout);

    // =====================================================================
    // gate 2
    // =====================================================================
    std::printf("\n=== gate 2: attention equivalence spot-check ===\n");
    {
        if (!cap.done) {
            std::printf("  FAIL: the capture did not fire, so nothing was measured\n"
                        "        (saw %d flash-attn nodes during the captured decode)\n", cap.total);
            std::printf("  result              : FAIL (no measurement)\n");
            ++g_failures;
        } else {
            const int G = opt.g;
            const int n_tok = cap.n_tokens;
            const int q_index = n_tok - 1;
            const int q_pos = capture_slice * G + q_index;

            std::printf("  layer               : %d\n", opt.gate2_layer);
            std::printf("  flash-attn nodes    : %d asked during the captured decode\n", cap.total);
            std::printf("  kq scale            : %.9g\n", cap.scale);
            std::printf("  kv_rows indirection : %s\n", cap.has_rows ? "yes" : "no");
            std::printf("  q tensor            : ne = [%d %d %d %d] %s\n",
                        (int) cap.q_m.ne[0], (int) cap.q_m.ne[1], (int) cap.q_m.ne[2],
                        (int) cap.q_m.ne[3], ggml_type_name(cap.q_m.type));
            std::printf("  k tensor            : ne = [%d %d %d %d] %s\n",
                        (int) cap.k_m.ne[0], (int) cap.k_m.ne[1], (int) cap.k_m.ne[2],
                        (int) cap.k_m.ne[3], ggml_type_name(cap.k_m.type));
            std::printf("  v tensor            : ne = [%d %d %d %d] %s\n",
                        (int) cap.v_m.ne[0], (int) cap.v_m.ne[1], (int) cap.v_m.ne[2],
                        (int) cap.v_m.ne[3], ggml_type_name(cap.v_m.type));
            std::printf("  query token         : slice index %d, position %d\n", q_index, q_pos);
            std::printf("  k rows captured     : %d\n", cap.n_kv);

            const bool shapes_ok =
                cap.head_dim == D && cap.n_heads_q == Hq && cap.n_heads_kv == Hkv &&
                (int) cap.o_m.ne[0] == D && (int) cap.o_m.ne[1] == Hq &&
                (int) cap.o_m.ne[2] == n_tok;

            const bool types_ok =
                (cap.k_m.type == GGML_TYPE_F32 || cap.k_m.type == GGML_TYPE_F16) &&
                (cap.v_m.type == GGML_TYPE_F32 || cap.v_m.type == GGML_TYPE_F16);

            if (!types_ok) {
                std::printf("  SKIPPED: captured K/V are %s/%s; the oracle reads f32 or f16 only.\n"
                            "           A quantised cache does not take the same staging path as\n"
                            "           configs A and C, so this gate does not apply to it.\n",
                            ggml_type_name(cap.k_m.type), ggml_type_name(cap.v_m.type));
            } else if (!shapes_ok) {
                std::printf("  FAIL: captured tensor geometry does not match the model\n");
                std::printf("  result              : FAIL (no measurement)\n");
                ++g_failures;
            } else {
                // Q of the query token, [Hq][D]
                std::vector<float> q_row((size_t) Hq * D);
                for (int hq = 0; hq < Hq; ++hq)
                    for (int d = 0; d < D; ++d)
                        q_row[(size_t) hq * D + d] = tensor_at(cap.q, cap.q_m, d, q_index, hq);

                // K and V exactly as the engine read them, [n_kv][Hkv][D]
                std::vector<float> k_all((size_t) cap.n_kv * Hkv * D);
                std::vector<float> v_all((size_t) cap.n_kv * Hkv * D);
                for (int c = 0; c < cap.n_kv; ++c) {
                    for (int h = 0; h < Hkv; ++h) {
                        for (int d = 0; d < D; ++d) {
                            k_all[((size_t) c * Hkv + h) * D + d] = tensor_at(cap.k, cap.k_m, d, c, h);
                            v_all[((size_t) c * Hkv + h) * D + d] = tensor_at(cap.v, cap.v_m, d, c, h);
                        }
                    }
                }

                // engine output for the query token, [Hq][D]
                std::vector<float> eng((size_t) Hq * D);
                for (int hq = 0; hq < Hq; ++hq)
                    for (int d = 0; d < D; ++d)
                        eng[(size_t) hq * D + d] = tensor_at(cap.out, cap.o_m, d, hq, q_index);

                // ---- oracle validation -----------------------------------
                // Push the same numbers through the kitty format, materialise
                // them, and check this single-query oracle reproduces
                // kitty_ref_attn exactly.
                const int n_valid = q_pos + 1;
                const uint32_t vgroups = (uint32_t) ((n_valid + G - 1) / G);

                layer_planes kp{}, vp{};
                alloc_planes(layout, vgroups, (uint32_t) Hkv, &kp);
                alloc_planes(layout, vgroups, (uint32_t) Hkv, &vp);

                std::vector<float> k_packed((size_t) n_valid * Hkv * D);
                std::vector<float> v_packed((size_t) n_valid * Hkv * D);

                for (int g = 0; g < (int) vgroups; ++g) {
                    const int valid = std::min(G, n_valid - g * G);
                    for (int h = 0; h < Hkv; ++h) {
                        kitty::Error err{};

                        for (int t = 0; t < valid; ++t)
                            std::memcpy(head_x.data() + (size_t) t * D,
                                        k_all.data() + ((size_t) (g * G + t) * Hkv + h) * D,
                                        (size_t) D * sizeof(float));
                        kitty::Slice ks = plane_slice(layout, kp, (uint32_t) g, (uint32_t) h, "k");
                        if (kitty::encode_group(layout, g, head_x.data(), (uint32_t) valid, ks, &err) != kitty::OK)
                            die(std::string("encode_group(k): ") + kitty::status_name(err.code));
                        if (kitty::decode_group(layout, ks, (uint32_t) valid, head_y.data(), &err) != kitty::OK)
                            die(std::string("decode_group(k): ") + kitty::status_name(err.code));
                        for (int t = 0; t < valid; ++t)
                            std::memcpy(k_packed.data() + ((size_t) (g * G + t) * Hkv + h) * D,
                                        head_y.data() + (size_t) t * D,
                                        (size_t) D * sizeof(float));

                        for (int t = 0; t < valid; ++t)
                            std::memcpy(head_x.data() + (size_t) t * D,
                                        v_all.data() + ((size_t) (g * G + t) * Hkv + h) * D,
                                        (size_t) D * sizeof(float));
                        kitty::Slice vs = plane_slice(layout, vp, (uint32_t) g, (uint32_t) h, "v");
                        if (kitty::encode_group(layout, g, head_x.data(), (uint32_t) valid, vs, &err) != kitty::OK)
                            die(std::string("encode_group(v): ") + kitty::status_name(err.code));
                        if (kitty::decode_group(layout, vs, (uint32_t) valid, head_y.data(), &err) != kitty::OK)
                            die(std::string("decode_group(v): ") + kitty::status_name(err.code));
                        for (int t = 0; t < valid; ++t)
                            std::memcpy(v_packed.data() + ((size_t) (g * G + t) * Hkv + h) * D,
                                        head_y.data() + (size_t) t * D,
                                        (size_t) D * sizeof(float));
                    }
                }

                // Q for every position, [n_valid][Hq][D]; only the captured
                // slice has real values, the rest are zero and are not compared.
                std::vector<float> q_all((size_t) n_valid * Hq * D, 0.0f);
                for (int t = 0; t < n_valid; ++t) {
                    const int src_tok = t - capture_slice * G;
                    if (src_tok < 0 || src_tok >= n_tok) continue;
                    for (int hq = 0; hq < Hq; ++hq)
                        for (int d = 0; d < D; ++d)
                            q_all[((size_t) t * Hq + hq) * D + d] =
                                tensor_at(cap.q, cap.q_m, d, src_tok, hq);
                }

                std::vector<float> ref_all((size_t) n_valid * Hq * D, 0.0f);
                {
                    kitty::Error err{};
                    const kitty::Status st = kitty::ref_attention(
                        layout, (uint32_t) Hq, cap.scale, kp.planes, vp.planes,
                        (uint32_t) n_valid, q_all.data(), ref_all.data(), &err);
                    if (st != kitty::OK) die(std::string("ref_attention: ") + kitty::status_name(st));
                }

                std::vector<float> mine((size_t) Hq * D, 0.0f);
                oracle_one_query(Hq, Hkv, D, G, cap.scale, q_row.data(), q_pos,
                                 k_packed.data(), v_packed.data(), n_valid, mine.data());

                double val_max = 0.0;
                long val_n = 0;
                for (int hq = 0; hq < Hq; ++hq) {
                    for (int d = 0; d < D; ++d) {
                        const float r = ref_all[((size_t) q_pos * Hq + hq) * D + d];
                        val_max = std::max(val_max, (double) std::fabs(mine[(size_t) hq * D + d] - r));
                        ++val_n;
                    }
                }
                std::printf("  oracle validation   : max |single-query oracle - kitty_ref_attn| = %.3g"
                            " over %ld values\n", val_max, val_n);
                if (val_max != 0.0) {
                    std::printf("  FAIL: the oracle does not reproduce kitty_ref_attn exactly;\n"
                                "        the comparison below is not trustworthy\n");
                    ++g_failures;
                }

                // ---- gate 2 proper ---------------------------------------
                std::vector<float> ora((size_t) Hq * D, 0.0f);
                oracle_one_query(Hq, Hkv, D, G, cap.scale, q_row.data(), q_pos,
                                 k_all.data(), v_all.data(), n_valid, ora.data());

                // Diagnostic: the Vulkan flash-attention kernel stages Q in
                // fp16, so also compare against an oracle fed the fp16-rounded
                // Q. K and V are already fp16 (the engine casts the F32 cache).
                std::vector<float> q16 = q_row;
                for (float & x : q16) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
                std::vector<float> ora16((size_t) Hq * D, 0.0f);
                oracle_one_query(Hq, Hkv, D, G, cap.scale, q16.data(), q_pos,
                                 k_all.data(), v_all.data(), n_valid, ora16.data());

                double max_abs = 0.0, rms = 0.0, ore_max = 0.0, ore_sq = 0.0;
                double max_abs16 = 0.0, rms16 = 0.0;
                long cnt = 0;
                for (size_t i = 0; i < ora.size(); ++i) {
                    const double d0 = std::fabs((double) ora[i] - (double) eng[i]);
                    max_abs = std::max(max_abs, d0);
                    ore_max = std::max(ore_max, std::fabs((double) ora[i]));
                    ore_sq += (double) ora[i] * (double) ora[i];
                    rms += d0 * d0;
                    const double d1 = std::fabs((double) ora16[i] - (double) eng[i]);
                    max_abs16 = std::max(max_abs16, d1);
                    rms16 += d1 * d1;
                    ++cnt;
                }
                rms     = std::sqrt(rms / (double) std::max<long>(cnt, 1));
                rms16   = std::sqrt(rms16 / (double) std::max<long>(cnt, 1));
                const double rel_l2 = rms / std::sqrt(ore_sq / (double) std::max<long>(cnt, 1));

                std::printf("  engine vs oracle    : max abs = %.6g, rms = %.6g, rel L2 = %.6g"
                            " over %ld values\n", max_abs, rms, rel_l2, cnt);
                std::printf("  with fp16-staged Q  : max abs = %.6g, rms = %.6g\n",
                            max_abs16, rms16);
                std::printf("  oracle magnitude    : max |oracle| = %.6g\n", ore_max);
                const bool g2_ok = max_abs <= 0.002 && rel_l2 <= 0.005;
                std::printf("  result              : %s (criterion: max abs <= 0.002 and rel L2 <= 0.005)\n",
                            g2_ok ? "PASS" : "FAIL");
                if (!g2_ok) ++g_failures;
            }
        }
    }
    std::fflush(stdout);

    // =====================================================================
    // gate 3
    // =====================================================================
    std::printf("\n=== gate 3: quality (full-vocabulary KL, reference || candidate) ===\n");
    {
        if (ref_logits.empty()) {
            std::printf("  FAIL: no reference logits, so there is nothing to compare against\n");
            ++g_failures;
        } else {
            std::vector<double> kls;
            int top1_agree = 0, top1_total = 0;
            int worst_pos = -1;
            double worst = 0.0;

            for (const auto & kvp : ref_logits) {
                const int pos = kvp.first;
                const std::vector<float> & sl = kvp.second;
                auto it = cand_logits.find(pos);
                if (it == cand_logits.end()) continue;
                const std::vector<float> & kl = it->second;
                if ((int) sl.size() != n_vocab || (int) kl.size() != n_vocab) continue;

                double ms = -1e300, mk = -1e300;
                for (int v = 0; v < n_vocab; ++v) {
                    ms = std::max(ms, (double) sl[v]);
                    mk = std::max(mk, (double) kl[v]);
                }
                double zs = 0.0, zk = 0.0;
                for (int v = 0; v < n_vocab; ++v) {
                    zs += std::exp((double) sl[v] - ms);
                    zk += std::exp((double) kl[v] - mk);
                }
                const double ls = ms + std::log(zs);
                const double lk = mk + std::log(zk);

                double klv = 0.0;
                for (int v = 0; v < n_vocab; ++v) {
                    const double p = std::exp((double) sl[v] - ls);
                    if (p <= 0.0) continue;
                    klv += p * (((double) sl[v] - ls) - ((double) kl[v] - lk));
                }
                if (klv < 0.0 && klv > -1e-9) klv = 0.0;
                kls.push_back(klv);
                if (klv > worst) { worst = klv; worst_pos = pos; }

                const int as = (int) (std::max_element(sl.begin(), sl.end()) - sl.begin());
                const int ak = (int) (std::max_element(kl.begin(), kl.end()) - kl.begin());
                if (as == ak) ++top1_agree;
                ++top1_total;
            }

            if (kls.empty()) {
                std::printf("  FAIL: no position had logits in both runs, so nothing was compared\n");
                ++g_failures;
            } else {
                std::sort(kls.begin(), kls.end());
                double mean = 0.0;
                for (double v : kls) mean += v;
                mean /= (double) kls.size();

                const size_t p99i = std::min(kls.size() - 1,
                                             (size_t) std::ceil(0.99 * (double) kls.size()) - 1);
                const size_t p50i = std::min(kls.size() - 1,
                                             (size_t) std::ceil(0.50 * (double) kls.size()) - 1);

                std::printf("  positions           : %zu\n", kls.size());
                std::printf("  KL mean             : %.6f nats\n", mean);
                std::printf("  KL p50              : %.6f nats\n", kls[p50i]);
                std::printf("  KL p99              : %.6f nats\n", kls[p99i]);
                std::printf("  KL max              : %.6f nats (position %d)\n", kls.back(), worst_pos);
                std::printf("  top-1 agreement     : %d / %d = %.2f%%\n",
                            top1_agree, top1_total,
                            100.0 * (double) top1_agree / (double) std::max(top1_total, 1));
                const bool g3_ok = mean <= 0.02 && kls[p99i] <= 0.2;
                std::printf("  gate                : mean %.6f (<= 0.02) %s, p99 %.6f (<= 0.2) %s\n",
                            mean, mean <= 0.02 ? "PASS" : "FAIL",
                            kls[p99i], kls[p99i] <= 0.2 ? "PASS" : "FAIL");
                if (!g3_ok) ++g_failures;
            }
        }
    }
    std::fflush(stdout);

    // =====================================================================
    // memory
    // =====================================================================
    const size_t shadow_bytes = do_pack
                              ? (size_t) layer_ids.size() * opt.n * E * sizeof(float)
                              : 0;
    size_t plane_bytes = 0;
    for (const auto & p : planes) {
        plane_bytes += (p.dense.size() + p.sparse.size() + p.indices.size()) * sizeof(uint32_t)
                     + p.params.size() * sizeof(uint16_t);
    }
    std::printf("\n=== host memory (by construction) ===\n");
    std::printf("  raw K shadow        : %.2f MiB  (%zu layers x %d tokens x %d floats)\n",
                (double) shadow_bytes / (1024.0 * 1024.0), layer_ids.size(), opt.n, E);
    std::printf("  packed planes       : %.2f MiB  (%d groups x %d heads x %zu layers)\n",
                (double) plane_bytes / (1024.0 * 1024.0), n_groups, Hkv, layer_ids.size());
    std::printf("  total               : %.2f MiB\n",
                (double) (shadow_bytes + plane_bytes) / (1024.0 * 1024.0));
    std::fflush(stdout);

    std::printf("\nRESULT: %s (%d failing gate(s))\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    return g_failures == 0 ? 0 : 1;
}
