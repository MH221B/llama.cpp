// White-box regression test for the Kitty K write order.
//
// Attention must be a graph descendant of every node that writes the K it reads:
// page packs, sink copies and ring copies. Otherwise the backend may run it first
// and read memory that was never written.
//
// Guards: a pack absent from the attention closure (packs were expanded but never
// referenced), a sink or ring copy absent from it (only the last copy was
// recorded), and a stale node from a previous build (the ggml context is reused).

#include "llama.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "ggml-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-kitty.h"
#include "llama-model.h"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <unordered_set>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++n_fail; \
    } \
} while (0)

// The tensor a view chain starts from. ggml collapses views at creation, so one
// hop is normally enough; the loop also covers the self-referencing cast nodes.
static const ggml_tensor * base_of(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool same_shape(const ggml_tensor * a, const ggml_tensor * b) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (a->ne[i] != b->ne[i] || a->nb[i] != b->nb[i]) {
            return false;
        }
    }
    return true;
}

static void collect_closure(const ggml_tensor * node, std::unordered_set<const ggml_tensor *> & out) {
    if (node == nullptr || !out.insert(node).second) {
        return;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        collect_closure(node->src[i], out);
    }
}

// Number of KV heads. Two heads keep the page-major shape of a pack distinct
// from the [128*n_heads, kv_size] shape of the persistent K storage, which is
// what the attention K is reshaped from.
static const int64_t N_HEADS = 2;

// A cache with one layer, two KV heads of width 128, and real CPU buffers, so the
// region offsets are set on the persistent K tensor as in production.
struct fixture {
    std::unique_ptr<llama_model>          model;
    std::unique_ptr<llama_kv_cache_kitty> cache;

    explicit fixture(uint32_t kv_size) {
        model.reset(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));

        model->hparams = {};
        model->hparams.n_layer_all        = 1;
        model->hparams.n_head_arr[0]      = (uint32_t) N_HEADS;
        model->hparams.n_head_kv_arr[0]   = (uint32_t) N_HEADS;
        model->hparams.n_ff_arr[0]        = 1;
        model->hparams.n_embd_head_k_full = 128;
        model->hparams.n_embd_head_v_full = 128;
        model->hparams.n_rot_full         = 128;
        std::iota(model->hparams.kv_source_impl.begin(), model->hparams.kv_source_impl.end(), 0);

        model->layers.resize(1);

        cache = std::make_unique<llama_kv_cache_kitty>(
                *model, /*no_alloc = */ false, model->hparams,
                GGML_TYPE_KITTY, GGML_TYPE_F16, /*v_trans = */ false,
                /*offload = */ false, /*unified = */ true,
                kv_size, /*n_seq_max = */ 1, /*n_swa = */ 0, LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr);
    }
};

struct ctx_holder {
    ggml_context * ctx = nullptr;

    ctx_holder() {
        ggml_init_params params = {
            /* .mem_size   = */ 64u*1024u*1024u,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ false,
        };
        ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);
    }

    ~ctx_holder() {
        ggml_free(ctx);
    }

    ggml_cgraph * new_graph() {
        return ggml_new_graph(ctx);
    }
};

// Builds one ubatch the way llm_graph_context does: store K, then read the K,
// V and mask for the attention node, then expand it.
static ggml_tensor * build_graph(
        llama_kv_cache_kitty & cache,
        ggml_context * ctx,
        ggml_cgraph * gf,
        uint32_t p0,
        uint32_t n_tokens,
        std::vector<llama_pos> & pos) {
    const uint32_t kv_size = cache.get_size();

    pos.resize(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        pos[i] = (llama_pos) (p0 + i);
    }

    llama_ubatch ubatch = {};
    ubatch.n_tokens = n_tokens;
    ubatch.n_seqs   = 1;
    ubatch.pos      = pos.data();

    llama_kv_cache::slot_info sinfo = {};
    sinfo.s0 = 0;
    sinfo.s1 = 0;

    ggml_tensor * k_cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, N_HEADS, n_tokens);

    cache.kitty_prepare_graph();
    cache.cpy_k_expand(ctx, k_cur, nullptr, 0, sinfo, ubatch, gf);

    ggml_tensor * k = cache.get_k(ctx, 0, kv_size, sinfo);
    ggml_tensor * v = cache.get_v(ctx, 0, kv_size, sinfo);

    ggml_tensor * kq_mask     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv_size, 1, 1, 1);
    ggml_tensor * kq_mask_ord = cache.kitty_mask_dep(ctx, 0, kq_mask);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 1, N_HEADS, 1);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q,
            ggml_permute(ctx, k, 0, 2, 1, 3), v, kq_mask_ord, 1.0f, 0.0f, 0.0f);

    ggml_build_forward_expand(gf, out);

    return out;
}

struct counts {
    size_t packs = 0;
    size_t sink  = 0;
    size_t ring  = 0;
};

// Walks the attention closure and asserts that every K write of this graph is in
// it. Returns the number of nodes found so the caller can check the case shape.
static counts inspect(
        ggml_cgraph * gf,
        ggml_tensor * fa,
        const ggml_tensor * k_sink,
        const ggml_tensor * k_raw) {
    std::unordered_set<const ggml_tensor *> srcs;
    collect_closure(fa, srcs);

    counts c = {};

    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * node = gf->nodes[i];

        if (node->op == GGML_OP_KITTY_PACK) {
            ++c.packs;
            CHECK(srcs.count(node) == 1);
            continue;
        }

        if (node->op == GGML_OP_CPY) {
            const ggml_tensor * b = base_of(node);
            if (b == k_sink) {
                ++c.sink;
                CHECK(srcs.count(node) == 1);
            } else if (b == k_raw) {
                ++c.ring;
                CHECK(srcs.count(node) == 1);
            }
        }
    }

    return c;
}

// Initial prefill [0, 512): 3 packs, one sink write, one ring write.
static void test_prefill_512() {
    fixture    f(640);
    ctx_holder c;
    ggml_cgraph * gf = c.new_graph();

    std::vector<llama_pos> pos;
    ggml_tensor * fa = build_graph(*f.cache, c.ctx, gf, 0, 512, pos);

    const ggml_tensor * k_sink = f.cache->get_k_sink(0);
    const ggml_tensor * k_raw  = f.cache->get_k_raw(0);

    const counts n = inspect(gf, fa, k_sink, k_raw);
    CHECK(n.packs == 3);
    CHECK(n.sink  == 1);
    CHECK(n.ring  == 1);

    // The attention K is reshaped from the last pack: same bytes as the
    // persistent K storage, so the flash attention offsets stay valid.
    const ggml_tensor * k_storage = f.cache->get_k_storage(0);
    const ggml_tensor * k_attn    = f.cache->get_k_storage_attn(c.ctx, 0);

    CHECK(k_attn != k_storage);
    CHECK(k_attn->data == k_storage->data);
    CHECK(same_shape(k_attn, k_storage));
    CHECK(base_of(k_attn) == base_of(k_storage));

    // The region descriptor belongs to the persistent tensor's buffer and every
    // view built from it inherits it, so the attention K carries it too.
    struct ggml_kitty_regions reg_storage = {};
    struct ggml_kitty_regions reg_attn    = {};
    CHECK(ggml_kitty_get_regions(k_storage, &reg_storage));
    CHECK(ggml_kitty_get_regions(k_attn, &reg_attn));
    CHECK(reg_attn.sink_off == reg_storage.sink_off &&
          reg_attn.raw_off  == reg_storage.raw_off  &&
          reg_attn.raw_len  == reg_storage.raw_len);
}

// Initial prefill [0, 640): wraps the 256-slot ring, so 4 packs, one sink write
// and two ring writes.
static void test_prefill_640() {
    fixture    f(640);
    ctx_holder c;
    ggml_cgraph * gf = c.new_graph();

    std::vector<llama_pos> pos;
    ggml_tensor * fa = build_graph(*f.cache, c.ctx, gf, 0, 640, pos);

    const counts n = inspect(gf, fa, f.cache->get_k_sink(0), f.cache->get_k_raw(0));
    CHECK(n.packs == 4);
    CHECK(n.sink  == 1);
    CHECK(n.ring  == 2);
}

// Prefill [0, 160): exactly one completed group.
static void test_single_pack() {
    fixture    f(640);
    ctx_holder c;
    ggml_cgraph * gf = c.new_graph();

    std::vector<llama_pos> pos;
    ggml_tensor * fa = build_graph(*f.cache, c.ctx, gf, 0, 160, pos);

    const counts n = inspect(gf, fa, f.cache->get_k_sink(0), f.cache->get_k_raw(0));
    CHECK(n.packs == 1);
    CHECK(n.sink  == 1);
    CHECK(n.ring  == 1);
}

// A group that completes across a ubatch boundary is packed from the carry
// buffer. Its pack must still be an ancestor of the attention of that ubatch,
// and the graph must not reach back into the previous graph.
static void test_carry() {
    fixture    f(640);
    ctx_holder c;
    std::vector<llama_pos> pos;

    const ggml_tensor * k_sink = f.cache->get_k_sink(0);
    const ggml_tensor * k_raw  = f.cache->get_k_raw(0);

    ggml_cgraph * gf1 = c.new_graph();
    ggml_tensor * fa1 = build_graph(*f.cache, c.ctx, gf1, 0, 128, pos);

    std::unordered_set<const ggml_tensor *> nodes1;
    for (int i = 0; i < gf1->n_nodes; ++i) {
        nodes1.insert(gf1->nodes[i]);
    }

    const counts n1 = inspect(gf1, fa1, k_sink, k_raw);
    CHECK(n1.packs == 0);
    CHECK(n1.sink  == 1);
    CHECK(n1.ring  == 1);

    // Positions [128, 160) complete the group that started at 32, whose head is
    // in the carry buffer: one pack, one ring write, no sink write.
    ggml_cgraph * gf2 = c.new_graph();
    ggml_tensor * fa2 = build_graph(*f.cache, c.ctx, gf2, 128, 32, pos);

    const counts n2 = inspect(gf2, fa2, k_sink, k_raw);
    CHECK(n2.packs == 1);
    CHECK(n2.sink  == 0);
    CHECK(n2.ring  == 1);

    std::unordered_set<const ggml_tensor *> srcs2;
    collect_closure(fa2, srcs2);
    size_t stale = 0;
    for (const ggml_tensor * node : srcs2) {
        if (nodes1.count(node) != 0) {
            ++stale;
        }
    }
    CHECK(stale == 0);

    // A decode step completes no group: the attention reads the persistent K
    // tensor and the mask still depends on the ring write.
    ggml_cgraph * gf3 = c.new_graph();
    ggml_tensor * fa3 = build_graph(*f.cache, c.ctx, gf3, 160, 1, pos);

    const counts n3 = inspect(gf3, fa3, k_sink, k_raw);
    CHECK(n3.packs == 0);
    CHECK(n3.sink  == 0);
    CHECK(n3.ring  == 1);
    CHECK(f.cache->get_k_storage_attn(c.ctx, 0) == f.cache->get_k_storage(0));
}

// kitty_prepare_graph drops the per-build records. Nothing may be recorded for
// the next build, and the mask must be handed back untouched.
static void test_prepare_graph() {
    fixture    f(640);
    ctx_holder c;
    std::vector<llama_pos> pos;

    ggml_cgraph * gf1 = c.new_graph();
    ggml_tensor * fa1 = build_graph(*f.cache, c.ctx, gf1, 0, 512, pos);
    (void) fa1;

    std::unordered_set<const ggml_tensor *> nodes1;
    for (int i = 0; i < gf1->n_nodes; ++i) {
        nodes1.insert(gf1->nodes[i]);
    }

    // The next build starts with cleared records: a decode step records a ring
    // write but no pack, so the K hook must return the storage.
    ggml_cgraph * gf2 = c.new_graph();
    ggml_tensor * fa2 = build_graph(*f.cache, c.ctx, gf2, 512, 1, pos);

    std::unordered_set<const ggml_tensor *> srcs2;
    collect_closure(fa2, srcs2);
    size_t stale = 0;
    for (const ggml_tensor * node : srcs2) {
        if (nodes1.count(node) != 0) {
            ++stale;
        }
    }
    CHECK(stale == 0);

    f.cache->kitty_prepare_graph();
    CHECK(f.cache->get_k_storage_attn(c.ctx, 0) == f.cache->get_k_storage(0));

    ggml_tensor * mask = ggml_new_tensor_4d(c.ctx, GGML_TYPE_F16, 640, 1, 1, 1);
    CHECK(f.cache->kitty_mask_dep(c.ctx, 0, mask) == mask);
}

int main() {
    std::printf("kitty attention order test\n");

    llama_backend_init();

    test_prefill_512();
    test_prefill_640();
    test_single_pack();
    test_carry();
    test_prepare_graph();

    llama_backend_free();

    if (n_fail != 0) {
        std::printf("%d check(s) failed\n", n_fail);
        return 1;
    }

    std::printf("all checks passed\n");
    return 0;
}
