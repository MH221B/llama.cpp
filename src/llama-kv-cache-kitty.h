#pragma once

#include "llama-kv-cache.h"
#include "llama-io.h"

#include "../ggml/src/ggml-kitty/kitty_layout.h"

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <stdexcept>

// Kitty K cache.
//
// Derives from llama_kv_cache rather than implementing llama_memory_i directly:
// llm_graph_context binds `const llama_kv_cache_context *`, so a standalone
// memory implementation cannot be plugged into attention at all. Inheritance
// gives the whole context, the cell bookkeeping and the ubatch machinery for
// free; only the K store path differs, because Kitty K is page-major.
//
// Storage (all in one backend buffer, because flash attention addresses the
// sink and the raw ring as byte offsets from K):
//   pages  [128*128, n_pages, H]  GGML_TYPE_KITTY, one block per page, page (p, h) at (p*H + h)*5248 B
//   sink   [128*H, 32]        F16, element (pos, h, c) = pos*128H + h*128 + c
//   raw    [128*H, 256]       F16, element (slot, h, c) = slot*128H + h*128 + c
//
// Scope: one sequence, append-only, bounded context, no shift, no state
// restore, no eviction. Everything outside that is rejected explicitly rather
// than silently mishandled.
class llama_kv_cache_kitty final : public llama_kv_cache {
public:
    llama_kv_cache_kitty(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const layer_reuse_cb &  reuse,
        const layer_share_cb &  share,
                 const char *   name_tag = "kitty")
        : llama_kv_cache(model, no_alloc, hparams, type_k, type_v, v_trans,
                         offload, unified, kv_size, n_seq_max, n_swa, swa_type,
                         mem_other, filter, reuse, share, name_tag) {
        if (type_k != GGML_TYPE_KITTY && type_v != GGML_TYPE_KITTY_V) {
            throw std::runtime_error("Kitty cache requires type_k == GGML_TYPE_KITTY or type_v == GGML_TYPE_KITTY_V");
        }
        if (n_seq_max != 1) {
            throw std::runtime_error("Kitty cache supports a single sequence");
        }
        if (get_n_stream() != 1) {
            throw std::runtime_error("Kitty cache supports a single stream");
        }
    }

    // init_batch / init_full / clear / seq_* are inherited from llama_kv_cache.
    // cpy_k_expand is overridden to stage, pack and write the F16 regions,
    // because a page-major K tensor cannot be written with ggml_set_rows.

    void cpy_k_expand(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs,
                      int32_t il, const slot_info & sinfo, const llama_ubatch & ubatch, ggml_cgraph * gf) const override;

    void cpy_v_expand(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs,
                      int32_t il, const slot_info & sinfo, const llama_ubatch & ubatch, ggml_cgraph * gf) const override;

    // Return the pack node of the current build so the attention reads V through
    // the write that produced it. Any other build (reserve, or a cache without
    // Kitty V) gets the plain cache tensor.
    ggml_tensor * get_v_storage_attn(int32_t il) const override {
        if ((size_t) il < v_write_node.size() && v_write_node[il] != nullptr) {
            return v_write_node[il];
        }
        return get_v_storage(il);
    }

    // The last pack of this build has every earlier pack as a source ancestor, so
    // attention reads K through the whole chain of page writes. A pack keeps the
    // page-major shape, so reshape it to the persistent K storage. Any other build
    // gets the plain cache tensor.
    ggml_tensor * get_k_storage_attn(ggml_context * ctx, int32_t il) const override {
        ggml_tensor * k = get_k_storage(il);
        if ((size_t) il >= k_pack_node.size() || k_pack_node[il] == nullptr) {
            return k;
        }
        return ggml_view_3d(ctx, k_pack_node[il], k->ne[0], k->ne[1], k->ne[2],
                k->nb[1], k->nb[2], 0);
    }

    bool get_can_shift() const override { return false; }

    // The write records below refer to tensors of the graph that is about to be
    // discarded; drop them before the next graph is built.
    void kitty_prepare_graph() const override {
        for (auto & writes : k_write_nodes) {
            writes.clear();
        }
        k_pack_node.assign(k_pack_node.size(), nullptr);
        v_write_node.assign(v_write_node.size(), nullptr);
    }

    // See llama_kv_cache::kitty_mask_dep.
    ggml_tensor * kitty_mask_dep(ggml_context * ctx, int32_t il, ggml_tensor * mask) const override {
        if ((size_t) il >= k_write_nodes.size()) {
            return mask;
        }

        // One element of each write minus itself: an exact zero that makes the
        // mask depend on that write. Every write targets its own destination view,
        // so each needs its own edge. The mask is f16, so the add is exact.
        //
        // The packed pages need no entry: attention takes K from the pack chain.
        for (ggml_tensor * w : k_write_nodes[il]) {
            ggml_tensor * one  = ggml_view_1d(ctx, w, 1, 0);
            ggml_tensor * zero = ggml_sub(ctx, one, one);
            ggml_tensor * dep  = ggml_repeat(ctx, zero, mask);

            mask = ggml_add(ctx, mask, dep);
        }

        return mask;
    }

    // A fresh sequence restarts at position 0, so every group has to be packed
    // again, and the carry buffers start empty.
    void clear(bool data) override {
        n_groups_packed = 0;
        pack_p0 = UINT32_MAX;
        pack_p1 = 0;
        pack_g0 = UINT32_MAX;
        pack_g1 = 0;
        carry_par = 0;
        llama_kv_cache::clear(data);
    }

    // A packed page is immutable, but speculative decoding can remove a suffix of
    // positions that were already packed. Rewind the packed-group counter to the
    // last group ending at or before the removal point; it is packed again when
    // its positions are refilled.
    //
    // The carry buffer stays usable: its accepted prefix is still correct, and the
    // next pack reads only that prefix. The stale tail is overwritten by the stage.
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override {
        const bool res = llama_kv_cache::seq_rm(seq_id, p0, p1);
        if (!res) {
            return res;
        }

        // Group g covers [32 + 128g, 160 + 128g); keep those that end at or
        // before p0. A full clear (p0 < 0) keeps none.
        uint32_t keep = 0;
        if (p0 >= 160) {
            keep = (uint32_t) ((p0 - 160) / 128) + 1;
        }
        if (keep < n_groups_packed) {
            n_groups_packed = keep;
        }

        // Force the next ubatch to recompute its pack range even if it happens
        // to have the same bounds as the rolled-back one.
        pack_p0 = UINT32_MAX;
        pack_p1 = 0;
        pack_g0 = UINT32_MAX;
        pack_g1 = 0;

        return res;
    }

    // Packed pages have no serializer, and a restored state would resume
    // decoding with n_groups_packed reset and the carry snapshot missing, so
    // the writer emits only a tag and the reader rejects it. Callers then
    // report a failed restore and reprocess the prompt instead of reading
    // pages that were never written back.
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1,
                     llama_state_seq_flags flags = 0) const override {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(flags);
        const uint32_t tag = 0x4B545930u; // "KTY0"
        io.write(&tag, sizeof(tag));
    }

    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1,
                    llama_state_seq_flags flags = 0) override {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(flags);
        uint32_t tag = 0;
        io.read(&tag, sizeof(tag));
        throw std::runtime_error("kitty cache has no state restore");
    }

private:
    // Number of leading groups already packed into pages. A group packs exactly
    // once, at the end of the ubatch in which its last token arrives; the whole
    // group is available then, either in the stage (it started in that ubatch)
    // or in the carry buffer (it started earlier).
    mutable uint32_t n_groups_packed = 0;

    // The ubatch currently being built, so the pack range is computed once per
    // ubatch instead of once per layer.
    mutable uint32_t pack_p0 = UINT32_MAX;
    mutable uint32_t pack_p1 = 0;
    mutable uint32_t pack_g0 = UINT32_MAX;
    mutable uint32_t pack_g1 = 0;

    // Which carry buffer holds the previous ubatch's group snapshot, and which
    // one this ubatch fills. Two buffers so the graph never reads and writes
    // the same bytes.
    mutable uint32_t carry_par = 0;
    mutable uint32_t pack_prev_carry = 0;
    mutable uint32_t pack_cur_carry  = 1;

    // Per layer, every node that wrote K storage in the build in progress.
    // kitty_mask_dep turns each into an ordering edge. Records live for one build:
    // kitty_prepare_graph clears them, since the ggml context is recycled and an
    // old pointer would alias whatever tensor now occupies that memory.
    mutable std::vector<std::vector<ggml_tensor *>> k_write_nodes;

    // Per layer, the last page pack of the graph build in progress, or nullptr.
    // Packs are chained through their pages operand, so this node has every
    // earlier pack of the same build as a source ancestor.
    mutable std::vector<ggml_tensor *> k_pack_node;

    mutable std::vector<ggml_tensor *> v_write_node;
};

inline void llama_kv_cache_kitty::cpy_v_expand(
        ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs,
        int32_t il, const slot_info & sinfo, const llama_ubatch & ubatch, ggml_cgraph * gf) const {
    ggml_tensor * v = get_v_storage(il);

    if (v == nullptr || v->type != GGML_TYPE_KITTY_V) {
        llama_kv_cache::cpy_v_expand(ctx, v_cur, v_idxs, il, sinfo, ubatch, gf);
        return;
    }

    GGML_UNUSED(v_idxs);
    GGML_UNUSED(sinfo);

    const int64_t n_tokens = v_cur->ne[2];
    if (n_tokens == 0) {
        return;
    }

    GGML_ASSERT((int64_t) ubatch.n_tokens == n_tokens && "Kitty: V tensor does not match the ubatch");

    // Graph sizing builds against a dummy ubatch whose positions are all zero
    // and never executes. Nothing may be recorded for it.
    if (n_tokens > 1 && ubatch.pos != nullptr && ubatch.pos[1] == ubatch.pos[0]) {
        return;
    }

    const uint32_t p0 = ubatch.pos != nullptr ? (uint32_t) ubatch.pos[0] : 0u;

    // v_cur is [D, H, n_tokens]; the pack wants [D, n_tokens, H] F16, the same
    // transform cpy_k_expand applies to K.
    ggml_tensor * stage = ggml_cont(ctx, ggml_permute(ctx, v_cur, 0, 2, 1, 3));
    if (stage->type != GGML_TYPE_F16) {
        stage = ggml_cast(ctx, stage, GGML_TYPE_F16);
    }

    ggml_tensor * packed = ggml_kitty_v_pack(ctx, stage, v, (int32_t) p0, (int32_t) n_tokens);
    ggml_build_forward_expand(gf, packed);

    // The attention reads V at these positions; order it after the write the
    // same way kitty_mask_dep orders K.
    if ((size_t) il >= v_write_node.size()) {
        v_write_node.resize((size_t) il + 1, nullptr);
    }
    v_write_node[il] = packed;
}

inline void llama_kv_cache_kitty::cpy_k_expand(
        ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs,
        int32_t il, const slot_info & sinfo, const llama_ubatch & ubatch, ggml_cgraph * gf) const {
    GGML_UNUSED(k_idxs);
    GGML_UNUSED(sinfo);

    const int64_t n_tokens = k_cur->ne[2];
    if (n_tokens == 0) {
        return;
    }

    GGML_ASSERT((int64_t) ubatch.n_tokens == n_tokens && "Kitty: K tensor does not match the ubatch");

    const int64_t n_heads = k_cur->ne[1];
    GGML_ASSERT(n_heads > 0 && k_cur->ne[0] == 128 && "Kitty K requires 128-wide heads");

    ggml_tensor * k = get_k_storage(il);

    // The cache is Kitty whenever either side is: with only V in Kitty format
    // the K side is a stock block type and uses the stock write path.
    if (k == nullptr || k->type != GGML_TYPE_KITTY) {
        llama_kv_cache::cpy_k_expand(ctx, k_cur, k_idxs, il, sinfo, ubatch, gf);
        return;
    }

    ggml_tensor * k_sink = get_k_sink(il);
    ggml_tensor * k_raw  = get_k_raw(il);

    GGML_ASSERT(k_sink != nullptr && k_raw != nullptr);

    // Graph sizing (graph_reserve) builds against a dummy ubatch whose positions
    // are all zero and never executes. Nothing may be recorded for it.
    if (n_tokens > 1 && ubatch.pos != nullptr && ubatch.pos[1] == ubatch.pos[0]) {
        return;
    }

    const uint32_t p0 = ubatch.pos != nullptr ? (uint32_t) ubatch.pos[0] : 0u;
    const uint32_t p1 = p0 + (uint32_t) n_tokens;

    // The cache is position-addressed: pages, sink and ring are all indexed by
    // absolute token position, so the ubatch positions are the source of truth.
    if (ubatch.pos != nullptr) {
        for (int64_t i = 1; i < n_tokens; ++i) {
            if ((uint32_t) ubatch.pos[i] != p0 + (uint32_t) i) {
                GGML_ABORT("Kitty requires contiguous, ascending positions");
            }
        }
    }

    // k_cur is [D, H, n_tokens]; the pack op takes [D, n_tokens, H] F16 and
    // asserts contiguity, so the permute needs a real copy and the projection
    // output (often F32) has to be narrowed to the F16 that sink/ring store.
    ggml_tensor * stage = ggml_cont(ctx, ggml_permute(ctx, k_cur, 0, 2, 1, 3));
    if (stage->type != GGML_TYPE_F16) {
        stage = ggml_cast(ctx, stage, GGML_TYPE_F16);
    }

    const size_t nb_row  = stage->nb[1];
    const size_t nb_head = stage->nb[2];
    GGML_UNUSED(nb_row);
    GGML_UNUSED(nb_head);

    // ---- groups that completed in this ubatch ---------------------------
    //
    // A group [32 + 128g, 64 + 128g) is packed once, as soon as all 128 of its
    // tokens exist. The source depends on where the group started:
    //   - inside this ubatch: straight from the stage;
    //   - before this ubatch (every decode step, and one group in any prefill
    //     that is not aligned to a group): the head of the group comes from the
    //     carry buffer the previous ubatch filled.
    // The raw ring cannot be that source: a ubatch large enough to overwrite a
    // ring slot still holding the group's first tokens destroys it before the
    // group completes.
    if (p0 != pack_p0 || p1 != pack_p1) {
        pack_p0 = p0;
        pack_p1 = p1;

        pack_prev_carry = carry_par;
        pack_cur_carry  = carry_par ^ 1u;
        carry_par      ^= 1u;

        uint32_t g = n_groups_packed;
        while (32u + (g + 1u)*128u <= p1) {
            ++g;
        }
        pack_g0 = n_groups_packed;
        pack_g1 = g;           // exclusive
        n_groups_packed = g;
    }

    // ---- attention sinks (positions 0..31, written once) ----------------
    //
    // The sink and ring are position-major: element (pos, h, c) sits at
    // pos*128*H + h*128 + c. That is exactly a *contiguous* [128, H, n_pos]
    // tensor, i.e. the stage transposed on (head, position). One cont node
    // therefore produces the whole region in cache layout, and every copy below
    // is contiguous to contiguous (a strided destination is not supported by the
    // Vulkan copy path and silently wrote the wrong bytes).
    ggml_tensor * by_pos = ggml_cont(ctx, ggml_permute(ctx, stage, 0, 2, 1, 3));

    const size_t nb_pos  = (size_t) 128*n_heads*sizeof(ggml_fp16_t); // one position, all heads
    const size_t nb_head2 = (size_t) 128*sizeof(ggml_fp16_t);        // one head, all channels

    // by_pos is contiguous, so a position range is one flat [128*H, n_pos] block;
    // viewing both sides as 2D keeps every copy row-major and offset-explicit in
    // a single stride, which is the shape the Vulkan copy path handles.
    ggml_tensor * by_pos_2d = ggml_view_2d(ctx, by_pos, 128*n_heads, n_tokens, nb_pos, 0);

    // Every K write of this layer, in build order. Each targets its own view, so
    // each needs its own ordering edge; see kitty_mask_dep.
    if ((size_t) il >= k_write_nodes.size()) {
        k_write_nodes.resize((size_t) il + 1);
    }
    auto & writes = k_write_nodes[il];
    writes.clear();

    const auto record_write = [&](ggml_tensor * write) {
        writes.push_back(write);
        ggml_build_forward_expand(gf, write);
    };

    if (p0 < 32u) {
        // Only the part of the sink this ubatch actually carries: a chunked
        // prefill or a token-by-token prompt delivers positions 0..31 across
        // several ubatches, and each of them has to land in its own row.
        const int64_t n_sink = (int64_t) (std::min<uint32_t>(32u, p1) - p0);

        ggml_tensor * src = ggml_view_2d(ctx, by_pos_2d, 128*n_heads, n_sink,
                by_pos_2d->nb[1], 0);
        ggml_tensor * dst = ggml_view_2d(ctx, k_sink, 128*n_heads, n_sink,
                k_sink->nb[1], (size_t) p0*k_sink->nb[1]);

        record_write(ggml_cpy(ctx, src, dst));
    }

    // ---- raw ring (the window flash attention still reads as F16) -------
    const uint32_t raw_len = kitty_raw_len(p1);
    const uint32_t raw_begin = p1 - raw_len;

    uint32_t a = std::max(raw_begin, p0);
    while (a < p1) {
        const uint32_t slot = a % 256u;
        const uint32_t b    = std::min<uint32_t>(p1, a + (256u - slot));
        const int64_t  len  = (int64_t) (b - a);

        ggml_tensor * src = ggml_view_2d(ctx, by_pos_2d, 128*n_heads, len,
                by_pos_2d->nb[1], (size_t) (a - p0)*nb_pos);
        ggml_tensor * dst = ggml_view_2d(ctx, k_raw, 128*n_heads, len,
                k_raw->nb[1], (size_t) slot*k_raw->nb[1]);

        record_write(ggml_cpy(ctx, src, dst));

        a = b;
    }

    // ---- commit the completed groups ------------------------------------
    ggml_tensor * carry_prev = get_k_carry(il, (int) pack_prev_carry);
    ggml_tensor * carry_cur  = get_k_carry(il, (int) pack_cur_carry);

    GGML_ASSERT(carry_prev != nullptr && carry_cur != nullptr);

    // Each pack takes the previous pack as its pages operand, so the last one is
    // an ancestor of all. Attention reads K from it (get_k_storage_attn), which
    // orders it after every page write without an extra op.
    ggml_tensor * packed_pages = get_k_pages(il);
    bool did_pack = false;

    for (uint32_t g = pack_g0; g < pack_g1; ++g) {
        const uint32_t start = 32u + g*128u;

        if (start >= p0) {
            // The whole group is in this ubatch's stage (prefill).
            packed_pages = ggml_kitty_pack(ctx, stage, packed_pages,
                    (int32_t) (start - p0), (int32_t) g, 1);
            ggml_build_forward_expand(gf, packed_pages);
            did_pack = true;
            continue;
        }

        // The group started before this ubatch: its head is the tail of the
        // previous ubatch's carry snapshot, its tail is the start of the stage.
        // Join them in position-major order, then flip to [c, pos, h].
        const int64_t head_len = (int64_t) (p0 - start);
        const int64_t tail_len = 128 - head_len;

        GGML_ASSERT(tail_len > 0 && tail_len <= n_tokens);

        ggml_tensor * head = ggml_view_2d(ctx, carry_prev, 128*n_heads, head_len,
                carry_prev->nb[1], 0);
        ggml_tensor * tail = ggml_view_2d(ctx, by_pos_2d, 128*n_heads, tail_len,
                by_pos_2d->nb[1], 0);
        ggml_tensor * gpos = ggml_concat(ctx, ggml_cont(ctx, head), ggml_cont(ctx, tail), 1);

        // [c, h, pos] view of the position-major block -> [c, pos, h] head-major
        ggml_tensor * gv3 = ggml_view_3d(ctx, gpos, 128, n_heads, 128,
                nb_head2, nb_pos, 0);
        ggml_tensor * ghm = ggml_cont(ctx, ggml_permute(ctx, gv3, 0, 2, 1, 3));

        packed_pages = ggml_kitty_pack(ctx, ghm, packed_pages, 0, (int32_t) g, 1);
        ggml_build_forward_expand(gf, packed_pages);
        did_pack = true;
    }

    if ((size_t) il >= k_pack_node.size()) {
        k_pack_node.resize((size_t) il + 1, nullptr);
    }
    k_pack_node[il] = did_pack ? packed_pages : nullptr;

    // ---- snapshot the group still being filled --------------------------
    //
    // The next ubatch needs the head of the group it will complete. Keep a full
    // snapshot of this ubatch's trailing group in the other carry buffer: rows
    // already written by earlier ubatches are copied across, rows from this
    // ubatch come from the stage. A group can span more than two ubatches, so
    // the snapshot is always the whole group, never just the new part.
    if (p1 > 32u) {
        const uint32_t g_last = (p1 - 1u - 32u)/128u;
        const uint32_t gs     = 32u + g_last*128u;
        const uint32_t ws     = std::max(gs, p0);          // first new position
        const uint32_t we     = std::min<uint32_t>(p1, gs + 128u);

        if (ws > gs) {
            ggml_tensor * src = ggml_view_2d(ctx, carry_prev, 128*n_heads, ws - gs,
                    carry_prev->nb[1], 0);
            ggml_tensor * dst = ggml_view_2d(ctx, carry_cur, 128*n_heads, ws - gs,
                    carry_cur->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));
        }
        if (we > ws) {
            ggml_tensor * src = ggml_view_2d(ctx, by_pos_2d, 128*n_heads, we - ws,
                    by_pos_2d->nb[1], (size_t) (ws - p0)*nb_pos);
            ggml_tensor * dst = ggml_view_2d(ctx, carry_cur, 128*n_heads, we - ws,
                    carry_cur->nb[1], (size_t) (ws - gs)*carry_cur->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));
        }
    }
}
