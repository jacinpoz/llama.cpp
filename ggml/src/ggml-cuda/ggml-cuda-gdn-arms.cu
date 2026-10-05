// The GDN family's SSM fusion arms: the conv-input fold and the conv + l2_norm + gate/beta pre-scan chain.
//
// Split out of mmvq.cu (an upstream hub) by the patch-restructure campaign, T4 / LAYER-MAP.md §5.2 item H-1:
// these are the GDN family's matchers, they were implemented in F2's hottest TU, and every symbol they touch is
// either common.cuh or one of mmvq's public entry points -- so the move is verbatim and the call is DOWNWARD
// (F3 -> F2), the direction the layer rule allows.  Nothing here is a kernel: the launches they set up stay in
// mmvq.cu behind `ggml_cuda_mul_mat_vec_q` / `ggml_cuda_op_ssm_conv_l2_gatebeta`.
#include "common.cuh"
#include "gdn-conv.cuh"              // ggml_cuda_gdn_conv_match (the pre-scan reads the conv pattern's node indices)
#include "mmvq.cuh"                 // ggml_cuda_mul_mat_vec_q, _should_fuse_mul_mat_vec_q, op_ssm_conv_l2_gatebeta,
                                    // the table-id enum + host selector, mmvq_gdn_epi_{type,m,find,log}
#include "mmvq-rdna.cuh"            // mmvq_rdna3_0_small_m_weight (self-contained; needs the enum from mmvq.cuh)
#include "ggml-cuda-gdn-arms.cuh"
#include "ggml-cuda-try-fuse.cuh"
#include "megakernel-host.cuh"
#include "ssm-conv.cuh"
#include "gdn-gates.cuh"

#include <cstdlib>                  // getenv / atoi (the two kill switches)

thread_local std::unordered_map<const ggml_tensor *, ggml_cuda_conv_state_src> g_conv_state_srcs;
thread_local std::unordered_set<const ggml_tensor *>                            g_conv_elided_cpys;

// GDN decode conv as one MK_OP_GDN_CONV launch (GGML_CUDA_GDN_CONV_FUSED=1): the qkv matvec drops its conv-input
// epilogue and writes a scratch buffer, then one kernel gathers the conv state in place, writes the snapshot,
// runs SSM_CONV + SILU and both q/k l2 norms. The CONCAT, snapshot CPY, SSM_CONV, SILU and the four norm nodes are
// skipped. The layer roles come from the megakernel matcher, run once per graph.
static thread_local std::unordered_map<const ggml_tensor *, mk_match_op> g_gdn_conv_ops;
static thread_local uint64_t                                              g_gdn_conv_uid = 0;

void ggml_cuda_gdn_conv_prepare(ggml_cgraph * cgraph, const bool single_stream) {
    static const bool enabled = getenv("GGML_CUDA_GDN_CONV_FUSED") != nullptr && atoi(getenv("GGML_CUDA_GDN_CONV_FUSED")) == 1;
    if (!enabled || !single_stream) {
        g_gdn_conv_ops.clear();
        g_gdn_conv_uid = 0;
        return;
    }
    if (cgraph->uid != 0 && cgraph->uid == g_gdn_conv_uid) {
        return;
    }
    g_gdn_conv_uid = cgraph->uid;
    g_gdn_conv_ops.clear();
    const mk_match m = mk_match_graph(cgraph);
    if (!m.ok && getenv("GGML_CUDA_GDN_CONV_FUSED_DEBUG") != nullptr) {
        GGML_LOG_INFO("%s: no GDN conv fusion: %s\n", __func__, m.reason.c_str());
    }
    for (const mk_match_op & op : m.ops) {
        if (op.kind == MK_HOP_GDN_CONV) {
            g_gdn_conv_ops[op.t[3]] = op;
        }
    }
}

// A layer the fused conv was matched for: the conv-input epilogue does not step aside for the GDN direct conv
// there, so the decode form below (and with it the fused conv) owns the layer.
static bool ggml_cuda_gdn_conv_fused_layer(const ggml_tensor * qkv) {
    return !g_gdn_conv_ops.empty() && g_gdn_conv_ops.count(qkv) != 0;
}

struct ggml_cuda_gdn_conv_plan {
    mk_gdn_conv_params  p;
    const ggml_tensor * skip[6];
};

// i: the qkv MUL_MAT, j: its conv-input CONCAT, cpy: the snapshot CPY. Requires the decode form (conv-state gather
// elided). Every written or read range is checked against the nodes that still run between i and the last skipped
// node, since the kernel runs at i.
static bool ggml_cuda_gdn_conv_make_plan(const ggml_cgraph * cgraph, const int i, const int j, const ggml_tensor * s0,
        const ggml_tensor * cpy, const ggml_cuda_conv_state_src & st, ggml_cuda_gdn_conv_plan & plan) {
    const auto it = g_gdn_conv_ops.find(cgraph->nodes[i]);
    if (it == g_gdn_conv_ops.end() || cpy == nullptr) {
        return false;
    }
    const ggml_tensor * const * t = it->second.t;
    const ggml_tensor * silu = t[0], * qs = t[1], * ks = t[2], * qkv = t[3], * kern = t[6], * conv = t[7], * qn = t[8], * kn = t[9];
    const ggml_tensor * cat = cgraph->nodes[j];
    if (t[4] != s0 || t[5] != cpy || conv->src[0] != cat) {
        return false;
    }

    constexpr int64_t S = mk_gdn_conv<1>::threads;
    const int64_t C = qkv->ne[0];
    const ggml_tensor * x0 = qn->src[0];
    const ggml_tensor * x1 = kn->src[0];
    const int64_t H = x0->ne[1];
    if (qkv->ne[1] != 1 || cat->ne[0] != mk_gdn_conv<1>::d_conv || cat->ne[1] != C || C % S != 0 || 2*H*S > C ||
            kern->ne[0] != mk_gdn_conv<1>::d_conv || kern->ne[1] != C || !ggml_is_contiguous(kern) || kern->type != GGML_TYPE_F32 ||
            silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu) || silu->ne[0] != C || ggml_nelements(silu) != C) {
        return false;
    }
    for (const ggml_tensor * x : { x0, x1 }) {
        if (x->view_src != silu || x->type != GGML_TYPE_F32 || x->ne[0] != S || x->ne[1] != H || x->ne[2] != 1 || x->ne[3] != 1 ||
                x->nb[0] != sizeof(float) || x->nb[1] != S*sizeof(float)) {
            return false;
        }
    }
    if (x0->view_offs != 0 || x1->view_offs != (size_t) (H*S*sizeof(float))) {
        return false;
    }
    for (const ggml_tensor * o : { qs, ks }) {
        if (o->type != GGML_TYPE_F32 || !ggml_is_contiguous(o) || !ggml_are_same_shape(o, x0)) {
            return false;
        }
    }
    if (qn->type != GGML_TYPE_F32 || kn->type != GGML_TYPE_F32 || memcmp(qn->op_params, kn->op_params, sizeof(float)) != 0 ||
            memcmp(qs->op_params, ks->op_params, 2*sizeof(float)) != 0) {
        return false;
    }

    const int end = std::min(cgraph->n_nodes, i + 96);
    auto index_of = [&](const ggml_tensor * n) {
        for (int k = i; k < end; ++k) {
            if (cgraph->nodes[k] == n) {
                return k;
            }
        }
        return -1;
    };
    auto single_use = [&](const int k) {
        return k >= 0 && ggml_node_get_use_count(cgraph, k) == 1 && !(cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT);
    };
    // the qkv result only reaches the CONCAT, so it may live in scratch memory
    for (int k = i; k < j; ++k) {
        if (!single_use(k) || (k > i && !ggml_op_is_empty(cgraph->nodes[k]->op))) {
            return false;
        }
    }
    const int i_cat = j;
    if (ggml_node_get_use_count(cgraph, i_cat) != 2 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) || !single_use(index_of(cpy->src[0]))) {
        return false;
    }
    const int i_conv = index_of(conv), i_silu = index_of(silu), i_qn = index_of(qn), i_qs = index_of(qs), i_kn = index_of(kn), i_ks = index_of(ks);
    if (!single_use(i_conv) || !single_use(i_qn) || !single_use(i_kn) || i_silu < 0 || i_qs < 0 || i_ks < 0) {
        return false;
    }
    const int last = std::max({ i_conv, i_silu, i_qn, i_qs, i_kn, i_ks });

    const ggml_tensor * skip[6] = { conv, silu, qn, qs, kn, ks };
    const ggml_tensor * writes[4] = { silu, qs, ks, cpy->src[1] };
    const ggml_tensor * reads[2]  = { s0->src[0], kern };
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
            return false;
        }
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (int k = j + 1; k <= last; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == cpy || std::find(std::begin(skip), std::end(skip), n) != std::end(skip) || ggml_cuda_is_view_or_noop(n) ||
                (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        for (const ggml_tensor * w : writes) {
            if (overlaps(n, w)) {
                return false;
            }
            for (int sidx = 0; sidx < GGML_MAX_SRC; ++sidx) {
                if (overlaps(n->src[sidx], w)) {
                    return false;
                }
            }
        }
        for (const ggml_tensor * r : reads) {
            if (overlaps(n, r)) {
                return false;
            }
        }
    }

    float eps, scale[2];
    memcpy(&eps, qn->op_params, sizeof(float));
    memcpy(scale, qs->op_params, 2*sizeof(float));

    mk_gdn_conv_params & p = plan.p;
    p = {};
    p.x                 = nullptr;
    p.state_src         = st.base;
    p.state_ids         = st.ids;
    p.state_row_stride  = st.row_stride;
    p.state_dst         = (float *) cpy->src[1]->data;
    p.state_slot_stride = 0;
    p.n_slots           = 1;
    p.w                 = (const float *) kern->data;
    p.bias              = nullptr;
    p.y                 = (float *) silu->data;
    p.q_out             = (float *) qs->data;
    p.k_out             = (float *) ks->data;
    p.C                 = (int) C;
    p.n_qk_heads        = (int) H;
    p.eps               = eps;
    p.scale             = scale[0];
    p.scale_bias        = scale[1];
    p.n_tokens          = 1;
    p.launch            = nullptr;
    std::copy(std::begin(skip), std::end(skip), plan.skip);
    return true;
}

bool ggml_cuda_match_conv_input_fusion(const ggml_cgraph * cgraph, const int i, int & j_out, const ggml_tensor *& s0_out) {
    static const bool disable_ssm_conv_in = [] { const char * e = getenv("GGML_CUDA_DISABLE_SSM_CONV_IN"); return e != nullptr && std::atoi(e); }();
    const ggml_tensor * node = cgraph->nodes[i];
    if (disable_ssm_conv_in || node->op != GGML_OP_MUL_MAT || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_cuda_should_fuse_mul_mat_vec_q(node)) {
        return false;
    }
    const int scan_end = std::min(cgraph->n_nodes, i + 8);
    for (int j = i + 1; j < scan_end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op != GGML_OP_CONCAT || n->op_params[0] != 0) {
            continue;
        }
        if (n->type != GGML_TYPE_F32) {
            continue;
        }
        const ggml_tensor * s1 = n->src[1];
        while (s1 != nullptr && s1->view_src != nullptr) {
            s1 = s1->view_src;
        }
        if (s1 != node) {
            continue;
        }
        const ggml_tensor * s0 = n->src[0];
        while (s0 != nullptr && s0->view_src != nullptr) {
            s0 = s0->view_src;
        }
        if (s0 == nullptr || s0->op != GGML_OP_GET_ROWS || s0->type != GGML_TYPE_F32) {
            continue;
        }
        // the GDN direct conv takes this concat (decode included on RDNA4 / RDNA3_0): it reads the plain matmul output
        // and the conv state itself, so this epilogue must not consume the concat (it would skip the plain store)
        ggml_cuda_gdn_conv_match gdn_m;
        if (!ggml_cuda_gdn_conv_fused_layer(node) && ggml_cuda_gdn_conv_match_at_concat(cgraph, j, gdn_m)) {
            continue;
        }
        // conv_input [cs, C] = states [(cs-1)*C] + qkv [C], dim 0
        const int64_t C = n->ne[1] * n->ne[2] * n->ne[3];
        const int64_t cs = n->ne[0];
        if (cs < 2 || n->ne[1] != s1->ne[0]) {
            continue;
        }
        const int64_t src0_elems = s0->ne[0] * s0->ne[1] * s0->ne[2];
        const int64_t src1_elems = s1->ne[0] * s1->ne[1] * s1->ne[2];
        if (src0_elems != (cs - 1) * C || src1_elems != C) {
            continue;
        }
        int out_nodes[] = { j };
        if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, out_nodes, 1)) {
            continue;
        }
        // the conv states GET_ROWS must be scheduled before this matmul so the epilogue reads
        // fresh states (the read is not a graph edge)
        bool states_ready = false;
        for (int k = 0; k < i; ++k) {
            if (cgraph->nodes[k] == s0) {
                states_ready = true;
                break;
            }
        }
        if (!states_ready) {
            continue;
        }
        j_out  = j;
        s0_out = s0;
        return true;
    }
    return false;
}

// The CPY that stores conv_input columns 1..cs-1 (conv_state_last) into a contiguous cache row.
static const ggml_tensor * ggml_cuda_find_conv_state_cpy(const ggml_cgraph * cgraph, const int j_concat) {
    const ggml_tensor * n  = cgraph->nodes[j_concat];
    const int64_t       cs = n->ne[0];
    const int64_t       C  = n->ne[1];
    const int end = std::min(cgraph->n_nodes, j_concat + 8);
    for (int k = j_concat + 1; k < end; ++k) {
        const ggml_tensor * cpy = cgraph->nodes[k];
        if (cpy->op != GGML_OP_CPY) {
            continue;
        }
        const ggml_tensor * last = cpy->src[0];
        const ggml_tensor * dst  = cpy->src[1];
        if (last->op == GGML_OP_VIEW && last->view_src == n && last->view_offs == sizeof(float) &&
                last->ne[0] == cs - 1 && last->ne[1] == C && last->ne[2] == 1 && last->ne[3] == 1 && last->nb[1] == n->nb[1] &&
                dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && ggml_nelements(dst) == (cs - 1)*C &&
                cpy->type == GGML_TYPE_F32 && ggml_node_get_use_count(cgraph, k) == 0 && !(cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return cpy;
        }
    }
    return nullptr;
}

// An output computed before its node goes to a private buffer: the graph allocator may still be using the
// tensor's own bytes for other tensors until that node. The tensor and its views point at the private buffer
// for the rest of this evaluation (kernels launched or captured from here on read it) and are restored after.
static thread_local std::vector<std::pair<ggml_tensor *, void *>> g_redirected;
static thread_local int g_redirect_slot = 0;

static void ggml_cuda_redirect_early_output(ggml_cgraph * cgraph, ggml_tensor * t) {
    static std::vector<std::pair<void *, size_t>> buffers; // per slot, kept: captured graphs keep using them
    const size_t nbytes = ggml_nbytes(t);
    if ((size_t) g_redirect_slot >= buffers.size()) {
        buffers.emplace_back(nullptr, 0);
    }
    auto & buf = buffers[g_redirect_slot++];
    if (buf.second < nbytes) {
        GGML_ASSERT(buf.first == nullptr && "early-output buffer size changed for a slot");
        CUDA_CHECK(cudaMalloc(&buf.first, nbytes));
        buf.second = nbytes;
    }
    char * old_base = (char *) t->data;
    auto patch = [&](ggml_tensor * v) {
        if (v == nullptr) {
            return;
        }
        const ggml_tensor * root = v;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        if (root != t && v != t) {
            return;
        }
        for (const auto & r : g_redirected) {
            if (r.first == v) {
                return;
            }
        }
        g_redirected.emplace_back(v, v->data);
        v->data = (char *) buf.first + ((char *) v->data - old_base);
    };
    patch(t);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        patch(cgraph->nodes[i]);
        for (int sidx = 0; sidx < GGML_MAX_SRC; ++sidx) {
            patch(cgraph->nodes[i]->src[sidx]);
        }
    }
}

void ggml_cuda_restore_early_outputs() {
    for (auto it = g_redirected.rbegin(); it != g_redirected.rend(); ++it) {
        it->first->data = it->second;
    }
    g_redirected.clear();
    g_redirect_slot = 0;
}

// Path F: the GDN z projection reads the same normed input as the qkv projection, so both can run as one
// launch at the qkv node. Returns z's node index, or -1. z is then written early into a private buffer
// (ggml_cuda_redirect_early_output), since the graph allocator reuses z's own bytes until z's node.
static int ggml_cuda_find_mmvq_pair(const ggml_cgraph * cgraph, const int i_qkv, const int i_last_fused) {
    static const bool enabled = getenv("GGML_CUDA_MULTI_OP") != nullptr;
    static const bool dbg = getenv("GGML_CUDA_MULTI_OP_DEBUG") != nullptr;
    const ggml_tensor * qkv = cgraph->nodes[i_qkv];
    if (!enabled || (qkv->src[0]->type != GGML_TYPE_Q6_K && qkv->src[0]->type != GGML_TYPE_IQ4_XS) ||
            qkv->ne[1] != 1 || qkv->src[2] != nullptr) {
        if (dbg && enabled) { fprintf(stderr, "mmvq pair: qkv %s rejected (type %s, ne1 %lld)\n", qkv->name, ggml_type_name(qkv->src[0]->type), (long long) qkv->ne[1]); }
        return -1;
    }
    const int end = std::min(cgraph->n_nodes, i_last_fused + 48);
    for (int k = i_qkv + 1; k < end; ++k) {
        const ggml_tensor * z = cgraph->nodes[k];
        if (z->op != GGML_OP_MUL_MAT || z->src[1] != qkv->src[1]) {
            continue;
        }
        // the small alpha/beta gate projections read the same input; keep looking for z
        if (z->src[0]->type != GGML_TYPE_IQ4_XS || z->ne[1] != 1 || z->src[2] != nullptr ||
                (z->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        return k;
    }
    if (dbg) { fprintf(stderr, "mmvq pair: no z found after %s (searched to %d)\n", qkv->name, end); }
    return -1;
}

// SSM conv-input fusion: the qkv_mixed MUL_MAT output feeds the last row of an interleaved
// [conv_kernel_size, channels] conv input (via view nodes and a dim-0 CONCAT); fold the concat into
// the mmvq epilogue.  Returns the number of nodes to skip (j - i), 0 otherwise.
// GGML_CUDA_DISABLE_SSM_CONV_IN=1 turns it off.
int ggml_cuda_ssm_conv_in_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    int j = -1;
    const ggml_tensor * s0 = nullptr;
    if (!ggml_cuda_match_conv_input_fusion(cgraph, i, j, s0)) {
        return 0;
    }
    const ggml_tensor * n = cgraph->nodes[j];
    ggml_cuda_mm_fusion_args_host fusion_data{};
    fusion_data.conv_input       = n;
    fusion_data.conv_states      = s0;
    fusion_data.conv_kernel_size = n->ne[0];
    const ggml_cuda_mm_fusion_args_host * fusion = &fusion_data;
    ggml_tensor * qkv_dst = node;
    ggml_tensor   qkv_plain;
    ggml_cuda_pool_alloc<float> qkv_buf(ctx.pool());
    ggml_cuda_gdn_conv_plan conv_plan;
    bool conv_fused = false;
    const auto it = g_conv_state_srcs.find(s0);
    if (it != g_conv_state_srcs.end() && !g_gdn_conv_ops.empty()) {
        const ggml_tensor * cpy = ggml_cuda_find_conv_state_cpy(cgraph, j);
        conv_fused = ggml_cuda_gdn_conv_make_plan(cgraph, i, j, s0, cpy, it->second, conv_plan);
        if (conv_fused) {
            memcpy(&qkv_plain, node, sizeof(ggml_tensor));
            qkv_plain.data = qkv_buf.alloc(ggml_nelements(node));
            qkv_dst        = &qkv_plain;
            fusion         = nullptr;
            conv_plan.p.x  = qkv_buf.get();
            g_conv_elided_cpys.insert(cpy);
            for (const ggml_tensor * t : conv_plan.skip) {
                g_precomputed_nodes.insert(t);
            }
            g_conv_state_srcs.erase(it);
        }
    }
    if (!conv_fused && it != g_conv_state_srcs.end()) {
        // decode form: states read from the cache row, shifted state written to the snapshot slot
        fusion_data.conv_states           = nullptr;
        fusion_data.conv_state_src        = it->second.base;
        fusion_data.conv_state_ids        = it->second.ids;
        fusion_data.conv_state_row_stride = it->second.row_stride;
        const ggml_tensor * cpy = ggml_cuda_find_conv_state_cpy(cgraph, j);
        if (cpy != nullptr) {
            fusion_data.conv_state_dst = (float *) cpy->src[1]->data;
            g_conv_elided_cpys.insert(cpy);
        }
        g_conv_state_srcs.erase(it);
    }
    bool qkv_done = false;
    const int k_z = ggml_cuda_find_mmvq_pair(cgraph, i, j);
    if (k_z >= 0) {
        ggml_tensor * z = cgraph->nodes[k_z];
        ggml_cuda_mmvq_capture cap_qkv, cap_z;
        ggml_cuda_mmvq_set_capture(&cap_qkv);
        ggml_cuda_mul_mat_vec_q(ctx, node->src[0], node->src[1], node->src[2], qkv_dst, fusion);
        ggml_cuda_redirect_early_output(const_cast<ggml_cgraph *>(cgraph), z);
        ggml_cuda_mmvq_set_capture(&cap_z);
        ggml_cuda_mul_mat_vec_q(ctx, z->src[0], z->src[1], z->src[2], z, nullptr);
        ggml_cuda_mmvq_set_capture(nullptr);
        if (ggml_cuda_mmvq_pair_supported(cap_qkv, cap_z)) {
            ggml_cuda_mmvq_launch_pair(cap_qkv, cap_z, ctx.stream());
            g_precomputed_nodes.insert(z);
            qkv_done = true;
        } else if (!cap_qkv.valid && !cap_z.valid) {
            // neither went through the capturable launcher, so both already ran normally
            g_precomputed_nodes.insert(z);
            qkv_done = true;
        } else if (cap_z.valid && !cap_qkv.valid) {
            // qkv already ran through another launcher; z was only captured, so run it now
            ggml_cuda_mul_mat_vec_q(ctx, z->src[0], z->src[1], z->src[2], z, nullptr);
            g_precomputed_nodes.insert(z);
            qkv_done = true;
        } else if (cap_qkv.valid && !cap_z.valid) {
            // z already ran; qkv was only captured and runs below
            g_precomputed_nodes.insert(z);
        }
        // captured but not pairable: whatever was captured has not run yet; qkv runs below, z stays in place
    }
    if (!qkv_done) {
        ggml_cuda_mul_mat_vec_q(ctx, node->src[0], node->src[1], node->src[2], qkv_dst, fusion);
    }
    if (conv_fused) {
        // Path F: the gate projections read the same normed input, so they can share the conv launch.
        static const bool multi_op = getenv("GGML_CUDA_MULTI_OP") != nullptr;
        int g = -1;
        for (int k = j + 1; multi_op && k < std::min(cgraph->n_nodes - 8, j + 48); ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (n->op == GGML_OP_MUL_MAT && n->src[1] == node->src[1] && (n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                g = k;
                break;
            }
        }
        mk_gdn_gates_params gates_p;
        int gates_blocks = 0;
        if (g >= 0) {
            // outputs first: the gates are written before their nodes, into private buffers
            ggml_cuda_redirect_early_output(const_cast<ggml_cgraph *>(cgraph), cgraph->nodes[g + 4]);
            ggml_cuda_redirect_early_output(const_cast<ggml_cgraph *>(cgraph), cgraph->nodes[g + 8]);
        }
        if (g >= 0 && ggml_cuda_gdn_gates_prepare(cgraph, g, gates_p, gates_blocks)) {
            ggml_cuda_gdn_conv_gates(conv_plan.p, gates_p, ctx.stream());
            for (int k = g; k <= g + 8; ++k) {
                g_precomputed_nodes.insert(cgraph->nodes[k]);
            }
        } else {
            ggml_cuda_gdn_conv(conv_plan.p, ctx.stream());
        }
    }
    return j - i;
}


// Fuse the SSM pre-scan chain: conv+silu, l2_norm(q,k) and the gate/beta projections (decode only).
// One kernel instead of ssm_conv, l2_norm_pair and ssm_gate_beta.  Returns 15 when fused.
// GGML_CUDA_DISABLE_SSM_PRESCAN=1 turns it off.
// The decode-only conv + l2 norm + gate / beta prescan fusion at SSM_CONV node i: whether it would take the node
// (ggml_cuda_ssm_prescan_try_fuse with launch = false).  Also consulted by the GDN direct conv, which steps aside for it.
static int ggml_cuda_ssm_prescan_impl(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i);

bool ggml_cuda_ssm_prescan_match_at(const ggml_cgraph * cgraph, int i) {
    return ggml_cuda_ssm_prescan_impl(nullptr, cgraph, i) != 0;
}

int ggml_cuda_ssm_prescan_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    return ggml_cuda_ssm_prescan_impl(&ctx, cgraph, i);
}

static int ggml_cuda_ssm_prescan_impl(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_ssm_prescan = [] { const char * e = getenv("GGML_CUDA_DISABLE_SSM_PRESCAN"); return e != nullptr && std::atoi(e); }();
    ggml_tensor * node = cgraph->nodes[i];
    if (disable_ssm_prescan || node->op != GGML_OP_SSM_CONV || node->type != GGML_TYPE_F32 || node->ne[1] != 1 ||
            i + 15 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * silu     = cgraph->nodes[i + 1];
    const ggml_tensor * q_view   = cgraph->nodes[i + 2];
    const ggml_tensor * q_norm   = cgraph->nodes[i + 3];
    const ggml_tensor * k_view   = cgraph->nodes[i + 4];
    const ggml_tensor * k_norm   = cgraph->nodes[i + 5];
    const ggml_tensor * v_view   = cgraph->nodes[i + 6];
    const ggml_tensor * alpha_w  = cgraph->nodes[i + 7];
    const ggml_tensor * alpha_v  = cgraph->nodes[i + 8];
    const ggml_tensor * bias     = cgraph->nodes[i + 9];
    const ggml_tensor * softplus = cgraph->nodes[i + 10];
    const ggml_tensor * gate_mul = cgraph->nodes[i + 11];
    const ggml_tensor * gate_v   = cgraph->nodes[i + 12];
    const ggml_tensor * beta_w   = cgraph->nodes[i + 13];
    const ggml_tensor * beta_v   = cgraph->nodes[i + 14];
    const ggml_tensor * beta_sig = cgraph->nodes[i + 15];

    const bool wiring_ok =
        silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && silu->src[0] == node &&
        q_view->op == GGML_OP_VIEW && q_view->view_src == silu &&
        q_norm->op == GGML_OP_L2_NORM && q_norm->src[0] == q_view &&
        k_view->op == GGML_OP_VIEW && k_view->view_src == silu &&
        k_norm->op == GGML_OP_L2_NORM && k_norm->src[0] == k_view &&
        v_view->op == GGML_OP_VIEW && v_view->view_src == silu &&
        alpha_w->op == GGML_OP_MUL_MAT &&
        alpha_v->op == GGML_OP_RESHAPE && alpha_v->src[0] == alpha_w &&
        bias->op == GGML_OP_ADD && (bias->src[0] == alpha_v || bias->src[1] == alpha_v) &&
        softplus->op == GGML_OP_UNARY && ggml_get_unary_op(softplus) == GGML_UNARY_OP_SOFTPLUS && softplus->src[0] == bias &&
        gate_mul->op == GGML_OP_MUL && (gate_mul->src[0] == softplus || gate_mul->src[1] == softplus) &&
        gate_v->op == GGML_OP_RESHAPE && gate_v->src[0] == gate_mul &&
        beta_w->op == GGML_OP_MUL_MAT &&
        beta_v->op == GGML_OP_RESHAPE && beta_v->src[0] == beta_w &&
        beta_sig->op == GGML_OP_UNARY && ggml_get_unary_op(beta_sig) == GGML_UNARY_OP_SIGMOID && beta_sig->src[0] == beta_v &&
        alpha_w->src[1] == beta_w->src[1];

    const ggml_tensor * dt    = nullptr;
    const ggml_tensor * ssm_a = nullptr;
    if (wiring_ok) {
        if (bias->src[0] == alpha_v) {
            dt = bias->src[1];
        } else if (bias->src[1] == alpha_v) {
            dt = bias->src[0];
        }
        if (gate_mul->src[0] == softplus) {
            ssm_a = gate_mul->src[1];
        } else if (gate_mul->src[1] == softplus) {
            ssm_a = gate_mul->src[0];
        }
    }

    // the conv output is split into q [head_k_dim, n_qk_heads], k and v; the
    // channel bases and dims must match the kernel layout
    const int64_t n_qk_ch = q_view->ne[0] * q_view->ne[1];
    const bool type_ok =
        dt && ssm_a &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
        node->src[1]->ne[0] >= 2 && node->src[1]->ne[0] <= 15 &&
        q_norm->type == GGML_TYPE_F32 && k_norm->type == GGML_TYPE_F32 &&
        silu->type == GGML_TYPE_F32 &&
        alpha_w->src[0]->type == GGML_TYPE_Q8_0 && beta_w->src[0]->type == GGML_TYPE_Q8_0 &&
        alpha_w->src[1]->type == GGML_TYPE_F32 && alpha_w->src[1]->ne[1] == 1 &&
        gate_mul->type == GGML_TYPE_F32 && beta_sig->type == GGML_TYPE_F32 &&
        alpha_w->src[0]->ne[0] == beta_w->src[0]->ne[0] &&
        alpha_w->src[0]->ne[1] == beta_w->src[0]->ne[1] &&
        q_view->ne[0] == 128 && k_view->ne[0] == 128 && v_view->ne[0] == 128 &&
        q_view->ne[1] == k_view->ne[1] &&
        q_view->view_offs == 0 && k_view->view_offs == n_qk_ch*sizeof(float) &&
        v_view->view_offs == 2*n_qk_ch*sizeof(float) &&
        silu->ne[0] == 2*n_qk_ch + v_view->ne[0]*v_view->ne[1];

    if (wiring_ok && type_ok) {
        const int out_nodes[] = { i + 1, i + 3, i + 5, i + 11, i + 15 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 16, out_nodes, 5)) {
            if (ctx == nullptr) {
                return 15;
            }
            float eps;
            memcpy(&eps, q_norm->op_params, sizeof(float));
            ggml_cuda_op_ssm_conv_l2_gatebeta(*ctx,
                node->src[0], node->src[1],
                alpha_w->src[0], beta_w->src[0], alpha_w->src[1], dt, ssm_a,
                (ggml_tensor *) q_norm, (ggml_tensor *) k_norm, (ggml_tensor *) silu,
                (ggml_tensor *) gate_mul, (ggml_tensor *) beta_sig,
                q_view->ne[0], q_view->ne[1], v_view->ne[0], v_view->ne[1], eps);
            return 15;
        }
    }
    return 0;
}

// GDN gate / beta epilogue in the verify band (2..MMVQ_MAX_BATCH_SIZE tokens, RDNA4 / RDNA3_0): ssm_alpha and ssm_beta, the
// two matmuls at nodes i and i + 1 (the reorder puts the attn_gate z matmul in front of them), as one row concat launch
// with the epilogue.  Every row keeps its own dot product: the launch takes the same nwarps (K and, on RDNA3_0, the row
// count must select the same small_m for one weight and for both) and a row does not depend on the rows per block.
int ggml_cuda_gdn_epi_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    // at most 256 rows: the fused and the unfused launches both take one row per block (no block straddles the segments)
    if (node->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes || node->ne[1] < 2 || node->ne[1] > MMVQ_MAX_BATCH_SIZE || node->ne[0] > 256 ||
            !mmvq_gdn_epi_type(node->src[0]->type) || !ggml_cuda_gdn_epi_enabled()) {
        return 0;
    }
    ggml_tensor * mm[2] = { node, cgraph->nodes[i + 1] };
    const int mm_idx[2] = { i, i + 1 };
    const auto ok = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && t->src[1] == node->src[1] && t->src[2] == nullptr &&
               t->src[0]->type == node->src[0]->type && t->src[0]->ne[0] == node->src[0]->ne[0] &&
               t->src[0]->nb[1] == node->src[0]->nb[1] && ggml_is_matrix(t->src[0]) && t->src[0]->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
               t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t) && ggml_cuda_should_fuse_mul_mat_vec_q(t, true);
    };
    if (!ok(mm[0]) || !ok(mm[1]) || mm[0]->src[0] == mm[1]->src[0]) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int table_id = get_device_table_id(cc);
    if (table_id != MMVQ_PARAMETERS_RDNA4 && table_id != MMVQ_PARAMETERS_RDNA3_0) {
        return 0;
    }
    const ggml_type type = node->src[0]->type;
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 &&
            mmvq_rdna3_0_small_m_weight(type, mm[0]->ne[0]) != mmvq_rdna3_0_small_m_weight(type, mm[0]->ne[0] + mm[1]->ne[0])) {
        return 0;
    }
    mmvq_gdn_epi_m gm;
    const int gdn_end = mmvq_gdn_epi_find(cgraph, i, i + 1, mm, 2, mm_idx, gm);
    if (gdn_end == 0) {
        return 0;
    }
    ggml_tensor gate_c = *mm[gm.ia];
    gate_c.data = gm.gate->data;
    ggml_tensor beta_c = *mm[gm.ib];
    beta_c.data = gm.beta->data;
    ggml_cuda_mm_fusion_args_host fusion_data{};
    fusion_data.cat_x[0]     = mm[gm.ib]->src[0];
    fusion_data.cat_dst[0]   = &beta_c;
    fusion_data.gdn_dt       = gm.dt;
    fusion_data.gdn_a        = gm.a;
    fusion_data.gdn_gate_seg = 0;
    fusion_data.gdn_beta_seg = 1;
    mmvq_gdn_epi_log("verify", mm[gm.ia], (int) node->ne[1]);
    ggml_cuda_mul_mat_vec_q(ctx, mm[gm.ia]->src[0], mm[gm.ia]->src[1], nullptr, &gate_c, &fusion_data);
    return gdn_end - i;
}
