#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"
#include "mk-ops-gdn.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    ggml_cuda_pdl_sync();
    const float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;
    mk_ssm_conv_channel<apply_silu, d_conv>(w_block + tid * stride_w, b, n_t,
        [&](const int64_t j) { return x_block[tid * stride_x + j]; },
        [&](const int64_t i, const float v) { y_block[i * stride_y + tid] = v; });
}

static __global__ void k_gdn_conv(const mk_gdn_conv_params p) {
    constexpr int threads = mk_gdn_conv<1>::threads;
    __shared__ float lds[mk_gdn_conv<threads>::lds_bytes/sizeof(float)];
    ggml_cuda_pdl_sync();
    mk_gdn_conv<threads>::run(p, 0, blockIdx.x, true, (char *) lds);
}

void ggml_cuda_gdn_conv(const mk_gdn_conv_params & p, cudaStream_t stream) {
    constexpr int threads = mk_gdn_conv<1>::threads;
    GGML_ASSERT(p.C % threads == 0 && 2*p.n_qk_heads*threads <= p.C && p.n_tokens >= 1 && p.n_tokens <= MK_GDN_MAX_T);
    const int n_tiles = p.C / threads;
    mk_record(MK_OP_GDN_CONV, 0, n_tiles, threads, p);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(n_tiles, 1, 1), threads, 0, stream);
    ggml_cuda_kernel_launch(k_gdn_conv, launch_params, p);
}

// Each thread reads its channel's window before it stores any column, and the history and dst rows share the
// channel-minor layout, so dst may be the history row itself.
static __global__ void k_gdn_conv_replay(const ggml_cuda_gdn_conv_replay_params p) {
    constexpr int d_conv = mk_gdn_conv<1>::d_conv;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= p.C) {
        return;
    }
    const float * row = p.hist + p.row_ids[0]*p.row_stride + c;
    // an array indexed by x_at's run-time j spills to scratch
    static_assert(d_conv == 4, "the window is three scalars");
    const float s0 = row[(int64_t) p.cols[0]*p.C];
    const float s1 = row[(int64_t) p.cols[1]*p.C];
    const float s2 = row[(int64_t) p.cols[2]*p.C];
    const auto x_at = [&](const int64_t j) {
        return j == 0 ? s0 : j == 1 ? s1 : j == 2 ? s2 : p.x[(j - (d_conv - 1))*p.C + c];
    };
    mk_ssm_conv_channel<true, d_conv>(p.w + c*d_conv, 0.0f, p.T, x_at,
        [&](const int64_t i, const float v) { p.y[i*p.C + c] = v; });
    for (int k = 0; k < p.n_dst; ++k) {
        p.dst[(int64_t) k*p.C + c] = x_at(p.tail_from + k);
    }
}

void ggml_cuda_gdn_conv_replay(const ggml_cuda_gdn_conv_replay_params & p, cudaStream_t stream) {
    constexpr int threads = 256;
    k_gdn_conv_replay<<<(p.C + threads - 1)/threads, threads, 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// Path F: the conv op and the independent GDN gate projections in one launch. Blocks [0, nbc) run two 128-thread
// conv tiles each, the rest one gates tile each; every op keeps its own arithmetic.
static __global__ void __launch_bounds__(256, 1) k_gdn_conv_gates(
        const mk_gdn_conv_params pc, const int nbc, const int ntc, const mk_gdn_gates_params pg) {
    using conv  = mk_gdn_conv<256>;
    using gates = mk_gdn_gates<256>;
    constexpr int lds_conv = 256/conv::threads*conv::lds_bytes;
    __shared__ __align__(16) char lds[(lds_conv > gates::lds_bytes ? lds_conv : gates::lds_bytes) + 16];
    if ((int) blockIdx.x < nbc) {
        const int sub  = threadIdx.x / conv::threads;
        const int tile = blockIdx.x*(256/conv::threads) + sub;
        conv::run(pc, 0, tile < ntc ? tile : ntc - 1, tile < ntc, lds + sub*conv::lds_bytes);
    } else {
        gates::run(pg, 0, blockIdx.x - nbc, true, lds);
    }
}

void ggml_cuda_gdn_conv_gates(const mk_gdn_conv_params & pc, const mk_gdn_gates_params & pg, cudaStream_t stream) {
    constexpr int threads = mk_gdn_conv<1>::threads;
    GGML_ASSERT(pc.C % threads == 0 && 2*pc.n_qk_heads*threads <= pc.C && pc.n_tokens >= 1 && pc.n_tokens <= MK_GDN_MAX_T);
    const int ntc = pc.C / threads;
    const int nbc = (ntc + 256/threads - 1) / (256/threads);
    const int ntg = 2*pg.H*pg.n_tokens;
    k_gdn_conv_gates<<<nbc + ntg, 256, 0, stream>>>(pc, nbc, ntc, pg);
    CUDA_CHECK(cudaGetLastError());
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}
