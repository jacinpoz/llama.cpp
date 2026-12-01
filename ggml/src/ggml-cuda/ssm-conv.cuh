#include "common.cuh"
#include "mk-ops-gdn.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// MK_OP_GDN_CONV as one launch of p.C/128 blocks; replaces SSM_CONV + SILU and the q/k l2 norm pair.
void ggml_cuda_gdn_conv(const mk_gdn_conv_params & p, cudaStream_t stream);
void ggml_cuda_gdn_conv_gates(const mk_gdn_conv_params & pc, const mk_gdn_gates_params & pg, cudaStream_t stream);

// SSM_CONV + SILU of a replay-mode verify step whose window is read from the conv history row in the cache.
// Also stores columns [tail_from, tail_from + n_dst) of the [window | x] input into dst.
struct ggml_cuda_gdn_conv_replay_params {
    const float   * hist;         // history of cache row 0, [C, n_hist]
    const int32_t * row_ids;      // [1]
    int64_t         row_stride;   // floats
    const int32_t * cols;         // [d_conv - 1] window columns of the history
    const float   * x;            // [C, T]
    const float   * w;            // [d_conv, C]
    float         * y;            // [C, T]
    float         * dst;          // [C, n_dst]
    int             C;
    int             T;
    int             tail_from;
    int             n_dst;
};

void ggml_cuda_gdn_conv_replay(const ggml_cuda_gdn_conv_replay_params & p, cudaStream_t stream);
