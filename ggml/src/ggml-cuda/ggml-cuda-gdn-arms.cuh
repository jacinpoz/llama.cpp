// GDN family seam surface (patch-restructure T4, LAYER-MAP.md §5.2 item H-1).
//
// The SSM conv-input fold and the conv + l2_norm + gate/beta pre-scan chain are GDN family code: their
// definitions live in ggml-cuda-gdn-arms.cu.  `ggml-cuda.cu` (the dispatcher), `ggml-cuda-try-fuse.cu` (the
// fusion extension) and `gdn-conv.cu` (the GDN direct conv, which steps aside for the pre-scan) ask them here,
// and each caller's context is a seam: a build without this family simply never calls these.
//
// The remaining GDN entry point is still in mmvq.cuh (`ggml_cuda_gdn_epi_verify_try_fuse`, which reads the mmvq
// table-id policy and `mmvq_gdn_epi_find`) -- moving it owes that policy an F2 home first.  The kill switches
// stay with the code that reads them.
#pragma once

#include "common.cuh"

#include <unordered_map>
#include <unordered_set>

// Fold the dim-0 CONCAT after a qkv_mixed MUL_MAT into the mmvq epilogue.  0 = not ours.
int ggml_cuda_ssm_conv_in_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// SSM conv-input fusion target: MUL_MAT i (the qkv projection) feeding the last row of a dim-0 CONCAT j with a
// GET_ROWS of conv states (s0) as the first source. See ggml_cuda_ssm_conv_in_try_fuse.
bool ggml_cuda_match_conv_input_fusion(const ggml_cgraph * cgraph, int i, int & j_out, const ggml_tensor *& s0_out);

// Decode conv state read in place (ggml-cuda.cu elides the conv-states GET_ROWS that the conv-input fusion would
// have read, and the state CPY the fusion then writes itself). Registered per graph evaluation.
struct ggml_cuda_conv_state_src {
    const float *   base;
    const int32_t * ids;
    int64_t         row_stride;
};
extern thread_local std::unordered_map<const ggml_tensor *, ggml_cuda_conv_state_src> g_conv_state_srcs;
extern thread_local std::unordered_set<const ggml_tensor *>                            g_conv_elided_cpys;

// GGML_CUDA_GDN_CONV_FUSED=1: match the GDN conv layers of this graph (once per graph uid) before its nodes run.
void ggml_cuda_gdn_conv_prepare(ggml_cgraph * cgraph, bool single_stream);
// the fused GDN decode conv owns the layer of this qkv matmul, so the GDN direct conv must leave it alone
bool ggml_cuda_gdn_conv_owned(const ggml_tensor * qkv);

// Would the pre-scan fusion take the SSM_CONV node at i?  (No launch, no side effect.)
bool ggml_cuda_ssm_prescan_match_at(const ggml_cgraph * cgraph, int i);

// Launch the pre-scan fusion at i; returns the node count to skip, 0 = not ours.
int ggml_cuda_ssm_prescan_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// The verify-band (2..MMVQ_MAX_BATCH_SIZE tokens) alpha+beta row-concat launch with the epilogue.
int ggml_cuda_gdn_epi_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
