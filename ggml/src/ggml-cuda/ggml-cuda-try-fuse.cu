static bool ggml_cuda_rdna3_5_dense_glu_disabled() {
static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
const ggml_tensor * ggml_cuda_gdn_gather_candidate(const ggml_cgraph * cgraph, int node_idx) {
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx) {
void ggml_cuda_gdn_gather_index_build(const ggml_cgraph * cgraph, ggml_cuda_gdn_gather_index & idx) {
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx) {
bool ggml_cuda_gdn_conv_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx) {
static bool ggml_cuda_kv_fold_type_ok(const ggml_type t, const int warp_size) {
static int ggml_cuda_qk_pair_k_at(const ggml_cgraph * cgraph, const int i, const bool allow) {
static int ggml_cuda_fa_had_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
static int ggml_cuda_gdn_norm_gate_skip(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
static int ggml_cuda_tq_try_fuse(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
