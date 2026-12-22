#define MGG_T __nv_bfloat16
#define MGG_EPI mgg::EPI_PLAIN
#define MGG_GET get_bf16_plain
#define MGG_INFO info_bf16_plain
#include "gemm_instances.inc"
