#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <array>
#include <cstddef>
#include <map>

namespace inference {

// BF16 projections with FP32 accumulation, shared by the engine and kernel_bench.
// output[rows, n] (row stride ldc) = input[rows, k] (row stride lda) * weight[n, k]^T
class Projector
{
public:
    enum class Backend
    {
        gemm_ex,  // cublasGemmEx, cuBLAS's default algorithm choice
        lt,       // cublasLtMatmul with the fastest of up to 8 heuristic candidates per shape
        custom,   // kernels::skinny_gemm for at most 16 rows, cuBLASLt above that
    };

    Projector(cudaStream_t stream, void* workspace, std::size_t workspace_bytes);
    ~Projector();
    Projector(const Projector&) = delete;
    Projector& operator=(const Projector&) = delete;

    void project(Backend backend, const __nv_bfloat16* input, int lda, const __nv_bfloat16* weight,
                 __nv_bfloat16* output, int ldc, int rows, int k, int n);
    // While true, new cuBLASLt shapes take the heuristic's first choice
    // without timing, which graph capture requires. Shapes with more rows than
    // max_requests (prefill, whose row count rarely repeats) never time
    // candidates either: timing 8 algorithms per new prompt length cost more
    // than it saved.
    bool capturing = false;

private:
    cublasLtMatmulAlgo_t tune(cublasLtMatmulDesc_t operation, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                              cublasLtMatrixLayout_t c, const __nv_bfloat16* input, const __nv_bfloat16* weight,
                              __nv_bfloat16* output, int rows);

    cudaStream_t stream;
    void* workspace;
    std::size_t workspace_bytes;
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t blas_lt = nullptr;
    std::map<std::array<int, 5>, cublasLtMatmulAlgo_t> algorithms;
};

}
