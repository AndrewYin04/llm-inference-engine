#include "gemm.h"
#include "kernels.cuh"
#include <limits>
#include <stdexcept>
#include <string>

namespace inference {
namespace {

void check_blas(cublasStatus_t status, const char* operation)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " + std::to_string(status));
}

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

}

Projector::Projector(cudaStream_t stream, void* workspace, std::size_t workspace_bytes)
    : stream(stream), workspace(workspace), workspace_bytes(workspace_bytes)
{
    check_blas(cublasCreate(&blas), "create cuBLAS handle");
    try {
        check_blas(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION),
                   "set FP32 projection accumulation");
        check_blas(cublasSetStream(blas, stream), "set cuBLAS stream");
        // cuBLAS may not allocate during graph capture, so it gets a fixed workspace.
        check_blas(cublasSetWorkspace(blas, workspace, workspace_bytes), "set cuBLAS workspace");
        check_blas(cublasLtCreate(&blas_lt), "create cuBLASLt handle");
    } catch (...) {
        cublasDestroy(blas);
        throw;
    }
}

Projector::~Projector()
{
    if (blas_lt)
        cublasLtDestroy(blas_lt);
    if (blas)
        cublasDestroy(blas);
}

void Projector::project(Backend backend, const __nv_bfloat16* input, int lda, const __nv_bfloat16* weight,
                        __nv_bfloat16* output, int ldc, int rows, int k, int n)
{
    float alpha = 1.0f, beta = 0.0f;
    if (backend == Backend::custom && rows <= max_requests && k % 256 == 0 && lda % 8 == 0) {
        kernels::skinny_gemm(input, lda, weight, output, ldc, rows, k, n, stream);
        return;
    }
    if (backend == Backend::gemm_ex) {
        check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, weight, CUDA_R_16BF, k, input,
                                CUDA_R_16BF, lda, &beta, output, CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT),
                   "BF16 projection");
        return;
    }
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    auto cleanup = [&] {
        if (operation)
            cublasLtMatmulDescDestroy(operation);
        for (auto layout : {a, b, c})
            if (layout)
                cublasLtMatrixLayoutDestroy(layout);
    };
    try {
        check_blas(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F), "create Lt operation");
        cublasOperation_t transpose = CUBLAS_OP_T;
        check_blas(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                                  sizeof(transpose)),
                   "set Lt transpose");
        check_blas(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k), "create Lt layout");
        check_blas(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, rows, lda), "create Lt layout");
        check_blas(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, rows, ldc), "create Lt layout");
        const std::array<int, 5> key = {rows, k, n, lda, ldc};
        auto found = algorithms.find(key);
        if (found == algorithms.end())
            found = algorithms.emplace(key, tune(operation, a, b, c, input, weight, output, rows)).first;
        check_blas(cublasLtMatmul(blas_lt, operation, &alpha, weight, a, input, b, &beta, output, c, output, c,
                                  &found->second, workspace, workspace_bytes, stream),
                   "BF16 cuBLASLt projection");
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

cublasLtMatmulAlgo_t Projector::tune(cublasLtMatmulDesc_t operation, cublasLtMatrixLayout_t a,
                                     cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c, const __nv_bfloat16* input,
                                     const __nv_bfloat16* weight, __nv_bfloat16* output, int rows)
{
    cublasLtMatmulPreference_t preference = nullptr;
    check_blas(cublasLtMatmulPreferenceCreate(&preference), "create Lt preference");
    std::size_t limit = workspace_bytes;
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit));
    std::array<cublasLtMatmulHeuristicResult_t, 8> results{};
    int count = 0;
    auto status = cublasLtMatmulAlgoGetHeuristic(blas_lt, operation, a, b, c, c, preference,
                                                 static_cast<int>(results.size()), results.data(), &count);
    cublasLtMatmulPreferenceDestroy(preference);
    check_blas(status, "cuBLASLt heuristic");
    if (count < 1)
        throw std::runtime_error("cuBLASLt found no algorithm");
    if (capturing || count == 1 || rows > max_requests)
        return results[0].algo;
    float alpha = 1.0f, beta = 0.0f;
    cudaEvent_t begin, end;
    check_cuda(cudaEventCreate(&begin), "create tuning event");
    check_cuda(cudaEventCreate(&end), "create tuning event");
    int best = 0;
    float best_ms = std::numeric_limits<float>::infinity();
    for (int i = 0; i < count; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS)
            continue;
        cudaEventRecord(begin, stream);
        bool ok = true;
        for (int repeat = 0; repeat < 3 && ok; ++repeat)
            ok = cublasLtMatmul(blas_lt, operation, &alpha, weight, a, input, b, &beta, output, c, output, c,
                                &results[i].algo, workspace, workspace_bytes, stream) == CUBLAS_STATUS_SUCCESS;
        cudaEventRecord(end, stream);
        cudaEventSynchronize(end);
        float ms = 0;
        cudaEventElapsedTime(&ms, begin, end);
        if (ok && ms < best_ms) {
            best_ms = ms;
            best = i;
        }
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    check_cuda(cudaGetLastError(), "cuBLASLt tuning");
    return results[best].algo;
}

}
