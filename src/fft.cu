#include "cuda_fft/fft.hpp"

#include <cuda_runtime.h>

namespace cuda_fft {
namespace {

__global__ void write_smoke_value(int* output) {
    *output = 42;
}

}   // namespace

cudaError_t run_smoke_test(int& result) noexcept {
    int* d_res = nullptr;
    cudaError_t status = cudaMalloc(&d_res, sizeof(int));
    if (status != cudaSuccess) return status;

    write_smoke_value<<<1, 1>>>(d_res);
    status = cudaGetLastError();

    if (status == cudaSuccess) {
        status = cudaMemcpy(
            &result, d_res, sizeof(int), cudaMemcpyDeviceToHost);
    }

    const cudaError_t free_status = cudaFree(d_res);

    return status == cudaSuccess ? free_status : status;
}

}   // namespace cuda_fft