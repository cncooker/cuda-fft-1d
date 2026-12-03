#pragma once

#include <cuda_runtime_api.h>

namespace cuda_fft {

    cudaError_t run_smoke_test(int& result) noexcept;

}   // namespace cuda_fft