#include "cuda_fft/fft.hpp"

#include <iostream>

int main() {
    int result = 0;
    const cudaError_t status = cuda_fft::run_smoke_test(result);

    if (status != cudaSuccess) {
        std::cerr << "CUDA smoke test failed: "
                  << cudaGetErrorString(status) << '\n';
        return 1;
    }

    if (result != 42) {
        std::cerr << "Expected 42, got " << result << '\n';
        return 1;
    }

    std::cout << "GPU smoke test passed: " << result << '\n';
    return 0;
}