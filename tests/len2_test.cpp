#include "cuda_fft/fft.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    constexpr int batch = 257;
    const std::size_t bytes = 2 * batch * sizeof(cuda_fft::Complex);

    std::vector<cuda_fft::Complex> input(2 * batch);
    std::vector<cuda_fft::Complex> output(2 * batch);

    for (int b = 0; b < batch; ++b) {
        input[2 * b] = {static_cast<float>(b), 1.0f};
        input[2 * b + 1] = {2.0f, -3.0f};
    }

    cuda_fft::Complex* dev_in = nullptr;
    cuda_fft::Complex* dev_out = nullptr;

    cudaError_t status = cudaMalloc((void**)&dev_in, bytes);
    if (status == cudaSuccess) {
        status = cudaMalloc((void**)&dev_out, bytes);
    }

    if (status == cudaSuccess) {
        status = cudaMemcpy(
            dev_in, input.data(), bytes, cudaMemcpyHostToDevice
        );
    }

    if (status == cudaSuccess) {
        const cuda_fft::Plan plan(
            2, batch, dev_in, dev_out, cuda_fft::Direction::Forward
        );
        status = plan.execute();
    }

    if (status == cudaSuccess) {
        status = cudaMemcpy(
            output.data(), dev_out, bytes, cudaMemcpyDeviceToHost
        );
    }

    cudaFree(dev_in);
    cudaFree(dev_out);

    if (status != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(status) << '\n';
        return 1;
    }

    for (int b = 0; b < batch; ++b) {
        const auto& x0 = output[2 * b];
        const auto& x1 = output[2 * b + 1];

        if (std::fabs(x0.r - (b + 2.0f)) > 1e-5f ||
            std::fabs(x0.i + 2.0f) > 1e-5f ||
            std::fabs(x1.r - (b - 2.0f)) > 1e-5f ||
            std::fabs(x1.i - 4.0f) > 1e-5f) {
            std::cerr << "Incorrect result at batch " << b << '\n';
            return 1;
        }
    }

    std::cout << "Length-2 FFT passed for " << batch << " batches\n";
    return 0;
}