#include "cuda_fft/fft.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    constexpr int batch = 257;
    constexpr int n = 3;
    constexpr double pi = 3.14159265358979323846;
    const std::size_t bytes = batch * n * sizeof(cuda_fft::Complex);

    std::vector<cuda_fft::Complex> input(batch * n);
    std::vector<cuda_fft::Complex> output(batch * n);

    for (int b = 0; b < batch; ++b) {
        input[n * b] = {static_cast<float>(b % 11), 1.0f};
        input[n * b + 1] = {2.0f, -3.0f};
        input[n * b + 2] = {-1.0f, 4.0f};
    }

    cuda_fft::Complex* dev_in = nullptr;
    cuda_fft::Complex* dev_out = nullptr;

    cudaError_t status = cudaMalloc((void**)&dev_in, bytes);
    if (status == cudaSuccess) {
        status = cudaMalloc((void**)&dev_out, bytes);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(
            dev_in, input.data(), bytes, cudaMemcpyHostToDevice);
    }

    if (status == cudaSuccess) {
        for (const auto dir : {cuda_fft::Direction::Forward,
                               cuda_fft::Direction::Backward}) {
            const cuda_fft::Plan plan(n, batch, dev_in, dev_out, dir);
            status = plan.execute();
            if (status != cudaSuccess) {
                break;
            }

            status = cudaMemcpy(
                output.data(), dev_out, bytes, cudaMemcpyDeviceToHost);
            if (status != cudaSuccess) {
                break;
            }

            const double sign =
                dir == cuda_fft::Direction::Forward ? -1.0 : 1.0;

            for (int b = 0; b < batch; ++b) {
                for (int k = 0; k < n; ++k) {
                    double real = 0.0;
                    double imag = 0.0;

                    for (int j = 0; j < n; ++j) {
                        const auto& x = input[n * b + j];
                        const double angle =
                            sign * 2.0 * pi * k * j / n;
                        real += x.r * std::cos(angle)
                              - x.i * std::sin(angle);
                        imag += x.r * std::sin(angle)
                              + x.i * std::cos(angle);
                    }

                    const auto& got = output[n * b + k];
                    if (std::fabs(got.r - real) > 1e-4 ||
                        std::fabs(got.i - imag) > 1e-4) {
                        std::cerr << "Mismatch at batch " << b
                                  << ", output " << k << '\n';
                        cudaFree(dev_out);
                        cudaFree(dev_in);
                        return 1;
                    }
                }
            }
        }
    }

    cudaFree(dev_out);
    cudaFree(dev_in);

    if (status != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(status) << '\n';
        return 1;
    }

    std::cout << "Length-3 FFT passed for " << batch
              << " batches in both directions\n";
    return 0;
}