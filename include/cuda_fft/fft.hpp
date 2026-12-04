#pragma once

#include <cuda_runtime_api.h>

namespace cuda_fft {

struct Complex {
    float r;
    float i;
};

enum class Direction : int {
    Forward = -1,
    Backward = 1
};

class Plan {
public:
    // 创建一维复数 FFT 计划，in 和 out 指向设备内存。
    // batch 个长度为 n 的变换在内存中连续排列。
    Plan(int n, int batch, const Complex* in, Complex* out,
         Direction dir, cudaStream_t stream = nullptr);

    // 按创建计划时绑定的缓冲区和方向执行变化。
    // 对尚未能处理的长度返回 cudaErrorNotSupported。
    cudaError_t execute() const noexcept;

    int size() const noexcept { return n_; }
    int batch_count() const noexcept { return batch_; }

private:
    int n_;
    int batch_;
    const Complex* in_;
    Complex* out_;
    Direction dir_;
    cudaStream_t stream_;
};

// 验证 C++ 程序可以启动 CUDA kernel 并读回结果。
cudaError_t run_smoke_test(int& result) noexcept;

}   // namespace cuda_fft