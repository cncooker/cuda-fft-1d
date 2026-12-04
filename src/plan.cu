#include "cuda_fft/fft.hpp"

#include <stdexcept>

namespace cuda_fft {
namespace {

// 一个 CUDA 线程完成一组长度为 2 的复数变换。
__global__ void fft_len2(const Complex* in, Complex* out, int batch)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    const int pos = b * 2;
    const Complex x0 = in[pos];
    const Complex x1 = in[pos + 1];

    out[pos] = {x0.r + x1.r, x0.i + x1.i};
    out[pos + 1] = {x0.r - x1.r, x0.i - x1.i};
}

__global__ void fft_len3(
    const Complex* in,
    Complex* out,
    int batch,
    Direction dir
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    const int pos = b * 3;
    const Complex x0 = in[pos];
    const Complex x1 = in[pos + 1];
    const Complex x2 = in[pos + 2];

    const Complex sum = {x1.r + x2.r, x1.i + x2.i};
    const Complex diff = {x1.r - x2.r, x1.i - x2.i};
    const Complex a = {x0.r - 0.5f * sum.r, x0.i - 0.5f * sum.i};

    const float tw = dir == Direction::Forward
        ? -0.86602540378443871f
        :  0.86602540378443871f;
    const Complex t = {tw * diff.r, tw * diff.i};

    out[pos] = {x0.r + sum.r, x0.i + sum.i};
    out[pos + 1] = {a.r - t.i, a.i + t.r};
    out[pos + 2] = {a.r + t.i, a.i - t.r};
}

}   // namespace

Plan::Plan(int n, int batch, const Complex* in, Complex* out,
           Direction dir, cudaStream_t stream) 
    : n_(n), batch_(batch), in_(in), out_(out), dir_(dir), stream_(stream)
{
    if (n <= 0 || batch <= 0 || in == nullptr || out == nullptr) {
        throw std::invalid_argument("invalid FFT plan parameters");
    }

    if (dir != Direction::Forward && dir != Direction::Backward) {
        throw std::invalid_argument("invalid FFT direction");
    }
}

cudaError_t Plan::execute() const noexcept 
{
    constexpr int threads = 256;
    const int blocks = 1 + (batch_ - 1) / threads;

    // 后续按长度选择与分解逻辑，在这里接入 CUDA 调度。
    // kernel 尚未实现时明确报告未支持，避免调用者误以为已计算。
    switch (n_) {
        case 2 :
            fft_len2<<<blocks, threads, 0, stream_>>>(in_, out_, batch_);
            break;
        case 3 :
            fft_len3<<<blocks, threads, 0, stream_>>>(in_, out_, batch_, dir_);
            break;
        default :
            return cudaErrorNotSupported;
    }

    return cudaGetLastError();
}

}   // namespace cuda_fft