#include "cuda_fft/fft.hpp"

#include <stdexcept>

namespace cuda_fft {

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
    // 后续按长度选择与分解逻辑，在这里接入 CUDA 调度。
    // kernel 尚未实现时明确报告未支持，避免调用者误以为已计算。
    return cudaErrorNotSupported;
}

}