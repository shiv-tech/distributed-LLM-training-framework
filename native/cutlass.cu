#include "kernels.hpp"
#include <cutlass/gemm/device/gemm.h>
#include <stdexcept>

void titan::cutlass_multiply(const float* a, const float* b, float* out, Matrix m, cudaStream_t stream) {
    using Row = cutlass::layout::RowMajor;
    using Gemm = cutlass::gemm::device::Gemm<float,Row,float,Row,float,Row,float,
                                            cutlass::arch::OpClassSimt,cutlass::arch::Sm75>;
    Gemm::Arguments args({m.rows,m.cols,m.inner},{a,m.inner},{b,m.cols},
                         {out,m.cols},{out,m.cols},{1.f,0.f});
    Gemm gemm;
    if (gemm(args,nullptr,stream) != cutlass::Status::kSuccess)
        throw std::runtime_error("CUTLASS GEMM launch failed");
}
