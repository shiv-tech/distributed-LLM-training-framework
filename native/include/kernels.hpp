#pragma once

#include "layout.hpp"
#include <cuda_runtime_api.h>

namespace titan {
enum class Point { add, mul, relu, silu, swiglu };
void point(Point op, const float* a, const float* b, const float* grad,
           float* out, Size n, cudaStream_t stream);
void sum(const float* input, float* temp, float* out, Size n, cudaStream_t stream);
void transpose(const float* input, float* out, int rows, int cols, cudaStream_t stream);
void multiply(const float* a, const float* b, float* out, Matrix shape, cudaStream_t stream);
void rms(const float* x, const float* w, float* y, int rows, int cols, float eps, cudaStream_t stream);
void rms_backward(const float* x, const float* w, const float* grad, float* dx, float* dw,
                  float* inverses, int rows, int cols, float eps, cudaStream_t stream);
void swiglu_backward(const float* gate, const float* up, const float* grad,
                     float* dgate, float* dup, Size n, cudaStream_t stream);
int occupancy();
#ifdef TT_CUBLASLT
void blas_multiply(const float* a, const float* b, float* out, Matrix shape, cudaStream_t stream);
#endif
#ifdef TT_CUTLASS
void cutlass_multiply(const float* a, const float* b, float* out, Matrix shape, cudaStream_t stream);
#endif
}  // namespace titan
