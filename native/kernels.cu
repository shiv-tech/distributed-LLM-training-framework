#include "kernels.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace titan {
namespace {

template <Point op, bool backward>
__device__ __forceinline__ float element(float a, float b, float g) {
    if constexpr (op == Point::add) return a + b;
    if constexpr (op == Point::mul) return a * b;
    if constexpr (op == Point::relu) return a > 0 ? (backward ? g : a) : 0;
    const float s = 1.f / (1.f + expf(-a));
    if constexpr (op == Point::swiglu) return (a * s) * b;
    return backward ? g * s * (1.f + a * (1.f - s)) : a * s;
}

template <Point op, bool backward>
__global__ void point_kernel(const float* __restrict__ a, const float* __restrict__ b,
                             const float* __restrict__ g, float* __restrict__ out,
                             Size n, bool vectorized) {
    const Size tid = Size(blockIdx.x) * blockDim.x + threadIdx.x;
    const Size stride = Size(gridDim.x) * blockDim.x;
    constexpr bool binary = op == Point::add || op == Point::mul || op == Point::swiglu;
    if (vectorized) {
        for (Size i = tid; i < n / 4; i += stride) {
            const float4 x = reinterpret_cast<const float4*>(a)[i];
            float4 y{}, v{};
            if constexpr (binary) y = reinterpret_cast<const float4*>(b)[i];
            if constexpr (backward) v = reinterpret_cast<const float4*>(g)[i];
            reinterpret_cast<float4*>(out)[i] = make_float4(
                element<op, backward>(x.x, y.x, v.x), element<op, backward>(x.y, y.y, v.y),
                element<op, backward>(x.z, y.z, v.z), element<op, backward>(x.w, y.w, v.w));
        }
    }
    for (Size i = tid + (vectorized ? (n / 4) * 4 : 0); i < n; i += stride)
        out[i] = element<op, backward>(a[i], binary ? b[i] : 0.f, backward ? g[i] : 0.f);
}

__global__ void swiglu_grad_kernel(const float* gate, const float* up, const float* grad,
                                   float* dgate, float* dup, Size n) {
    const Size stride = Size(gridDim.x) * blockDim.x;
    for (Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float a = gate[i], g = grad[i];
        const float s = 1.f / (1.f + expf(-a));
        dgate[i] = (g * up[i]) * (s * (1.f + a * (1.f - s)));
        dup[i] = g * (a * s);
    }
}

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ float block_sum(float value) {
    __shared__ float partial[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (!lane) partial[warp] = value;
    __syncthreads();
    if (!warp) value = warp_sum(lane < blockDim.x / 32 ? partial[lane] : 0.f);
    return value;  // Only thread 0 consumes the result.
}

__global__ void reduce_kernel(const float* x, float* out, Size n) {
    float local = 0.f;
    for (Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += Size(blockDim.x) * gridDim.x) local += x[i];
    const float total = block_sum(local);
    if (!threadIdx.x) out[blockIdx.x] = total;
}

__global__ void transpose_kernel(const float* x, float* out, int rows, int cols) {
    __shared__ float tile[32][33];  // One padding column removes the transposed bank stride.
    const int column = 32 * blockIdx.x + threadIdx.x;
    const int row = 32 * blockIdx.y + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (row + j < rows && column < cols)
            tile[threadIdx.y+j][threadIdx.x] = x[Size(row+j)*cols+column];
    __syncthreads();
    const int new_col = 32 * blockIdx.y + threadIdx.x;
    const int new_row = 32 * blockIdx.x + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (new_row + j < cols && new_col < rows)
            out[Size(new_row+j)*rows+new_col] = tile[threadIdx.x][threadIdx.y+j];
}

__global__ void multiply_kernel(const float* a, const float* b, float* out, Matrix s) {
    constexpr int T = 16;
    __shared__ float left[T][T], right[T][T];
    const int x = threadIdx.x, y = threadIdx.y, batch = blockIdx.z;
    const int i = blockIdx.y * T + y, j = blockIdx.x * T + x;
    float acc = 0.f;
    for (Size k = 0; k < s.inner; k += T) {
        left[y][x] = (i < s.rows && k + x < s.inner)
                    ? a[(batch*s.rows+i)*s.inner+k+x] : 0.f;
        right[y][x] = (j < s.cols && k + y < s.inner)
                     ? b[(batch*s.inner+k+y)*s.cols+j] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < T; ++t) acc = fmaf(left[y][t], right[t][x], acc);
        __syncthreads();
    }
    if (i < s.rows && j < s.cols) out[(batch*s.rows+i)*s.cols+j] = acc;
}

__global__ void rms_kernel(const float* x, const float* w, float* y, int cols, float eps) {
    __shared__ float inverse;
    const Size start = Size(blockIdx.x)*cols;
    float ss = 0.f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float v = x[start+j];
        ss = fmaf(v, v, ss);
    }
    const float total = block_sum(ss);
    if (!threadIdx.x) inverse = rsqrtf(total / cols + eps);
    __syncthreads();
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        y[start+j] = x[start+j]*inverse*w[j];
}

// Two reductions per row give dX. Save a single reciprocal per row for dW.
__global__ void rms_grad_rows(const float* x, const float* w, const float* grad, float* dx,
                              float* inverses, int cols, float eps) {
    __shared__ float inverse, correction;
    const Size start = Size(blockIdx.x) * cols;
    float ss = 0.f, dot = 0.f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float v = x[start + j];
        ss = fmaf(v, v, ss);
        dot = fmaf(v, grad[start + j] * w[j], dot);
    }
    const float squares = block_sum(ss);
    // The second call can reuse the same shared reduction buffer.
    __syncthreads();
    const float mixed = block_sum(dot);
    if (threadIdx.x == 0) {
        inverse = rsqrtf(squares / cols + eps);
        correction = (mixed / cols) * inverse * inverse;
        inverses[blockIdx.x] = inverse;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        dx[start + j] = inverse * fmaf(-x[start + j], correction, grad[start + j] * w[j]);
}

// Independent 32-column tiles and a fixed reduction order avoid atomics on dW.
__global__ void rms_grad_columns(const float* x, const float* grad, const float* inverses,
                                 float* dw, int rows, int cols) {
    __shared__ float partial[8][32];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int j = blockIdx.x * 32 + lane;
    float sum = 0.f;
    if (j < cols) {
        for (int i = warp; i < rows; i += 8) {
            const Size k = Size(i) * cols + j;
            sum = fmaf(grad[k], x[k] * inverses[i], sum);
        }
    }
    partial[warp][lane] = sum;
    #pragma unroll
    for (int stride = 4; stride; stride >>= 1) {
        __syncthreads();
        if (warp < stride) partial[warp][lane] += partial[warp + stride][lane];
    }
    if (warp == 0 && j < cols) dw[j] = partial[0][lane];
}

template <Point op>
void launch(const float* a, const float* b, const float* grad, float* out, Size n, cudaStream_t stream) {
    const bool vec = aligned4(std::uintptr_t(a)) && aligned4(std::uintptr_t(b)) &&
                     aligned4(std::uintptr_t(grad)) && aligned4(std::uintptr_t(out));
    const int blocks = int(std::min<Size>(65535, ceil_div(n, vec ? 1024 : 256)));
    if (grad) point_kernel<op,true><<<blocks,256,0,stream>>>(a,b,grad,out,n,vec);
    else point_kernel<op,false><<<blocks,256,0,stream>>>(a,b,grad,out,n,vec);
}
}  // namespace

void point(Point op, const float* a, const float* b, const float* g, float* y, Size n, cudaStream_t s) {
    switch (op) {
        case Point::add: return launch<Point::add>(a,b,g,y,n,s);
        case Point::mul: return launch<Point::mul>(a,b,g,y,n,s);
        case Point::relu: return launch<Point::relu>(a,b,g,y,n,s);
        case Point::silu: return launch<Point::silu>(a,b,g,y,n,s);
        case Point::swiglu:
            if (g) throw std::invalid_argument("use swiglu_backward for both input gradients");
            return launch<Point::swiglu>(a,b,nullptr,y,n,s);
    }
}

void sum(const float* input, float* temp, float* out, Size n, cudaStream_t stream) {
    int blocks = reduction_blocks(n);
    reduce_kernel<<<blocks,256,0,stream>>>(input,temp,n);
    reduce_kernel<<<1,256,0,stream>>>(temp,out,blocks);
}

void transpose(const float* x, float* out, int r, int c, cudaStream_t s) {
    transpose_kernel<<<dim3(ceil_div(c,32),ceil_div(r,32)),dim3(32,8),0,s>>>(x,out,r,c);
}

void multiply(const float* a, const float* b, float* out, Matrix m, cudaStream_t s) {
    multiply_kernel<<<dim3(ceil_div(m.cols,16),ceil_div(m.rows,16),m.batch),dim3(16,16),0,s>>>(a,b,out,m);
}

void rms(const float* x, const float* w, float* y, int r, int c, float eps, cudaStream_t s) {
    rms_kernel<<<r,threads_for(c),0,s>>>(x,w,y,c,eps);
}

void swiglu_backward(const float* gate, const float* up, const float* grad,
                     float* dgate, float* dup, Size n, cudaStream_t stream) {
    int blocks = int(std::min<Size>(65535, ceil_div(n, 256)));
    swiglu_grad_kernel<<<blocks,256,0,stream>>>(gate,up,grad,dgate,dup,n);
}

void rms_backward(const float* x, const float* w, const float* grad, float* dx, float* dw,
                  float* inverses, int rows, int cols, float eps, cudaStream_t stream) {
    rms_grad_rows<<<rows,threads_for(cols),0,stream>>>(x,w,grad,dx,inverses,cols,eps);
    rms_grad_columns<<<ceil_div(cols,32),dim3(32,8),0,stream>>>(x,grad,inverses,dw,rows,cols);
}

int occupancy() {
    int count = 0;
    cudaError_t status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,reduce_kernel,256,0);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return count;
}
}  // namespace titan
