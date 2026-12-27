#include "kernels.hpp"
#include <cublasLt.h>
#include <stdexcept>

namespace {
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt failure " + std::to_string(int(status)));
}

struct Context {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulPreference_t prefs{};
    ~Context() {
        if (prefs) cublasLtMatmulPreferenceDestroy(prefs);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};

void layout(cublasLtMatrixLayout_t* desc, int rows, int cols) {
    check(cublasLtMatrixLayoutCreate(desc,CUDA_R_32F,rows,cols,cols));
    const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    check(cublasLtMatrixLayoutSetAttribute(*desc,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
}
}  // namespace

void titan::blas_multiply(const float* a, const float* b, float* out, Matrix m, cudaStream_t stream) {
    Context c;
    check(cublasLtCreate(&c.handle));
    check(cublasLtMatmulDescCreate(&c.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    layout(&c.a,m.rows,m.inner);
    layout(&c.b,m.inner,m.cols);
    layout(&c.c,m.rows,m.cols);
    check(cublasLtMatmulPreferenceCreate(&c.prefs));
    cublasLtMatmulHeuristicResult_t result{};
    int count = 0;
    check(cublasLtMatmulAlgoGetHeuristic(c.handle,c.op,c.a,c.b,c.c,c.c,c.prefs,1,&result,&count));
    if (!count) throw std::runtime_error("no compatible zero-workspace cuBLASLt algorithm");
    const float alpha = 1.f, beta = 0.f;
    check(cublasLtMatmul(c.handle,c.op,&alpha,a,c.a,b,c.b,&beta,out,c.c,out,c.c,
                         &result.algo,nullptr,0,stream));
}
