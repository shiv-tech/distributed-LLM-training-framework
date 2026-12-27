#include "kernels.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <vector>

namespace py = pybind11;
using namespace titan;

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
    std::vector<Size> shape;
    float* ptr = nullptr;
    Size count = 0;
    explicit Buffer(const py::object& obj, int device) {
        if (obj.is_none()) return;
        if (!py::isinstance(obj, py::module_::import("torch").attr("Tensor")) ||
            !obj.attr("is_cuda").cast<bool>() ||
            obj.attr("get_device")().cast<int>() != device ||
            !obj.attr("is_contiguous")().cast<bool>() ||
            py::str(obj.attr("dtype")).cast<std::string>() != "torch.float32")
            throw py::value_error("expected contiguous CUDA FP32 tensors on the current device");
        shape = obj.attr("shape").cast<std::vector<Size>>();
        count = elements(shape);
        ptr = reinterpret_cast<float*>(obj.attr("data_ptr")().cast<std::uintptr_t>());
        if (!ptr || count != obj.attr("numel")().cast<Size>())
            throw py::value_error("invalid tensor storage");
    }
};

void require(bool ok) {
    if (!ok) throw py::value_error("kernel arguments have incompatible shapes or layouts");
}

bool separate(const Buffer& a, const Buffer& b) {
    if (!a.ptr || !b.ptr) return true;
    const auto left = reinterpret_cast<std::uintptr_t>(a.ptr);
    const auto right = reinterpret_cast<std::uintptr_t>(b.ptr);
    return left < right ? (right - left) / sizeof(float) >= static_cast<std::uintptr_t>(a.count)
                        : (left - right) / sizeof(float) >= static_cast<std::uintptr_t>(b.count);
}

cudaStream_t current_stream() {
    auto cuda = py::module_::import("torch").attr("cuda");
    return reinterpret_cast<cudaStream_t>(
        cuda.attr("current_stream")().attr("cuda_stream").cast<std::uintptr_t>());
}

void check_rms(const Buffer& a, const Buffer& b, double epsilon) {
    require(b.shape.size() == 1 && b.count == a.shape.back() &&
            a.count < std::numeric_limits<int>::max()-256 &&
            std::isfinite(float(epsilon)) && float(epsilon) > 0.f);
}

void dispatch(const std::string& op, const py::object& x, const py::object& y,
              const py::object& gradient, const py::object& result, double epsilon) {
    int device;
    check(cudaGetDevice(&device));
    auto stream = current_stream();
    const Buffer a(x,device), b(y,device), g(gradient,device), out(result,device);
    require(a.ptr && out.ptr && !a.shape.empty() && separate(a,out) &&
            separate(b,out) && separate(g,out));
    if (op == "sum") {
        require(out.count == 1 && b.count >= reduction_blocks(a.count) && separate(a,b));
        titan::sum(a.ptr,b.ptr,out.ptr,a.count,stream);
    } else if (op == "transpose") {
        require(a.shape.size() == 2 && out.shape.size() == 2 && a.shape[0] == out.shape[1] &&
                a.shape[1] == out.shape[0] && a.shape[0] <= 65535*32 &&
                a.shape[1] < std::numeric_limits<int>::max()-32);
        transpose(a.ptr,out.ptr,int(a.shape[0]),int(a.shape[1]),stream);
    } else if (op == "matmul" || op == "bmm" || op == "cublaslt" || op == "cutlass") {
        const auto s = gemm(a.shape,b.shape,out.shape);
        require((op == "bmm") == (a.shape.size() == 3));
        if (op == "cublaslt") {
#ifdef TT_CUBLASLT
            blas_multiply(a.ptr,b.ptr,out.ptr,s,stream);
#else
            throw py::value_error("build with TITANTRAIN_CUBLASLT=ON");
#endif
        } else if (op == "cutlass") {
#ifdef TT_CUTLASS
            cutlass_multiply(a.ptr,b.ptr,out.ptr,s,stream);
#else
            throw py::value_error("supply CUTLASS_ROOT when configuring CMake");
#endif
        } else {
            multiply(a.ptr,b.ptr,out.ptr,s,stream);
        }
    } else if (op == "rms_norm") {
        require(a.shape == out.shape);
        check_rms(a,b,epsilon);
        rms(a.ptr,b.ptr,out.ptr,int(a.count/b.count),int(b.count),float(epsilon),stream);
    } else {
        require(a.shape == out.shape && (!g.ptr || g.shape == a.shape));
        Point kind;
        if (op == "add" || op == "mul" || op == "swiglu") {
            require(a.shape == b.shape && !g.ptr);
            kind = op == "add" ? Point::add : (op == "mul" ? Point::mul : Point::swiglu);
        } else if (op == "relu" || op == "silu") {
            kind = op == "relu" ? Point::relu : Point::silu;
        } else {
            throw py::value_error("unrecognized point operation");
        }
        point(kind,a.ptr,b.ptr,g.ptr,out.ptr,a.count,stream);
    }
    check(cudaGetLastError());
}

void pair_backward(const std::string& op, const py::object& x, const py::object& y,
                   const py::object& gradient, const py::object& dx, const py::object& dy,
                   const py::object& scratch, double epsilon) {
    int device;
    check(cudaGetDevice(&device));
    const auto stream = current_stream();
    const Buffer a(x,device), b(y,device), g(gradient,device);
    const Buffer da(dx,device), db(dy,device), tmp(scratch,device);
    require(a.ptr && b.ptr && g.ptr && da.ptr && db.ptr && !a.shape.empty() &&
            g.shape == a.shape && da.shape == a.shape && db.shape == b.shape);
    for (auto dst : {&da, &db, &tmp})
        require(separate(*dst,a) && separate(*dst,b) && separate(*dst,g));
    require(separate(da,db) && separate(da,tmp) && separate(db,tmp));
    if (op == "rms_norm") {
        check_rms(a,b,epsilon);
        require(tmp.count == a.count / b.count);
        rms_backward(a.ptr,b.ptr,g.ptr,da.ptr,db.ptr,tmp.ptr,int(tmp.count),
                     int(b.count),float(epsilon),stream);
    } else if (op == "swiglu") {
        require(a.shape == b.shape && !tmp.ptr);
        swiglu_backward(a.ptr,b.ptr,g.ptr,da.ptr,db.ptr,a.count,stream);
    } else {
        throw py::value_error("unknown paired gradient operation");
    }
    check(cudaGetLastError());
}
}  // namespace

PYBIND11_MODULE(_titantrain_cuda, m) {
    m.doc() = "TitanTrain CUDA kernels for contiguous PyTorch tensors";
    m.def("dispatch",&dispatch);
    m.def("pair_backward",&pair_backward);
    m.def("reduction_occupancy",&occupancy);
}
