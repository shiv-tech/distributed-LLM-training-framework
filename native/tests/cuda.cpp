// Direct runtime checks link the same device code as the Python extension.
#include "kernels.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using Floats = std::vector<float>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceArray {
    float* data = nullptr;
    explicit DeviceArray(std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(float)));
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { if (data) cudaFree(data); }
};

Floats values(std::size_t n, int salt = 0) {
    Floats result(n);
    for (std::size_t i = 0; i < n; ++i)
        result[i] = (int((i * 31 + salt) % 37) - 18) * 0.125f;
    return result;
}

class Device : public ::testing::Test {
protected:
    cudaStream_t stream = nullptr;

    void SetUp() override {
        int devices = 0;
        auto state = cudaGetDeviceCount(&devices);
        if (state == cudaErrorNoDevice || state == cudaErrorInsufficientDriver ||
            (state == cudaSuccess && !devices)) {
            GTEST_SKIP() << "No CUDA device available";
        }
        check(state);
        int least = 0, greatest = 0;
        check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least));
    }

    void TearDown() override {
        if (stream) check(cudaStreamDestroy(stream));
    }

    void upload(const DeviceArray& to, const Floats& from) {
        check(cudaMemcpyAsync(to.data, from.data(), from.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
    }

    Floats read(const DeviceArray& src, std::size_t count) {
        check(cudaGetLastError());
        Floats result(count);
        check(cudaMemcpyAsync(result.data(), src.data, count * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return result;
    }
};

TEST_F(Device, VectorTailsAndActivationGradients) {
    // Exercise aligned float4 loads, a three-lane tail and the scalar misalignment path.
    constexpr int n = 4099;
    const auto a = values(n + 2), b = values(n + 2, 7);
    DeviceArray x(n + 2), y(n + 2), out(n + 2);
    upload(x, a);
    upload(y, b);
    for (int offset : {0, 1}) {
        for (auto op : {titan::Point::add, titan::Point::mul,
                        titan::Point::relu, titan::Point::silu}) {
            for (bool reverse : {false, true}) {
                bool activation = op == titan::Point::relu || op == titan::Point::silu;
                if (reverse && !activation) continue;
                check(cudaMemsetAsync(out.data, 0, (n + 2) * sizeof(float), stream));
                titan::point(op, x.data + offset, activation ? nullptr : y.data + offset,
                             reverse ? y.data + offset : nullptr, out.data + offset, n, stream);
                auto actual = read(out, n + 2);
                if (offset) ASSERT_EQ(actual[0], 0.f);
                ASSERT_EQ(actual[n + offset], 0.f);
                for (int i = offset; i < n + offset; ++i) {
                    float expected = 0.f;
                    float s = 1.f / (1.f + std::exp(-a[i]));
                    switch (op) {
                        case titan::Point::add: expected = a[i] + b[i]; break;
                        case titan::Point::mul: expected = a[i] * b[i]; break;
                        case titan::Point::relu:
                            expected = a[i] > 0.f ? (reverse ? b[i] : a[i]) : 0.f;
                            break;
                        case titan::Point::silu:
                            expected = reverse ? b[i] * s * (1 + a[i] * (1 - s)) : a[i] * s;
                            break;
                    }
                    ASSERT_NEAR(actual[i], expected, 2e-6f) << "element " << i;
                }
            }
        }
    }
}

TEST_F(Device, TwoPassReductionAndOccupancy) {
    for (int n : {1, 37, 513, 529331}) {
        const auto a = values(n);
        DeviceArray x(n), scratch(titan::reduction_blocks(n)), result(1);
        upload(x, a);
        titan::sum(x.data, scratch.data, result.data, n, stream);
        EXPECT_EQ(read(result, 1)[0], std::accumulate(a.begin(), a.end(), 0.f));
    }
    EXPECT_GT(titan::occupancy(), 0);
}

TEST_F(Device, RectangularTranspose) {
    constexpr int m = 37, n = 53;
    auto a = values(m * n);
    DeviceArray x(m * n), out(m * n);
    upload(x, a);
    titan::transpose(x.data, out.data, m, n, stream);
    auto result = read(out, m * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            ASSERT_EQ(a[i * n + j], result[j * m + i]);
}

TEST_F(Device, IrregularBatchedProducts) {
    constexpr int m = 17, n = 31, k = 23;
    for (int batches : {1, 3}) {
        auto a = values(batches * m * k), b = values(batches * k * n, 9);
        DeviceArray x(a.size()), y(b.size()), out(batches * m * n);
        upload(x, a);
        upload(y, b);
        titan::multiply(x.data, y.data, out.data, {batches, m, n, k}, stream);
        auto result = read(out, batches * m * n);
        for (int z = 0; z < batches; ++z) {
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    float expected = 0.f;
                    for (int p = 0; p < k; ++p)
                        expected += a[(z * m + i) * k + p] * b[(z * k + p) * n + j];
                    ASSERT_EQ(result[(z * m + i) * n + j], expected);
                }
            }
        }
    }
}

TEST_F(Device, SwiGLUValuesAndBothGradients) {
    constexpr int n = 1031;
    auto a = values(n), b = values(n, 17), g = values(n, 31);
    DeviceArray gate(n), up(n), grad(n), out(n), dgate(n), dup(n);
    upload(gate, a);
    upload(up, b);
    upload(grad, g);
    titan::point(titan::Point::swiglu, gate.data, up.data, nullptr, out.data, n, stream);
    titan::swiglu_backward(gate.data, up.data, grad.data, dgate.data, dup.data, n, stream);
    auto y = read(out, n), da = read(dgate, n), db = read(dup, n);
    for (int i = 0; i < n; ++i) {
        double s = 1.0 / (1.0 + std::exp(-double(a[i])));
        ASSERT_NEAR(y[i], a[i] * s * b[i], 2e-6);
        ASSERT_NEAR(da[i], g[i] * b[i] * s * (1.0 + a[i] * (1.0 - s)), 2e-6);
        ASSERT_NEAR(db[i], g[i] * a[i] * s, 2e-6);
    }
}

TEST_F(Device, NormalizationGradients) {
    constexpr int rows = 37;
    constexpr float eps = 1e-5f;
    for (int width : {1, 55, 97, 263}) {
        auto a = values(rows * width), w = values(width, 5), g = values(rows * width, 13);
        std::fill_n(a.begin(), width, 0.f);
        DeviceArray x(a.size()), scale(width), grad(a.size()), inverse(rows);
        DeviceArray dx(a.size()), dw(width);
        upload(x, a);
        upload(scale, w);
        upload(grad, g);
        titan::rms_backward(x.data, scale.data, grad.data, dx.data, dw.data, inverse.data,
                            rows, width, eps, stream);
        auto input_grad = read(dx, a.size()), weight_grad = read(dw, width);
        std::vector<double> expected_dw(width, 0.);
        for (int r = 0; r < rows; ++r) {
            double ss = 0., dot = 0.;
            for (int j = 0; j < width; ++j) {
                int i = r * width + j;
                ss += double(a[i]) * a[i];
                dot += double(a[i]) * w[j] * g[i];
            }
            double inv = 1.0 / std::sqrt(ss / width + eps);
            for (int j = 0; j < width; ++j) {
                int i = r * width + j;
                double expected = inv * (g[i] * w[j] - a[i] * inv * inv * dot / width);
                ASSERT_NEAR(input_grad[i], expected, 1e-5 * (1. + std::abs(expected)));
                expected_dw[j] += double(g[i]) * a[i] * inv;
            }
        }
        for (int j = 0; j < width; ++j)
            ASSERT_NEAR(weight_grad[j], expected_dw[j], 2e-5);
    }
}

TEST_F(Device, NormalizationBlockSizes) {
    constexpr int rows = 5;
    constexpr float eps = 1e-5f;
    for (int width : {1, 57, 111, 263}) {
        auto a = values(rows * width), w = values(width, 3);
        std::fill_n(a.begin(), width, 0.f);
        DeviceArray x(a.size()), scale(width), out(a.size());
        upload(x, a);
        upload(scale, w);
        titan::rms(x.data, scale.data, out.data, rows, width, eps, stream);
        auto result = read(out, a.size());
        for (int r = 0; r < rows; ++r) {
            auto start = a.begin() + r * width;
            double ss = std::inner_product(start, start + width, start, 0.0);
            for (int j = 0; j < width; ++j) {
                auto expected = start[j] * w[j] / std::sqrt(ss / width + eps);
                ASSERT_NEAR(result[r * width + j], expected, 2e-6);
            }
        }
    }
}
}  // namespace
