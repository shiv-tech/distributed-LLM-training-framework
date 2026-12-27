#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace titan {
using Size = std::int64_t;

constexpr Size ceil_div(Size n, Size d) {
    if (n < 0 || d <= 0) throw std::invalid_argument("invalid division");
    return n / d + (n % d != 0);
}

inline Size elements(std::span<const Size> sizes) {
    Size product = 1;
    for (const Size dim : sizes) {
        if (dim <= 0) throw std::invalid_argument("positive dimensions required");
        if (product > std::numeric_limits<Size>::max() / dim)
            throw std::overflow_error("tensor size overflow");
        product *= dim;
    }
    return product;
}

constexpr int threads_for(Size width) {
    return width <= 64 ? 64 : width <= 128 ? 128 : 256;
}

constexpr int reduction_blocks(Size n) {
    return static_cast<int>(std::min<Size>(ceil_div(n, 512), 1024));
}

constexpr bool aligned4(std::uintptr_t address) {
    return (address & 15) == 0;
}

struct Matrix {
    int batch;
    int rows;
    int cols;
    int inner;
};

inline Matrix gemm(std::span<const Size> a, std::span<const Size> b, std::span<const Size> c) {
    if (a.size() != b.size() || a.size() != c.size() || (a.size() != 2 && a.size() != 3))
        throw std::invalid_argument("GEMM needs rank 2 or rank 3");
    const auto axis = a.size() - 2;
    const Size batch = axis ? a[0] : 1;
    if ((axis && (batch != b[0] || batch != c[0])) || a.back() != b[axis] ||
        c[axis] != a[axis] || c.back() != b.back())
        throw std::invalid_argument("incompatible GEMM dimensions");
    const Size largest = std::max({elements(a), elements(b), elements(c)});
    if (largest > std::numeric_limits<int>::max() || batch > 65535 || a[axis] > 65535 * 16)
        throw std::overflow_error("GEMM exceeds grid or indexing limits");
    return {int(batch), int(a[axis]), int(b.back()), int(a.back())};
}
}  // namespace titan
