#include "layout.hpp"
#include <gtest/gtest.h>
#include <array>

using namespace titan;

TEST(Layout, RoundingHasNoAdditionOverflow) {
    constexpr auto maximum = std::numeric_limits<Size>::max();
    EXPECT_EQ(ceil_div(maximum, 2), maximum / 2 + 1);
    EXPECT_EQ(ceil_div(0, 7), 0);
    EXPECT_THROW(ceil_div(1, 0), std::invalid_argument);
    EXPECT_THROW(elements(std::array<Size, 2>{maximum, 2}), std::overflow_error);
}

TEST(Layout, MatrixContract) {
    std::array<Size, 3> a{3, 11, 5}, b{3, 5, 7}, c{3, 11, 7};
    const auto shape = gemm(a, b, c);
    EXPECT_EQ(shape.batch, 3);
    EXPECT_EQ(shape.inner, 5);
    b[0] = 1;
    EXPECT_THROW(gemm(a, b, c), std::invalid_argument);
    EXPECT_THROW(gemm(a, c, b), std::invalid_argument);
}

TEST(Layout, LaunchLimits) {
    EXPECT_EQ(threads_for(1), 64);
    EXPECT_EQ(threads_for(96), 128);
    EXPECT_EQ(threads_for(8192), 256);
    EXPECT_EQ(reduction_blocks(513), 2);
    EXPECT_EQ(reduction_blocks(1000000000), 1024);
    EXPECT_TRUE(aligned4(0x1200));
    EXPECT_FALSE(aligned4(0x1204));
}
