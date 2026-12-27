"""Ahead-of-time NVIDIA code generation. No GPU, numerical comparison or timing is implied."""

import os

import pytest

sm = int(os.environ.get("TITANTRAIN_COMPILE_SM", "0"))
pytestmark = [
    pytest.mark.codegen,
    pytest.mark.skipif(sm == 0, reason="set TITANTRAIN_COMPILE_SM to an explicit target"),
]


def compile_cuda(fn, types, *constants, stages=1):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    names = fn.arg_names
    runtime = types.split()
    sig = dict(zip(names, [*runtime, *(["constexpr"] * len(constants))], strict=True))
    fixed = dict(zip(names[len(runtime) :], constants, strict=True))
    source = ASTSource(fn, signature=sig, constexprs=fixed)
    module = triton.compile(
        source, target=GPUTarget("cuda", sm, 32), options={"num_stages": stages, "num_warps": 4}
    )
    assert module.asm["cubin"] and ".entry" in module.asm["ptx"]
    return module.asm["ptx"]


@pytest.mark.skipif(sm < 90, reason="FP8 research target requires SM90 or later")
@pytest.mark.parametrize("lhs", ["fp8e4nv", "fp8e5"])
def test_fp8_projection_codegen(lhs):
    from titantrain.kernels.fp8 import STAGES, TILE
    from titantrain.kernels.triton_ops import _mm

    ptx = compile_cuda(_mm, f"*{lhs} *fp8e4nv *fp32 " + "i32 " * 7, TILE, TILE, TILE, stages=STAGES)
    if sm == 90:
        pair = "e4m3.e4m3" if lhs == "fp8e4nv" else "e5m2.e4m3"
        assert any("mma" in line and pair in line for line in ptx.splitlines())


@pytest.mark.parametrize("op", list(range(9)))
def test_point_codegen(op):
    from titantrain.kernels.triton_ops import _point

    y = "*i1" if op == 7 else "*fp32"
    for reverse in (False, True):
        compile_cuda(
            _point,
            f"*fp32 {y} *fp32 *fp32 *fp32 i32 i32",
            op,
            reverse,
            0.5,
            11,
            37,
            256,
        )


def test_row_codegen():
    from titantrain.kernels.triton_ops import _norm, _norm_grad, _norm_weights, _soft

    for layer, residual in ((True, False), (False, True), (False, False)):
        compile_cuda(_norm, "*fp32 " * 7 + "i32", 1e-5, layer, residual, 64)
        compile_cuda(_norm_grad, "*fp32 " * 7 + "i32", layer, residual, 64)
        compile_cuda(_norm_weights, "*fp32 " * 7 + "i32 i32", layer, residual, 16, 64)
    for mode in range(3):
        for reverse in (False, True):
            compile_cuda(_soft, "*fp32 *i64 *fp32 *fp32 i32", mode, reverse, -100, 64)


def test_misc_codegen():
    from titantrain.kernels.triton_ops import _adamw, _embedding, _rotate, _sum, _transpose

    compile_cuda(_transpose, "*fp32 *fp32 i32 i32", 32)
    compile_cuda(_sum, "*fp32 *fp32 i32", 1024)
    compile_cuda(_adamw, "*fp32 " * 4 + "i32 " + "fp32 " * 7, 256)
    for reverse in (False, True):
        compile_cuda(_embedding, "*fp32 *i64 *fp32 i32 i32 i32", reverse, 256)
        compile_cuda(_rotate, "*fp16 *fp32 *fp32 *fp16 i32 i32", reverse, 256)


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_dot_codegen(dtype):
    from titantrain.kernels.tiled import _forward, _grad_kv, _grad_q
    from titantrain.kernels.triton_ops import _mm

    if dtype == "bf16" and sm < 80:
        pytest.skip("native BF16 requires a suitable target")
    pointer = f"*{dtype} "
    compile_cuda(_mm, pointer * 3 + "i32 " * 7, 32, 32, 32)
    for causal, window, tile, width in ((True, 13, 32, 64), (False, 0, 16, 128)):
        compile_cuda(
            _forward, pointer * 4 + "*fp32 i32 i32 i32 i32 fp32", causal, window, tile, width
        )
        compile_cuda(
            _grad_q, pointer * 5 + "*fp32 *fp32 i32 i32 i32 i32 fp32", causal, window, tile, width
        )
        compile_cuda(
            _grad_kv, pointer * 6 + "*fp32 *fp32 i32 i32 i32 fp32", causal, window, tile, width
        )
