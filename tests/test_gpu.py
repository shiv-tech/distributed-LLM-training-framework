"""Checks for real CUDA execution. No CPU fallback satisfies these tests."""

import importlib.util

import pytest
import torch

from titantrain.benchmark import case, tolerances
from titantrain.kernels.api import run
from titantrain.kernels.native import SUPPORTED
from titantrain.kernels.reference import OPS, attention
from titantrain.runtime import CopyEngine, CudaReplay, TensorSpec, Workspace, memory_stats

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]
TRITON = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="requires Triton")


def compare(op, backend, dtype, rows, width):
    inputs, options = case(op, torch.device("cuda"), dtype, rows, width)
    floats = [x.requires_grad_() for x in inputs if x.is_floating_point()]
    expected = run(op, *inputs, **options)
    actual = run(op, *inputs, backend=backend, **options)
    atol, rtol = tolerances(dtype, op)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    torch.manual_seed(27)
    grad = torch.randn_like(expected)
    wanted = torch.autograd.grad(expected, floats, grad)
    result = torch.autograd.grad(actual, floats, grad)
    for dx, ref in zip(result, wanted, strict=True):
        torch.testing.assert_close(dx, ref, atol=atol * 2, rtol=rtol * 2)


@TRITON
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_triton(op, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("no hardware BF16")
    compare(op, "triton", dtype, 37, 58)
    if dtype == torch.float32:
        compare(op, "triton", dtype, 1, 1)


@TRITON
@pytest.mark.parametrize(
    ("s", "h", "g", "d", "window"), [(1, 1, 1, 16, 1), (65, 6, 2, 32, 9), (71, 4, 1, 80, 0)]
)
def test_noncontiguous_attention(s, h, g, d, window):
    q, k, v = [
        torch.randn(1, s, heads, d, device="cuda", requires_grad=True).transpose(1, 2)
        for heads in (h, g, g)
    ]
    expected = attention(q, k, v, window)
    actual = run("tiled_attention", q, k, v, window=window, backend="triton")
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (q, k, v), grad),
        torch.autograd.grad(expected, (q, k, v), grad),
        atol=5e-5,
        rtol=5e-5,
    )


@pytest.mark.native
@pytest.mark.parametrize("op", sorted(SUPPORTED))
def test_native(op):
    pytest.importorskip("_titantrain_cuda")
    compare(op, "native", torch.float32, 41, 55)
    compare(op, "native", torch.float32, 1, 1)


@pytest.mark.native
def test_native_layout_rejection():
    cuda = pytest.importorskip("_titantrain_cuda")
    x = torch.randn(129, device="cuda")
    dy = torch.empty_like(x[:128])
    dx = torch.empty_like(dy)
    with pytest.raises(ValueError):
        cuda.dispatch("silu", x[:-1], None, None, x[1:], 1e-5)
    with pytest.raises(ValueError):
        cuda.pair_backward("swiglu", x[:-1], x[:-1], dy, dx, dy, None, 1e-5)
    with pytest.raises(ValueError):
        cuda.pair_backward("rms_norm", x[:-1], x[:-1], x[:-1], dx, dy, None, 1e-5)


@pytest.mark.native
@pytest.mark.parametrize("library", ["cublaslt", "cutlass"])
def test_library_mm(library):
    pytest.importorskip("_titantrain_cuda")
    from titantrain.kernels.native import library_mm

    a = torch.randn(41, 55, device="cuda")
    b = torch.randn(55, 27, device="cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())
        try:
            actual = library_mm(a, b, library)
        except ValueError as exc:
            if "TITANTRAIN_CUBLASLT" in str(exc) or "CUTLASS_ROOT" in str(exc):
                pytest.skip(str(exc))
            raise
        torch.testing.assert_close(actual, a @ b, atol=2e-4, rtol=2e-4)
    from titantrain.benchmark import kernels

    result = kernels(a.device, library, a.dtype, ["matmul"], 41, 55, 1, 2)
    assert [row["backend"] for row in result["samples"]] == ["torch", library]


def test_cuda_runtime():
    engine = CopyEngine()
    x = torch.randn(3, 17)
    dev = torch.device("cuda", 0)
    y = engine.submit(x, dev).wait()
    torch.testing.assert_close(engine.submit(y, torch.device("cpu")).wait(), x)
    pool = Workspace(65536)
    with pool.lease(TensorSpec.of(y)) as scratch:
        scratch.copy_(y)
    other = torch.cuda.Stream()
    with torch.cuda.stream(other), pool.lease(TensorSpec.of(y)) as scratch:
        torch.testing.assert_close(scratch, y)
    graph = CudaReplay(lambda t: t.sin() + t, y)
    z = torch.randn_like(y)
    torch.testing.assert_close(graph(z), z.sin() + z)
    with torch.cuda.stream(other):
        first = graph(y)
    second = graph(z)
    torch.cuda.current_stream(dev).wait_stream(other)
    torch.testing.assert_close(first, y.sin() + y)
    torch.testing.assert_close(second, z.sin() + z)
    with pytest.raises(ValueError):
        graph(y.flatten())
    with pytest.raises(ValueError):
        graph(y, z)
    assert memory_stats(dev)["peak_allocated"] > 0
    if torch.cuda.device_count() > 1:
        torch.testing.assert_close(engine.submit(y, torch.device("cuda", 1)).wait().cpu(), x)


def test_graph_measurements():
    from titantrain.benchmark import kernels

    result = kernels(
        torch.device("cuda", 0),
        "torch",
        torch.float32,
        ["add", "rms_norm"],
        13,
        37,
        warmup=1,
        repeats=2,
        graph=True,
    )
    assert [row["execution"] for row in result["samples"]] == ["eager", "cuda_graph"] * 2
    assert all(r["median_ms"] > 0 for r in result["samples"])


@TRITON
def test_fused_adamw():
    from titantrain.optim.engine import update

    expected = torch.nn.Parameter(torch.randn(1033, device="cuda"))
    actual = expected.detach().clone()
    optimizer = torch.optim.AdamW([expected], lr=0.002, weight_decay=0.1)
    state = {}
    for i in range(1, 9):
        grad = torch.randn_like(expected)
        expected.grad = grad.clone()
        optimizer.step()
        update(actual, grad, state, kind="adamw", step=i, lr=0.002, decay=0.1, fused=True)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(
    ("backend", "offload"),
    [
        pytest.param("triton", False, marks=TRITON),
        ("torch", True),
        pytest.param("triton", True, marks=TRITON),
        pytest.param("native", False, marks=pytest.mark.native),
        pytest.param("native", True, marks=pytest.mark.native),
    ],
)
def test_training_matches_dense_cuda(backend, offload):
    """Exercise the entire decoder and optimizer with uneven, accumulated CUDA batches."""
    from titantrain.config import Config, ModelConfig, ParallelConfig, TrainConfig
    from titantrain.data.loader import BatchSource
    from titantrain.parallel.topology import Mesh
    from titantrain.trainer import Trainer

    if backend == "native":
        pytest.importorskip("_titantrain_cuda")

    def train(kernel, host):
        cfg = Config(
            model=ModelConfig(64, 17, 64, 2, 4, 1, 96, window=9),
            parallel=ParallelConfig(zero=3 if host else 0, parameter_cpu=host, optimizer_cpu=host),
            train=TrainConfig(
                steps=3,
                global_batch=3,
                micro_batch=2,
                device="cuda",
                kernel=kernel,
                offload_activations=host,
            ),
        )
        mesh = Mesh(cfg.parallel, torch.device("cuda", torch.cuda.current_device()))
        source = BatchSource(cfg, mesh)
        runner = Trainer(cfg, mesh)
        try:
            history = [runner.step(source.next()) for _ in range(cfg.train.steps)]
            assert [r["updates"] for r in history] == [1, 2, 3]
            assert all(r["valid_tokens"] == 51 and r["peak_allocated"] > 0 for r in history)
            slots = runner.optimizer.slots.values()
            assert all(slot.weight.is_cuda != host for slot in slots)
            assert all(slot.state["m"].is_cuda != host for slot in slots)
            if host:
                assert all(slot.weight.is_pinned() for slot in slots)
            return (
                torch.tensor([[r["loss"], r["grad_norm"]] for r in history]),
                {slot.name: slot.weight.cpu() for slot in slots},
                {slot.name: {k: v.cpu() for k, v in slot.state.items()} for slot in slots},
            )
        finally:
            runner.close()

    expected = train("torch", False)
    actual = train(backend, offload)
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual[1], expected[1], rtol=2e-4, atol=5e-6)
    torch.testing.assert_close(actual[2], expected[2], rtol=2e-4, atol=5e-7)


@TRITON
def test_invalid_inputs():
    x = torch.randn(2, 3, device="cuda")
    with pytest.raises(ValueError):
        run("embedding", x, torch.tensor([-1], device=x.device), backend="triton")
    with pytest.raises(ValueError):
        run("rms_norm", x, torch.ones(4, device=x.device), backend="triton")
    with pytest.raises(ValueError):
        run("matmul", x, x, backend="triton")
