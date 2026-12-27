"""Run Triton's interpreter on CPU. This checks arithmetic only, never CUDA codegen or timing."""

import os

import pytest
import torch

from titantrain.benchmark import case, tolerances
from titantrain.kernels.reference import OPS

pytestmark = [
    pytest.mark.interpreter,
    pytest.mark.skipif(
        os.getenv("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1 before import"
    ),
]


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize(
    "dtype,rows,width", [(torch.float32, 11, 18), (torch.float32, 1, 1), (torch.float16, 37, 58)]
)
def test_interpreter(op, dtype, rows, width):
    pytest.importorskip("triton")
    from titantrain.kernels.triton_ops import dispatch

    inputs, options = case(op, torch.device("cpu"), dtype, rows=rows, width=width)
    variables = [t.requires_grad_() for t in inputs if t.is_floating_point()]
    expected = OPS[op](*inputs, **options)
    actual = dispatch(op, inputs, options)
    atol, rtol = tolerances(dtype, op)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    grad = torch.randn(expected.shape, generator=torch.Generator().manual_seed(27)).to(
        expected.dtype
    )
    wanted = torch.autograd.grad(expected, variables, grad)
    observed = torch.autograd.grad(actual, variables, grad)
    torch.testing.assert_close(observed, wanted, atol=atol * 2, rtol=rtol * 2)
