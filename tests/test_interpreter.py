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
def test_interpreter(op):
    pytest.importorskip("triton")
    from titantrain.kernels.triton_ops import dispatch

    inputs, options = case(op, torch.device("cpu"), torch.float32, rows=11, width=18)
    variables = [t.requires_grad_() for t in inputs if t.is_floating_point()]
    expected = OPS[op](*inputs, **options)
    actual = dispatch(op, inputs, options)
    atol, rtol = tolerances(torch.float32, op)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    grad = torch.randn(expected.shape, generator=torch.Generator().manual_seed(27))
    wanted = torch.autograd.grad(expected, variables, grad)
    observed = torch.autograd.grad(actual, variables, grad)
    torch.testing.assert_close(observed, wanted, atol=atol * 2, rtol=rtol * 2)
