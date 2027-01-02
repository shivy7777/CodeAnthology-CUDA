"""Additional differential/validation cases beyond each program's own checks."""
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.gpu


def load(day):
    paths = list((ROOT / "programs").glob(f"{day:03d}_*/main.py"))
    assert len(paths) == 1
    return runpy.run_path(str(paths[0]))


@pytest.mark.parametrize("day", [23, 24])
@pytest.mark.parametrize("width", [1, 31, 32, 33, 255, 256, 257, 511, 512, 513, 4097])
def test_reduction_widths(day, width, cuda):
    cp = cuda
    rng = np.random.default_rng(1000 + width)
    host = -np.abs(rng.standard_normal((5, width))).astype(np.float32)
    # Include a maximum in the tail and cancellation in sums.
    host[0, -1] = np.float32(12.5)
    x = cp.asarray(host)
    module = load(day)
    if day == 23:
        result = cp.asnumpy(module["row_sum"](x))
        np.testing.assert_allclose(
            result, host.sum(axis=1, dtype=np.float64), rtol=1e-12, atol=1e-12
        )
    else:
        np.testing.assert_array_equal(
            cp.asnumpy(module["row_max"](x)), host.max(axis=1)
        )
    cp.cuda.Stream.null.synchronize()


@pytest.mark.parametrize("day", [23, 24])
def test_reductions_reject_bad_shape_and_dtype(day, cuda):
    cp = cuda
    function = load(day)["row_sum" if day == 23 else "row_max"]
    for bad in (cp.empty((0, 3), dtype=cp.float32),
                cp.ones(3, dtype=cp.float32),
                cp.ones((2, 3), dtype=cp.float64)):
        with pytest.raises(ValueError):
            function(bad)


def test_fused_swiglu_shape_dtype_and_input_preservation(cuda):
    cp = cuda
    function = load(21)["fused_swiglu"]
    gate = cp.asarray([[-2.0, 0.0, 2.0]], dtype=cp.float64)
    up = cp.asarray([[3.0, -4.0, 5.0]], dtype=cp.float64)
    before_gate, before_up = gate.copy(), up.copy()
    actual = cp.asnumpy(function(gate, up))
    g, u = cp.asnumpy(gate), cp.asnumpy(up)
    np.testing.assert_allclose(actual, g / (1.0 + np.exp(-g)) * u)
    np.testing.assert_array_equal(cp.asnumpy(gate), cp.asnumpy(before_gate))
    np.testing.assert_array_equal(cp.asnumpy(up), cp.asnumpy(before_up))
    with pytest.raises(ValueError):
        function(gate, up[:, :1])
    with pytest.raises(ValueError):
        function(gate.astype(cp.float32), up.astype(cp.float32))


def test_residual_bias_rejects_invalid_inputs(cuda):
    cp = cuda
    function = load(22)["residual_bias_add"]
    x = cp.ones((2, 3), dtype=cp.float32)
    bias = cp.ones(3, dtype=cp.float32)
    for args in ((x, x[:1], bias), (x, x, bias[:1]),
                 (x.astype(cp.float64), x, bias)):
        with pytest.raises(ValueError):
            function(*args)
