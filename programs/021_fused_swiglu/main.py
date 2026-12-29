import cupy as cp
import numpy as np


# CuPy compiles this CUDA C operation on first use.
_swiglu_kernel = cp.ElementwiseKernel(
    "float64 gate, float64 up",
    "float64 output",
    r"""
    const double decay = exp(-fabs(gate));
    const double sigmoid = gate >= 0.0
        ? 1.0 / (1.0 + decay)
        : decay / (1.0 + decay);
    output = (gate * sigmoid) * up;
    """,
    "fused_swiglu_float64",
)


def fused_swiglu(gate, up):
    """Compute SiLU(gate) * up for matching nonempty float64 GPU arrays."""
    if gate.shape != up.shape or gate.size == 0:
        raise ValueError("Inputs must have matching, nonempty shapes")
    if gate.dtype != cp.float64 or up.dtype != cp.float64:
        raise ValueError("This demonstration requires float64 inputs")
    return _swiglu_kernel(gate, up)


def check_case(gate, up):
    result = cp.asnumpy(fused_swiglu(gate, up))
    gate_cpu, up_cpu = cp.asnumpy(gate), cp.asnumpy(up)

    # Independent CPU expression for the same sigmoid activation.
    reference = gate_cpu * (0.5 + 0.5 * np.tanh(gate_cpu / 2.0)) * up_cpu
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-12)

    # Also compare with a sequence of ordinary CuPy array operations.
    decay = cp.exp(-cp.abs(gate))
    sigmoid = cp.where(gate >= 0.0, 1.0 / (1.0 + decay), decay / (1.0 + decay))
    unfused = (gate * sigmoid) * up
    np.testing.assert_allclose(
        result, cp.asnumpy(unfused), rtol=1e-10, atol=1e-12
    )
    assert result.shape == gate.shape and np.all(np.isfinite(result))
    return result


def main():
    rng = np.random.default_rng(21)
    gate = cp.asarray(rng.standard_normal((64, 96)))
    up = cp.asarray(rng.standard_normal((64, 96)))
    result = check_case(gate, up)

    np.testing.assert_array_equal(
        check_case(cp.zeros_like(gate), up), np.zeros(gate.shape)
    )
    np.testing.assert_array_equal(
        check_case(gate, cp.zeros_like(up)), np.zeros(gate.shape)
    )

    extreme = cp.asarray([-1000.0, 0.0, 1000.0], dtype=cp.float64)
    np.testing.assert_allclose(
        check_case(extreme, cp.ones_like(extreme)),
        [0.0, 0.0, 1000.0], atol=1e-12,
    )
    known = check_case(
        cp.full((1,), np.log(3.0), dtype=cp.float64),
        cp.full((1,), 2.0, dtype=cp.float64),
    )
    np.testing.assert_allclose(known, [1.5 * np.log(3.0)], rtol=1e-10)

    # ElementwiseKernel handles GPU views with noncontiguous strides.
    check_case(gate[:, ::2], up[:, ::2])
    check_case(gate.T, up.T)
    check_case(gate.ravel()[:1003], up.ravel()[:1003])

    print(f"Output shape: {result.shape}")
    print("Fused CUDA kernel matches NumPy and unfused CuPy results!")
    print("Zero, extreme, known-value, strided, transpose, and odd-size checks passed!")


if __name__ == "__main__":
    main()
