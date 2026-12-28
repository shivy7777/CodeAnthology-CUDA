import cupy as cp
import numpy as np


def silu(values):
    # Both branches use exp(-abs(x)), so large negative inputs cannot overflow.
    decay = cp.exp(-cp.abs(values))
    sigmoid = cp.where(values >= 0.0, 1.0 / (1.0 + decay), decay / (1.0 + decay))
    return values * sigmoid


def swiglu(inputs, gate_weight, up_weight, down_weight):
    """Bias-free SwiGLU: (SiLU(X @ W_gate) * (X @ W_up)) @ W_down."""
    matrices = (inputs, gate_weight, up_weight, down_weight)
    if any(x.ndim != 2 or 0 in x.shape for x in matrices):
        raise ValueError("Expected nonempty 2D matrices")
    if gate_weight.shape != up_weight.shape:
        raise ValueError("Gate and up projection weights must have matching shapes")
    if inputs.shape[1] != gate_weight.shape[0]:
        raise ValueError("Input features must match the projection input dimension")
    if gate_weight.shape[1] != down_weight.shape[0]:
        raise ValueError("Hidden features must match the down projection dimension")

    gate = inputs @ gate_weight
    up = inputs @ up_weight
    return (silu(gate) * up) @ down_weight


def check_case(inputs, gate_weight, up_weight, down_weight):
    arrays = (inputs, gate_weight, up_weight, down_weight)
    result = cp.asnumpy(swiglu(*(cp.asarray(x) for x in arrays)))

    # CPU reference uses the equivalent tanh expression for sigmoid.
    gate = inputs @ gate_weight
    activated = gate * (0.5 + 0.5 * np.tanh(gate / 2.0))
    reference = (activated * (inputs @ up_weight)) @ down_weight
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-12)
    assert result.shape == (inputs.shape[0], down_weight.shape[1])
    assert np.all(np.isfinite(result))
    return result


def main():
    rng = np.random.default_rng(20)
    inputs = rng.standard_normal((64, 32))
    gate_weight = rng.standard_normal((32, 96)) / np.sqrt(32)
    up_weight = rng.standard_normal((32, 96)) / np.sqrt(32)
    down_weight = rng.standard_normal((96, 32)) / np.sqrt(96)
    result = check_case(inputs, gate_weight, up_weight, down_weight)

    # With no biases, zero inputs, gate weights, or up weights give zero output.
    for arrays in (
        (np.zeros_like(inputs), gate_weight, up_weight, down_weight),
        (inputs, np.zeros_like(gate_weight), up_weight, down_weight),
        (inputs, gate_weight, np.zeros_like(up_weight), down_weight),
    ):
        np.testing.assert_array_equal(check_case(*arrays), np.zeros_like(result))

    # Explicitly exercise the stable SiLU calculation at extreme magnitudes.
    extreme = cp.asarray([-1000.0, 0.0, 1000.0], dtype=cp.float64)
    with cp.errstate(over="raise", invalid="raise"):
        activated = cp.asnumpy(silu(extreme))
    np.testing.assert_allclose(activated, [0.0, 0.0, 1000.0], atol=1e-12)

    # Processing tokens in chunks must not change this token-wise operation.
    chunked = np.concatenate([
        check_case(chunk, gate_weight, up_weight, down_weight)
        for chunk in np.split(inputs, 4)
    ])
    np.testing.assert_allclose(chunked, result, rtol=1e-10, atol=1e-12)
    check_case(inputs[:1], gate_weight, up_weight, down_weight)

    print(f"Input shape: {inputs.shape}; hidden width: {gate_weight.shape[1]}")
    print(f"Output shape: {result.shape}")
    print("GPU and CPU results match!")
    print("Zero-input/gate/up, extreme SiLU, chunk, and single-token checks passed!")


if __name__ == "__main__":
    main()
