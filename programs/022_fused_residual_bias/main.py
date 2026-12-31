import cupy as cp
import numpy as np


_residual_bias_kernel = cp.RawKernel(
    r"""
    extern "C" __global__
    void residual_bias_add(
        const float* x,
        const float* residual,
        const float* bias,
        float* output,
        const long long total,
        const long long columns
    ) {
        const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < total) {
            const long long column = i % columns;
            output[i] = (x[i] + residual[i]) + bias[column];
        }
    }
    """,
    "residual_bias_add",
)


def residual_bias_add(x, residual, bias):
    """Compute X + residual + per-column bias using one CUDA kernel."""
    if x.ndim != 2 or 0 in x.shape or residual.shape != x.shape:
        raise ValueError("X and residual must be matching nonempty 2D arrays")
    if bias.shape != (x.shape[1],):
        raise ValueError("Bias must contain one value per column")
    if any(a.dtype != cp.float32 for a in (x, residual, bias)):
        raise ValueError("This kernel requires float32 inputs")

    # RawKernel indexes flat pointers; normalize views to contiguous storage.
    x, residual, bias = [
        cp.ascontiguousarray(a) for a in (x, residual, bias)
    ]
    output = cp.empty_like(x)
    threads = 256
    blocks = (x.size + threads - 1) // threads
    _residual_bias_kernel(
        (blocks,), (threads,),
        (x, residual, bias, output, np.int64(x.size), np.int64(x.shape[1])),
    )
    return output


def check_case(x, residual, bias):
    result = cp.asnumpy(residual_bias_add(x, residual, bias))
    expected = (cp.asnumpy(x) + cp.asnumpy(residual)) + cp.asnumpy(bias)
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
    assert result.shape == x.shape and result.dtype == np.float32
    assert np.all(np.isfinite(result))
    return result


def main():
    rng = np.random.default_rng(22)
    x = cp.asarray(rng.standard_normal((37, 65)).astype(np.float32))
    residual = cp.asarray(rng.standard_normal((37, 65)).astype(np.float32))
    bias = cp.asarray(rng.standard_normal(65).astype(np.float32))
    result = check_case(x, residual, bias)

    # 2405 elements require a partial final block; its extra threads do no work.
    check_case(x[:1, :1], residual[:1, :1], bias[:1])
    check_case(x[:, ::2], residual[:, ::2], bias[::2])
    check_case(x.T, residual.T, cp.zeros(37, dtype=cp.float32))

    zero_bias = check_case(x, residual, cp.zeros_like(bias))
    np.testing.assert_allclose(
        zero_bias, cp.asnumpy(x + residual), rtol=1e-6, atol=1e-6
    )
    bias_only = check_case(cp.zeros_like(x), cp.zeros_like(x), bias)
    np.testing.assert_array_equal(
        bias_only, np.broadcast_to(cp.asnumpy(bias), x.shape)
    )
    known = check_case(
        cp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=cp.float32),
        cp.asarray([[10.0, 20.0], [30.0, 40.0]], dtype=cp.float32),
        cp.asarray([0.5, -0.5], dtype=cp.float32),
    )
    np.testing.assert_array_equal(known, [[11.5, 21.5], [33.5, 43.5]])

    print(f"Output shape: {result.shape}; elements: {result.size}")
    print("CUDA RawKernel output matches NumPy!")
    print("Partial-block, single-element, view, zero-bias, and known-value checks passed!")


if __name__ == "__main__":
    main()
