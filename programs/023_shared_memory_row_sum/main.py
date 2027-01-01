import cupy as cp
import numpy as np


_row_sum_kernel = cp.RawKernel(
    r"""
    extern "C" __global__
    void row_sum(const float* x, double* output, const long long columns) {
        // The Python wrapper always launches exactly 256 threads per block.
        __shared__ double partial[256];
        const unsigned int tid = threadIdx.x;
        const long long row = (long long)blockIdx.x;

        double local_sum = 0.0;
        for (long long column = tid; column < columns; column += blockDim.x) {
            local_sum += (double)x[row * columns + column];
        }
        partial[tid] = local_sum;
        __syncthreads();

        // Every thread reaches every barrier, including threads with no input.
        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            output[row] = partial[0];
        }
    }
    """,
    "row_sum",
)


def row_sum(x):
    """Sum each float32 matrix row with float64 accumulation and output."""
    if x.ndim != 2 or 0 in x.shape:
        raise ValueError("Expected a nonempty 2D matrix")
    if x.dtype != cp.float32:
        raise ValueError("This kernel requires float32 input")
    x = cp.ascontiguousarray(x)
    output = cp.empty(x.shape[0], dtype=cp.float64)
    _row_sum_kernel(
        (x.shape[0],), (256,), (x, output, np.int64(x.shape[1]))
    )
    return output


def check_case(x):
    result = cp.asnumpy(row_sum(x))
    reference = np.sum(cp.asnumpy(x), axis=1, dtype=np.float64)
    np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)
    assert result.shape == (x.shape[0],)
    assert result.dtype == np.float64 and np.all(np.isfinite(result))
    return result


def main():
    rng = np.random.default_rng(23)
    # Exercise widths below, equal to, and above the block size.
    for width in (1, 17, 255, 256, 257, 1025):
        x = cp.asarray(rng.standard_normal((7, width)).astype(np.float32))
        check_case(x)

    x = cp.asarray(rng.standard_normal((37, 513)).astype(np.float32))
    result = check_case(x)
    check_case(x[:, ::2])
    check_case(x.T)

    np.testing.assert_array_equal(
        check_case(cp.zeros((3, 17), dtype=cp.float32)), np.zeros(3)
    )
    np.testing.assert_array_equal(
        check_case(cp.ones((3, 1025), dtype=cp.float32)), np.full(3, 1025.0)
    )
    # Float64 accumulation retains the small term in this cancellation case.
    cancellation = cp.asarray([[1e8, 1.0, -1e8]], dtype=cp.float32)
    np.testing.assert_array_equal(check_case(cancellation), [1.0])
    known = cp.asarray([[1, 2, 3], [-4, 5, -6]], dtype=cp.float32)
    np.testing.assert_array_equal(check_case(known), [6.0, -5.0])

    print(f"Input shape: {x.shape}; output shape: {result.shape}")
    print(f"First five row sums: {result[:5]}")
    print("Shared-memory CUDA reduction matches NumPy!")
    print("Block-boundary, view, zero, constant, and cancellation checks passed!")


if __name__ == "__main__":
    main()
