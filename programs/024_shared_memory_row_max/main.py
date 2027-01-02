import cupy as cp
import numpy as np


_row_max_kernel = cp.RawKernel(
    r"""
    #include <math.h>

    extern "C" __global__
    void row_max(const float* x, float* output, const long long columns) {
        // The wrapper launches exactly 256 threads per block.
        __shared__ float partial[256];
        const unsigned int tid = threadIdx.x;
        const long long row = (long long)blockIdx.x;

        // Zero would be incorrect for rows containing only negative values.
        float local_max = -INFINITY;
        for (long long column = tid; column < columns; column += blockDim.x) {
            local_max = fmaxf(local_max, x[row * columns + column]);
        }
        partial[tid] = local_max;
        __syncthreads();

        // Threads with no input still participate in every barrier.
        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
            }
            __syncthreads();
        }
        if (tid == 0) {
            output[row] = partial[0];
        }
    }
    """,
    "row_max",
)


def row_max(x):
    """Return one maximum per row of a nonempty, finite float32 GPU matrix."""
    if x.ndim != 2 or 0 in x.shape:
        raise ValueError("Expected a nonempty 2D matrix")
    if x.dtype != cp.float32:
        raise ValueError("This kernel requires float32 input")
    x = cp.ascontiguousarray(x)
    output = cp.empty(x.shape[0], dtype=cp.float32)
    _row_max_kernel(
        (x.shape[0],), (256,), (x, output, np.int64(x.shape[1]))
    )
    return output


def check_case(x):
    result = cp.asnumpy(row_max(x))
    reference = np.max(cp.asnumpy(x), axis=1)
    np.testing.assert_array_equal(result, reference)
    assert result.shape == (x.shape[0],)
    assert result.dtype == np.float32 and np.all(np.isfinite(result))
    return result


def main():
    rng = np.random.default_rng(24)
    for width in (1, 17, 255, 256, 257, 1025):
        x = cp.asarray(rng.standard_normal((7, width)).astype(np.float32))
        check_case(x)

        # Put the maximum in the final column, including beyond the first block.
        tail_max = -np.ones((3, width), dtype=np.float32)
        tail_max[:, -1] = [2.0, 3.0, 4.0]
        np.testing.assert_array_equal(check_case(cp.asarray(tail_max)), [2, 3, 4])

    x = cp.asarray(rng.standard_normal((37, 513)).astype(np.float32))
    result = check_case(x)
    check_case(x[:, ::2])
    check_case(x.T)
    np.testing.assert_array_equal(
        check_case(cp.full((3, 17), -7.0, dtype=cp.float32)), [-7, -7, -7]
    )
    np.testing.assert_array_equal(
        check_case(cp.zeros((2, 257), dtype=cp.float32)), [0, 0]
    )
    lowest = np.finfo(np.float32).min
    np.testing.assert_array_equal(
        check_case(cp.full((1, 17), lowest, dtype=cp.float32)), [lowest]
    )
    known = cp.asarray([[-8, -2, -5], [3, 9, 9]], dtype=cp.float32)
    np.testing.assert_array_equal(check_case(known), [-2, 9])

    print(f"Input shape: {x.shape}; output shape: {result.shape}")
    print(f"First five row maxima: {result[:5]}")
    print("Shared-memory CUDA row maxima match NumPy exactly!")
    print("Block-boundary, tail, view, negative, repeated-max, and extreme checks passed!")


if __name__ == "__main__":
    main()
