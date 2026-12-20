import cupy as cp
import numpy as np


def layer_norm(values, eps=1e-5):
    """Normalize rows of a finite floating-point matrix without affine scaling."""
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("Expected a nonempty 2D matrix")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    mean = cp.mean(values, axis=1, keepdims=True)
    centered = values - mean
    # Population variance: divide by the number of features.
    variance = cp.mean(centered * centered, axis=1, keepdims=True)
    return centered / cp.sqrt(variance + eps)


def check_case(values, eps=1e-5):
    result = cp.asnumpy(layer_norm(cp.asarray(values), eps))

    reference = np.stack([
        (row - row.mean()) / np.sqrt(row.var(ddof=0) + eps)
        for row in values
    ])
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-12)
    assert result.shape == values.shape
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result.mean(axis=1), 0.0, atol=1e-12)

    # With epsilon, output variance is slightly below 1 for nonconstant rows.
    variance = values.var(axis=1)
    expected_variance = variance / (variance + eps)
    np.testing.assert_allclose(
        result.var(axis=1), expected_variance, rtol=1e-10, atol=1e-12
    )
    return result


def main():
    rng = np.random.default_rng(12)
    values = rng.standard_normal((512, 1024))
    result = check_case(values)

    # Epsilon prevents division by zero on constant rows.
    constant = check_case(np.full((3, 8), 7.0))
    np.testing.assert_array_equal(constant, np.zeros((3, 8)))
    single_feature = check_case(np.array([[3.0], [-4.0]]))
    np.testing.assert_array_equal(single_feature, np.zeros((2, 1)))

    # Different offsets per row should leave normalization unchanged.
    offsets = rng.uniform(-100.0, 100.0, size=(512, 1))
    np.testing.assert_allclose(
        check_case(values + offsets), result, rtol=1e-10, atol=1e-12
    )

    print(f"Batch shape: {result.shape}")
    print(f"First five row means: {result.mean(axis=1)[:5]}")
    print(f"First five row variances: {result.var(axis=1)[:5]}")
    print("GPU and CPU results match!")
    print("Constant-row, single-feature, and row-offset checks passed!")


if __name__ == "__main__":
    main()
