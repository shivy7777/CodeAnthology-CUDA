import cupy as cp
import numpy as np


def rms_norm(values, eps=1e-5):
    """Normalize rows by root mean square, using unit gain and no bias."""
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("Expected a nonempty 2D matrix")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    # Unlike layer normalization, RMS normalization does not subtract the mean.
    mean_square = cp.mean(values * values, axis=1, keepdims=True)
    return values / cp.sqrt(mean_square + eps)


def check_case(values, eps=1e-5):
    result = cp.asnumpy(rms_norm(cp.asarray(values), eps))
    reference = np.stack([
        row / np.sqrt(np.dot(row, row) / row.size + eps)
        for row in values
    ])
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-12)
    assert result.shape == values.shape
    assert np.all(np.isfinite(result))

    # Epsilon makes the squared output RMS slightly below 1.
    mean_square = np.mean(values * values, axis=1)
    np.testing.assert_allclose(
        np.mean(result * result, axis=1),
        mean_square / (mean_square + eps),
        rtol=1e-10,
        atol=1e-12,
    )
    return result


def main():
    rng = np.random.default_rng(13)
    values = rng.standard_normal((512, 1024))
    result = check_case(values)

    zero = check_case(np.zeros((3, 8)))
    np.testing.assert_array_equal(zero, np.zeros((3, 8)))

    constant = check_case(np.full((2, 4), 7.0))
    np.testing.assert_allclose(
        constant, np.full((2, 4), 7.0 / np.sqrt(49.0 + 1e-5))
    )

    known = check_case(np.array([[3.0, 4.0]]))
    np.testing.assert_allclose(
        known, np.array([[3.0, 4.0]]) / np.sqrt(12.5 + 1e-5)
    )
    check_case(np.array([[3.0], [-4.0]]))
    np.testing.assert_allclose(
        check_case(-values), -result, rtol=1e-10, atol=1e-12
    )

    print(f"Batch shape: {result.shape}")
    print(f"First five row RMS values: {np.sqrt(np.mean(result * result, axis=1))[:5]}")
    print("GPU and CPU results match!")
    print("Zero, constant, known-value, single-feature, and sign checks passed!")


if __name__ == "__main__":
    main()
