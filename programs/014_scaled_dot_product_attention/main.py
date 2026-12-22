import cupy as cp
import numpy as np


def attention(query, key, value):
    """Single-head attention for nonempty, finite 2D floating-point arrays."""
    if any(x.ndim != 2 or 0 in x.shape for x in (query, key, value)):
        raise ValueError("Expected nonempty 2D matrices")
    if query.shape[1] != key.shape[1] or key.shape[0] != value.shape[0]:
        raise ValueError("Query/key features and key/value lengths must match")

    scores = (query @ key.T) / np.sqrt(query.shape[1])
    scores = scores - cp.max(scores, axis=1, keepdims=True)
    weights = cp.exp(scores)
    weights = weights / cp.sum(weights, axis=1, keepdims=True)
    return weights @ value, weights


def check_case(query, key, value):
    output_gpu, weights_gpu = attention(
        cp.asarray(query), cp.asarray(key), cp.asarray(value)
    )
    output = cp.asnumpy(output_gpu)
    weights = cp.asnumpy(weights_gpu)

    # Build the CPU reference one query at a time.
    reference = []
    for row in query:
        scores = np.array([np.dot(row, k) for k in key]) / np.sqrt(row.size)
        probabilities = np.exp(scores - scores.max())
        probabilities /= probabilities.sum()
        reference.append(np.sum(probabilities[:, None] * value, axis=0))

    np.testing.assert_allclose(
        output, np.stack(reference), rtol=1e-10, atol=1e-12
    )
    assert output.shape == (query.shape[0], value.shape[1])
    assert weights.shape == (query.shape[0], key.shape[0])
    assert np.all(np.isfinite(output))
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-10)
    return output, weights


def main():
    rng = np.random.default_rng(14)
    query = rng.standard_normal((64, 32))
    key = rng.standard_normal((96, 32))
    value = rng.standard_normal((96, 16))
    output, weights = check_case(query, key, value)

    # Zero queries assign equal weight to every value.
    uniform_output, uniform_weights = check_case(np.zeros((3, 32)), key, value)
    np.testing.assert_allclose(uniform_weights, np.full((3, 96), 1.0 / 96))
    np.testing.assert_allclose(
        uniform_output, np.tile(value.mean(axis=0), (3, 1)),
        rtol=1e-10, atol=1e-12,
    )

    # With one key, every query must return that key's value.
    single_output, _ = check_case(query, key[:1], value[:1])
    np.testing.assert_allclose(
        single_output, np.repeat(value[:1], len(query), axis=0)
    )

    print(f"Query/key/value shapes: {query.shape}, {key.shape}, {value.shape}")
    print(f"Output shape: {output.shape}")
    print(f"First query's first five output values: {output[0, :5]}")
    print(f"First five attention row sums: {weights.sum(axis=1)[:5]}")
    print("GPU and CPU results match!")
    print("Uniform-attention and single-key checks passed!")


if __name__ == "__main__":
    main()
