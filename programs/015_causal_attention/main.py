import cupy as cp
import numpy as np


def causal_attention(query, key, value):
    """Single-head attention with an inclusive causal mask and equal lengths."""
    if any(x.ndim != 2 or 0 in x.shape for x in (query, key, value)):
        raise ValueError("Expected nonempty 2D matrices")
    if not (query.shape[0] == key.shape[0] == value.shape[0]):
        raise ValueError("Query, key, and value sequence lengths must match")
    if query.shape[1] != key.shape[1]:
        raise ValueError("Query and key feature dimensions must match")

    length = query.shape[0]
    scores = (query @ key.T) / np.sqrt(query.shape[1])
    # Position i may attend to positions 0 through i, including itself.
    allowed = cp.arange(length)[:, None] >= cp.arange(length)[None, :]
    scores = cp.where(allowed, scores, -cp.inf)
    scores -= cp.max(scores, axis=1, keepdims=True)
    weights = cp.exp(scores)
    weights /= cp.sum(weights, axis=1, keepdims=True)
    return weights @ value, weights


def check_case(query, key, value):
    output_gpu, weights_gpu = causal_attention(
        cp.asarray(query), cp.asarray(key), cp.asarray(value)
    )
    output = cp.asnumpy(output_gpu)
    weights = cp.asnumpy(weights_gpu)

    # The CPU reference only sees each query's allowed prefix.
    reference = []
    for i, row in enumerate(query):
        scores = (key[:i + 1] @ row) / np.sqrt(row.size)
        probabilities = np.exp(scores - scores.max())
        probabilities /= probabilities.sum()
        reference.append(probabilities @ value[:i + 1])

    np.testing.assert_allclose(
        output, np.stack(reference), rtol=1e-10, atol=1e-12
    )
    assert output.shape == (len(query), value.shape[1])
    assert weights.shape == (len(query), len(query))
    assert np.all(np.isfinite(output))
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-10)
    np.testing.assert_array_equal(np.triu(weights, k=1), np.zeros_like(weights))
    np.testing.assert_allclose(output[0], value[0], rtol=1e-10, atol=1e-12)
    return output, weights


def main():
    rng = np.random.default_rng(15)
    query = rng.standard_normal((64, 32))
    key = rng.standard_normal((64, 32))
    value = rng.standard_normal((64, 16))
    output, weights = check_case(query, key, value)

    # Changing future keys and values must not affect earlier outputs.
    changed_key = key.copy()
    changed_value = value.copy()
    changed_key[32:] = rng.standard_normal((32, 32)) * 10.0
    changed_value[32:] = rng.standard_normal((32, 16)) * 10.0
    changed_output, _ = check_case(query, changed_key, changed_value)
    np.testing.assert_allclose(
        changed_output[:32], output[:32], rtol=1e-10, atol=1e-12
    )

    # Zero queries yield the mean of the allowed values at each position.
    uniform_output, _ = check_case(np.zeros_like(query), key, value)
    prefix_means = np.cumsum(value, axis=0) / np.arange(1, 65)[:, None]
    np.testing.assert_allclose(
        uniform_output, prefix_means, rtol=1e-10, atol=1e-12
    )
    check_case(query[:1], key[:1], value[:1])

    print(f"Output shape: {output.shape}")
    print(f"First five attention row sums: {weights.sum(axis=1)[:5]}")
    print("GPU and CPU results match!")
    print("Causal mask, future isolation, prefix means, and single-token checks passed!")


if __name__ == "__main__":
    main()
