import cupy as cp
import numpy as np


def multi_head_attention(query, key, value, num_heads):
    """Causal attention over preprojected (sequence, model_dim) Q/K/V."""
    if any(x.ndim != 2 or 0 in x.shape for x in (query, key, value)):
        raise ValueError("Expected nonempty 2D matrices")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("Query, key, and value shapes must match")
    if not isinstance(num_heads, int) or num_heads <= 0:
        raise ValueError("num_heads must be a positive integer")
    length, model_dim = query.shape
    if model_dim % num_heads:
        raise ValueError("model_dim must be divisible by num_heads")
    head_dim = model_dim // num_heads

    def split_heads(matrix):
        return matrix.reshape(length, num_heads, head_dim).transpose(1, 0, 2)

    q, k, v = (split_heads(x) for x in (query, key, value))
    scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(head_dim)
    allowed = cp.arange(length)[:, None] >= cp.arange(length)[None, :]
    scores = cp.where(allowed[None, :, :], scores, -cp.inf)
    scores -= cp.max(scores, axis=-1, keepdims=True)
    weights = cp.exp(scores)
    weights /= cp.sum(weights, axis=-1, keepdims=True)

    per_head = weights @ v
    output = per_head.transpose(1, 0, 2).reshape(length, model_dim)
    return output, weights


def check_case(query, key, value, num_heads):
    gpu_output, gpu_weights = multi_head_attention(
        cp.asarray(query), cp.asarray(key), cp.asarray(value), num_heads
    )
    output, weights = cp.asnumpy(gpu_output), cp.asnumpy(gpu_weights)
    reference = np.empty_like(query)
    head_dim = query.shape[1] // num_heads

    # CPU reference uses feature slices and allowed prefixes directly.
    for head in range(num_heads):
        columns = slice(head * head_dim, (head + 1) * head_dim)
        for i in range(len(query)):
            scores = key[:i + 1, columns] @ query[i, columns]
            scores /= np.sqrt(head_dim)
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            reference[i, columns] = probabilities @ value[:i + 1, columns]

    np.testing.assert_allclose(output, reference, rtol=1e-10, atol=1e-12)
    assert output.shape == query.shape
    assert weights.shape == (num_heads, len(query), len(query))
    assert np.all(np.isfinite(output)) and np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1e-10)
    np.testing.assert_array_equal(np.triu(weights, k=1), np.zeros_like(weights))
    np.testing.assert_allclose(output[0], value[0], rtol=1e-10, atol=1e-12)
    return output, weights


def main():
    rng = np.random.default_rng(16)
    query, key, value = [rng.standard_normal((48, 64)) for _ in range(3)]
    output, weights = check_case(query, key, value, num_heads=4)

    # Future keys and values cannot influence earlier outputs in any head.
    changed_key, changed_value = key.copy(), value.copy()
    changed_key[24:] = rng.standard_normal((24, 64)) * 10.0
    changed_value[24:] = rng.standard_normal((24, 64)) * 10.0
    changed_output, _ = check_case(query, changed_key, changed_value, 4)
    np.testing.assert_allclose(
        changed_output[:24], output[:24], rtol=1e-10, atol=1e-12
    )

    # Heads are independent before any output projection.
    changed_value = value.copy()
    changed_value[:, :16] += 5.0
    changed_output, _ = check_case(query, key, changed_value, 4)
    np.testing.assert_allclose(
        changed_output[:, :16], output[:, :16] + 5.0, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        changed_output[:, 16:], output[:, 16:], rtol=1e-10, atol=1e-12
    )
    check_case(query, key, value, num_heads=1)
    check_case(query[:1], key[:1], value[:1], num_heads=4)

    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape (heads, queries, keys): {weights.shape}")
    print("GPU and CPU results match!")
    print("Causal mask, future isolation, head isolation, and boundary checks passed!")


if __name__ == "__main__":
    main()
