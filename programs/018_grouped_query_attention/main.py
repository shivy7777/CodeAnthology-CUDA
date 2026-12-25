import cupy as cp
import numpy as np


def grouped_query_attention(query, key, value):
    """Causal attention for preprojected (heads, sequence, head_dim) arrays."""
    if any(x.ndim != 3 or 0 in x.shape for x in (query, key, value)):
        raise ValueError("Expected nonempty 3D arrays")
    query_heads, length, head_dim = query.shape
    kv_heads = key.shape[0]
    if key.shape != value.shape or key.shape[1:] != (length, head_dim):
        raise ValueError("K/V shapes and Q/K/V sequence and feature sizes must match")
    if query_heads % kv_heads:
        raise ValueError("Query head count must be divisible by KV head count")

    group_size = query_heads // kv_heads
    grouped_query = query.reshape(kv_heads, group_size, length, head_dim)
    # Broadcast shared K/V heads over their query groups without cp.repeat.
    scores = (grouped_query @ key[:, None].transpose(0, 1, 3, 2))
    scores /= np.sqrt(head_dim)
    allowed = cp.arange(length)[:, None] >= cp.arange(length)[None, :]
    scores = cp.where(allowed[None, None], scores, -cp.inf)
    scores -= cp.max(scores, axis=-1, keepdims=True)
    weights = cp.exp(scores)
    weights /= cp.sum(weights, axis=-1, keepdims=True)
    output = weights @ value[:, None]
    return (
        output.reshape(query_heads, length, head_dim),
        weights.reshape(query_heads, length, length),
    )


def check_case(query, key, value):
    output_gpu, weights_gpu = grouped_query_attention(
        cp.asarray(query), cp.asarray(key), cp.asarray(value)
    )
    output, weights = cp.asnumpy(output_gpu), cp.asnumpy(weights_gpu)
    query_heads, length, head_dim = query.shape
    group_size = query_heads // key.shape[0]
    reference = np.empty_like(query)

    # Independent CPU reference maps each query head to its shared KV head.
    for head in range(query_heads):
        kv_head = head // group_size
        for position in range(length):
            scores = key[kv_head, :position + 1] @ query[head, position]
            scores /= np.sqrt(head_dim)
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            reference[head, position] = (
                probabilities @ value[kv_head, :position + 1]
            )

    np.testing.assert_allclose(output, reference, rtol=1e-10, atol=1e-12)
    assert output.shape == query.shape
    assert weights.shape == (query_heads, length, length)
    assert np.all(np.isfinite(output)) and np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1e-10)
    np.testing.assert_array_equal(np.triu(weights, k=1), np.zeros_like(weights))
    return output


def main():
    rng = np.random.default_rng(18)
    query = rng.standard_normal((8, 32, 16))
    key = rng.standard_normal((2, 32, 16))
    value = rng.standard_normal((2, 32, 16))
    output = check_case(query, key, value)

    # Change future K/V positions; earlier query outputs must stay unchanged.
    changed_key, changed_value = key.copy(), value.copy()
    changed_key[:, 16:] += 10.0
    changed_value[:, 16:] -= 10.0
    changed = check_case(query, changed_key, changed_value)
    np.testing.assert_allclose(
        changed[:, :16], output[:, :16], rtol=1e-10, atol=1e-12
    )

    # Distinct constant values expose incorrect query-to-KV group mapping.
    constants = np.empty_like(value)
    constants[0] = 3.0
    constants[1] = -7.0
    mapped = check_case(np.zeros_like(query), key, constants)
    np.testing.assert_allclose(mapped[:4], 3.0, atol=1e-12)
    np.testing.assert_allclose(mapped[4:], -7.0, atol=1e-12)

    check_case(query, key[:1], value[:1])  # Multi-query: one shared KV head.
    check_case(query[:2], key, value)  # One query per KV head.
    check_case(query[:, :1], key[:, :1], value[:, :1])

    print(f"Q shape: {query.shape}; K/V shape: {key.shape}")
    print(f"Output shape: {output.shape}")
    print("GPU and CPU results match!")
    print("Group mapping, future isolation, and head/token boundary checks passed!")


if __name__ == "__main__":
    main()
