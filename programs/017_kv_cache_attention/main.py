import cupy as cp
import numpy as np


class KVCache:
    """Preallocated float64 cache for single-head, one-token decoding."""

    def __init__(self, capacity, key_dim, value_dim):
        if any(not isinstance(n, int) or n <= 0
               for n in (capacity, key_dim, value_dim)):
            raise ValueError("Cache dimensions must be positive integers")
        self.keys = cp.full((capacity, key_dim), cp.nan, dtype=cp.float64)
        self.values = cp.full((capacity, value_dim), cp.nan, dtype=cp.float64)
        self.length = 0

    def reset(self):
        # Old storage is ignored until overwritten by subsequent steps.
        self.length = 0

    def step(self, query, key, value):
        if query.shape != self.keys.shape[1:] or key.shape != query.shape:
            raise ValueError("Query and key must match the cache key dimension")
        if value.shape != self.values.shape[1:]:
            raise ValueError("Value must match the cache value dimension")
        if any(x.dtype != cp.float64 for x in (query, key, value)):
            raise ValueError("This demonstration requires float64 inputs")
        if self.length == self.keys.shape[0]:
            raise ValueError("KV cache capacity exceeded")

        position = self.length
        self.keys[position] = key
        self.values[position] = value
        end = position + 1

        # Read only the initialized prefix, including the current token.
        scores = (self.keys[:end] @ query) / np.sqrt(query.size)
        weights = cp.exp(scores - cp.max(scores))
        weights /= cp.sum(weights)
        output = weights @ self.values[:end]
        self.length = end
        return output


def full_causal_reference(query, key, value):
    scores = (query @ key.T) / np.sqrt(query.shape[1])
    future = np.triu(np.ones(scores.shape, dtype=bool), k=1)
    scores = np.where(future, -np.inf, scores)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ value


def main():
    rng = np.random.default_rng(17)
    query = rng.standard_normal((48, 32))
    key = rng.standard_normal((48, 32))
    value = rng.standard_normal((48, 16))
    q_gpu, k_gpu, v_gpu = [cp.asarray(x) for x in (query, key, value)]
    cache = KVCache(capacity=48, key_dim=32, value_dim=16)
    outputs = []

    for i in range(len(query)):
        outputs.append(cache.step(q_gpu[i], k_gpu[i], v_gpu[i]))
        assert cache.length == i + 1
        np.testing.assert_array_equal(cp.asnumpy(cache.keys[:i + 1]), key[:i + 1])
        np.testing.assert_array_equal(cp.asnumpy(cache.values[:i + 1]), value[:i + 1])

    result = cp.asnumpy(cp.stack(outputs))
    reference = full_causal_reference(query, key, value)
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result[0], value[0], rtol=1e-10, atol=1e-12)

    try:
        cache.step(q_gpu[0], k_gpu[0], v_gpu[0])
    except ValueError as error:
        assert str(error) == "KV cache capacity exceeded"
    else:
        raise AssertionError("Expected a full-cache error")
    assert cache.length == 48

    # After reset, stale entries must not affect a new one-token sequence.
    cache.reset()
    assert cache.length == 0
    reset_output = cache.step(q_gpu[-1], k_gpu[-1], v_gpu[-1])
    np.testing.assert_allclose(cp.asnumpy(reset_output), value[-1])
    assert cache.length == 1

    print(f"Decoded output shape: {result.shape}")
    print(f"Allocated KV storage: {cache.keys.nbytes + cache.values.nbytes} bytes")
    print("Cached GPU decoding matches full NumPy causal attention!")
    print("Cache contents, capacity, first-token, and reset checks passed!")


if __name__ == "__main__":
    main()
