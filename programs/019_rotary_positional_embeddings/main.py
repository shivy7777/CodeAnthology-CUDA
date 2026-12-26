import cupy as cp
import numpy as np


def apply_rope(values, positions):
    """Rotate adjacent feature pairs in (heads, sequence, head_dim) arrays."""
    if values.ndim != 3 or 0 in values.shape or values.shape[-1] % 2:
        raise ValueError("Expected a nonempty 3D array with even head_dim")
    if positions.ndim != 1 or positions.shape[0] != values.shape[1]:
        raise ValueError("Expected one position per sequence element")
    if values.dtype != cp.float64 or positions.dtype != cp.float64:
        raise ValueError("This demonstration requires float64 inputs")

    head_dim = values.shape[-1]
    inverse_frequencies = 10000.0 ** (
        -cp.arange(0, head_dim, 2, dtype=cp.float64) / head_dim
    )
    angles = positions[:, None] * inverse_frequencies[None, :]
    cosine, sine = cp.cos(angles)[None], cp.sin(angles)[None]
    even, odd = values[..., 0::2], values[..., 1::2]
    rotated = cp.empty_like(values)
    rotated[..., 0::2] = even * cosine - odd * sine
    rotated[..., 1::2] = even * sine + odd * cosine
    return rotated


def check_case(values, positions):
    result = cp.asnumpy(apply_rope(cp.asarray(values), cp.asarray(positions)))

    # Independent CPU reference treats each adjacent pair as a complex value.
    pairs = values[..., 0::2] + 1j * values[..., 1::2]
    frequencies = np.array([
        10000.0 ** (-2 * i / values.shape[-1])
        for i in range(values.shape[-1] // 2)
    ])
    reference_pairs = pairs * np.exp(1j * positions[:, None] * frequencies)
    reference = np.empty_like(values)
    reference[..., 0::2] = reference_pairs.real
    reference[..., 1::2] = reference_pairs.imag
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(result, axis=-1),
        np.linalg.norm(values, axis=-1), rtol=1e-10, atol=1e-12,
    )
    assert result.shape == values.shape and np.all(np.isfinite(result))
    return result


def main():
    rng = np.random.default_rng(19)
    query = rng.standard_normal((4, 32, 16))
    key = rng.standard_normal((4, 32, 16))
    positions = np.arange(32, dtype=np.float64)
    rotated_query = check_case(query, positions)
    rotated_key = check_case(key, positions)

    np.testing.assert_array_equal(
        check_case(query, np.zeros_like(positions)), query
    )
    np.testing.assert_allclose(
        check_case(rotated_query, -positions), query,
        rtol=1e-10, atol=1e-12,
    )

    # A common position shift preserves all query-key dot products.
    shifted_query = check_case(query, positions + 7.0)
    shifted_key = check_case(key, positions + 7.0)
    np.testing.assert_allclose(
        shifted_query @ shifted_key.transpose(0, 2, 1),
        rotated_query @ rotated_key.transpose(0, 2, 1),
        rtol=1e-10, atol=1e-12,
    )

    # Chunked decoding must retain absolute positions rather than restart at 0.
    np.testing.assert_allclose(
        check_case(query[:, 16:], positions[16:]), rotated_query[:, 16:],
        rtol=1e-10, atol=1e-12,
    )
    check_case(query[:1, :1, :2], positions[:1])

    print(f"Rotated query shape: {rotated_query.shape}")
    print("GPU and complex NumPy reference results match!")
    print("Norm, zero-position, inverse, relative-position, and chunk checks passed!")


if __name__ == "__main__":
    main()
