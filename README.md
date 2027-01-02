# CodeAnthology

I'm learning CUDA with the goal of mastering it for GPU engineering.

## GPU matrix multiplication

A Python program that multiplies two matrices on an NVIDIA GPU using CuPy and checks the result against NumPy.

With Python 3.11–3.12 and a compatible CUDA 12.x environment:

```text
python -m pip install -r requirements-cuda12.txt
python programs/001_gpu_matrix_multiplication/main.py
```

Requires an NVIDIA GPU and a compatible driver. GPU execution has not been verified yet.

## Day 2: GPU vector addition

A Python program that adds two arrays on the GPU using CuPy and checks the result against NumPy.

[View the program](programs/002_vector_addition/main.py).

```text
python programs/002_vector_addition/main.py
```

## Day 3: GPU SAXPY

A Python program that computes `alpha * x + y` on the GPU using CuPy and checks the result against NumPy.

[View the program](programs/003_saxpy/main.py).

```text
python programs/003_saxpy/main.py
```

## Day 4: GPU matrix transpose

A Python program that swaps a matrix's rows and columns on the GPU using CuPy and checks the result against NumPy.

[View the program](programs/004_matrix_transpose/main.py).

```text
python programs/004_matrix_transpose/main.py
```

## Day 5: GPU elementwise multiplication

A Python program that multiplies corresponding elements of two arrays on the GPU using CuPy and checks the result against NumPy.

[View the program](programs/005_elementwise_multiplication/main.py).

```text
python programs/005_elementwise_multiplication/main.py
```

## Day 6: GPU array clipping

A Python program that limits array values to a specified range on the GPU using CuPy and checks the result against NumPy.

[View the program](programs/006_array_clipping/main.py).

```text
python programs/006_array_clipping/main.py
```

## Day 7: GPU sum reduction

A Python program that sums an array on the GPU using CuPy and checks the result against NumPy, using double-precision accumulation.

[View the program](programs/007_sum_reduction/main.py).

```text
python programs/007_sum_reduction/main.py
```

## Day 8: GPU dot product

A Python program that multiplies corresponding vector elements and sums the products on the GPU using CuPy, then checks the result against NumPy.

[View the program](programs/008_dot_product/main.py).

```text
python programs/008_dot_product/main.py
```

## Day 8.5: GPU cosine similarity

A Python program that measures the directional similarity of two nonzero vectors using CuPy and checks the result against NumPy.

[View the program](programs/008_5_cosine_similarity/main.py).

```text
python programs/008_5_cosine_similarity/main.py
```

## Day 9: GPU vector normalization

A Python program that divides a vector by its L2 norm on the GPU using CuPy to give it unit length. It checks the result against NumPy, verifies unit length, and leaves zero vectors zero.

[View the program](programs/009_vector_normalization/main.py).

```text
python programs/009_vector_normalization/main.py
```

## Day 10: GPU softmax

A Python program that converts scores into probabilities using CuPy. It subtracts the maximum score before exponentiation to prevent overflow, compares against NumPy, and includes checks for large scores, equal scores, a single element, and a probability sum of 1. Inputs are nonempty, finite 1D floating-point arrays.

[View the program](programs/010_softmax/main.py).

```text
python programs/010_softmax/main.py
```

## Day 11: GPU row-wise softmax

A Python program that applies numerically stable softmax independently to each row of a matrix using CuPy. It introduces axis-based reductions and broadcasting with `keepdims`, compares against a NumPy reference, and checks row sums, invariance to row offsets, equal scores, and single-column inputs. Inputs are nonempty, finite 2D floating-point arrays.

[View the program](programs/011_row_softmax/main.py).

```text
python programs/011_row_softmax/main.py
```

## Day 12: GPU layer normalization

A Python program that normalizes each matrix row using its mean and population variance in CuPy, without affine scaling or bias. Epsilon prevents division by zero for constant rows. It compares against NumPy and includes checks for row means, expected variances, constant rows, single-feature inputs, and row-offset invariance. Inputs are nonempty, finite 2D floating-point arrays.

[View the program](programs/012_layer_normalization/main.py).

```text
python programs/012_layer_normalization/main.py
```

## Day 13: GPU RMS normalization

A Python program that divides each matrix row by the square root of its mean squared value plus epsilon using CuPy, with unit gain and no bias. Unlike layer normalization, it does not subtract the mean. It compares against NumPy and includes checks for expected RMS, zero rows, constant rows, known values, single-feature inputs, and sign symmetry. The demonstration uses finite float64 inputs of moderate magnitude to avoid overflow when squaring.

[View the program](programs/013_rms_normalization/main.py).

```text
python programs/013_rms_normalization/main.py
```

## Day 14: GPU scaled dot-product attention

A Python program that computes single-head attention as `softmax(Q @ K.T / sqrt(d)) @ V` using CuPy. It combines matrix multiplication, scaling, row-wise softmax, and weighted sums, compares against a NumPy reference, and includes checks for probability sums, zero-query uniform attention, and single-key inputs. The demonstration uses finite float64 inputs of moderate magnitude. It materializes the full score matrix and does not include masking, dropout, or multiple heads.

[View the program](programs/014_scaled_dot_product_attention/main.py).

```text
python programs/014_scaled_dot_product_attention/main.py
```

## Day 15: GPU causal attention

A Python program that adds an inclusive causal mask to single-head scaled dot-product attention using CuPy. Each query can attend only to its own position and earlier positions. It compares against a NumPy prefix reference and checks masked probabilities, row sums, isolation from future keys and values, prefix means for zero queries, and a single-token input. The demonstration uses finite float64 inputs of moderate magnitude with equal sequence lengths. It materializes the full score matrix and does not include dropout, multiple heads, or KV caching.

[View the program](programs/015_causal_attention/main.py).

```text
python programs/015_causal_attention/main.py
```

## Day 16: GPU multi-head causal attention

A Python program that splits preprojected query, key, and value matrices into heads, applies causal scaled dot-product attention using CuPy batched matrix multiplication, and concatenates the head outputs. It compares against a NumPy reference and includes checks for masked probabilities, row sums, future isolation, head independence, one head, and one token. The demonstration uses finite float64 inputs of moderate magnitude. It materializes full attention matrices and does not include learned Q/K/V or output projections, dropout, KV caching, or a batch dimension.

[View the program](programs/016_multi_head_attention/main.py).

```text
python programs/016_multi_head_attention/main.py
```

## Day 17: GPU attention with a KV cache

A Python program that decodes one token at a time using a preallocated CuPy key/value cache. Each step appends the current key and value and attends only to the initialized prefix. It compares all decoded outputs against full NumPy causal attention and includes checks for cache contents, capacity, first-token behavior, and reset isolation. The demonstration uses finite float64 inputs of moderate magnitude and single-head, preprojected Q/K/V. It does not include learned projections, multiple heads, batching, or performance benchmarks; no speedup is claimed.

[View the program](programs/017_kv_cache_attention/main.py).

```text
python programs/017_kv_cache_attention/main.py
```

## Day 18: GPU grouped-query attention

A Python program that shares key/value heads across groups of query heads using CuPy broadcasting and causal attention. It compares against a NumPy reference and includes checks for group mapping, masked probabilities, row sums, future isolation, one shared KV head, equal query/KV head counts, and one token. Inputs are preprojected arrays shaped `(heads, sequence, head_dim)` with query heads divisible by KV heads. The demonstration uses finite float64 inputs of moderate magnitude, avoids explicitly repeating K/V heads, and materializes full attention weights. It does not include learned projections, a batch dimension, KV caching, or performance benchmarks.

[View the program](programs/018_grouped_query_attention/main.py).

```text
python programs/018_grouped_query_attention/main.py
```

## Day 19: GPU rotary positional embeddings

A Python program that applies RoPE to adjacent feature pairs in query/key arrays using CuPy, with base 10000 and explicit absolute positions. It compares against a complex-number NumPy reference and includes checks for norm preservation, zero-position identity, inverse rotations, query/key dot-product invariance under a common position shift, and chunk offsets. Inputs are finite float64 arrays shaped `(heads, sequence, head_dim)` with even head dimensions and moderate position values. This program demonstrates the rotations only; it does not integrate an attention kernel, KV cache, or model-specific RoPE scaling.

[View the program](programs/019_rotary_positional_embeddings/main.py).

```text
python programs/019_rotary_positional_embeddings/main.py
```

## Day 20: GPU SwiGLU

A Python program that computes a bias-free SwiGLU feed-forward operation as `(SiLU(X @ W_gate) * (X @ W_up)) @ W_down` using CuPy. It uses a stable sigmoid calculation, compares against a NumPy tanh-based reference, and includes checks for zero inputs/projections, extreme SiLU inputs, chunk consistency, and one token. The demonstration uses finite float64 inputs and random weights of moderate magnitude. It does not include training, fused kernels, or performance benchmarks.

[View the program](programs/020_swiglu/main.py).

```text
python programs/020_swiglu/main.py
```

## Day 21: Fused SwiGLU CUDA kernel

A Python program that uses CuPy `ElementwiseKernel` and a CUDA C operation to compute `SiLU(gate) * up` in one elementwise kernel. It compares against NumPy and unfused CuPy expressions and includes checks for zero inputs, extreme gates, a known value, strided views, transposes, and an odd element count. Inputs are matching, finite float64 GPU arrays with moderate product magnitudes. This fuses only activation and gating on already projected inputs; matrix multiplications remain outside this program. CUDA compilation occurs on first use. No performance benchmark or speedup claim is included.

[View the program](programs/021_fused_swiglu/main.py).

```text
python programs/021_fused_swiglu/main.py
```

## Day 22: Fused residual and bias CUDA kernel

A Python program that computes `X + residual + bias` using a CuPy `RawKernel` written in CUDA C. It introduces explicit blocks, threads, flat indexing, column-bias broadcasting, and a bounds check for partial blocks. It compares against NumPy and includes checks for an odd element count, one element, strided/transposed inputs, zero bias, bias-only output, and known values. Inputs are finite float32 arrays with moderate magnitudes; the wrapper makes contiguous copies of views when needed. CUDA compilation occurs on first use. No performance benchmark or speedup claim is included.

[View the program](programs/022_fused_residual_bias/main.py).

```text
python programs/022_fused_residual_bias/main.py
```

## Day 23: Shared-memory CUDA row-sum reduction

A Python program that sums matrix rows with a CuPy `RawKernel`, assigning one block of 256 threads per row. Each thread accumulates a strided portion, then shared memory and `__syncthreads()` combine partial sums in a reduction tree. Input is finite float32; accumulation and output use float64. It compares against NumPy and includes checks around block-size boundaries, strided/transposed inputs, zeros, constants, known values, and cancellation. The wrapper copies views to contiguous storage when needed. CUDA compilation occurs on first use. This is an educational reduction with no performance benchmark or speedup claim.

[View the program](programs/023_shared_memory_row_sum/main.py).

```text
python programs/023_shared_memory_row_sum/main.py
```

## Day 24: Shared-memory CUDA row-max reduction

A Python program that finds each matrix row's maximum with a CuPy `RawKernel`, using one block of 256 threads per row, shared memory, and synchronized tree reduction. Threads initialize partial maxima to negative infinity so negative-only rows and idle threads are handled correctly. It compares exactly against NumPy and includes checks around block-size boundaries, maxima in the final column, strided/transposed inputs, constants, repeated maxima, and the lowest finite float32 value. Inputs must be nonempty, finite float32 matrices; NaN/infinity semantics are outside this demonstration. Views are copied to contiguous storage when needed. CUDA compilation occurs on first use. No performance benchmark or speedup claim is included.

[View the program](programs/024_shared_memory_row_max/main.py).

```text
python programs/024_shared_memory_row_max/main.py
```

## Automated tests

Every program, including Day 8.5, is automatically discovered by pytest.
New program folders are included without updating a test list.

CPU source checks run on every push and pull request with Python 3.11 and 3.12.
They compile all Python sources and check program coverage, numerical assertions,
and README links. They do **not** execute CuPy or verify CUDA numerical results.

```text
python -m pip install -r requirements-test.txt
python -m pytest -m "not gpu"
```

The real-GPU suite launches each program in a separate process with its existing
NumPy comparisons and edge-case assertions enabled. CUDA launches are synchronous,
each program has a 180-second timeout, and the test process synchronizes before
success. Additional tests exercise custom reduction widths, shape/dtype rejection,
and fused-kernel input preservation.

On a machine with an NVIDIA GPU, a compatible driver, and a CUDA 12 toolkit
(including the compiler/runtime libraries needed by CuPy):

```text
python -m pip install -r requirements-test.txt -r requirements-cuda12.txt
python -m pytest -m gpu --require-cuda
```

Without CUDA, normal GPU tests are explicitly skipped. With `--require-cuda`,
missing CuPy, a missing device, or CUDA initialization failure fails the suite
instead. No NumPy replacement for CuPy is used.

GitHub Actions also has an optional real-GPU job. It requires an already connected,
trusted Linux x64 GPU runner labeled `cuda`, with CUDA 12 installed. From the
Actions tab, select **Automated tests**, choose **Run workflow** on **main**, and
enable **run_gpu**. This job only runs by manual dispatch on main; pull requests
do not run code on that runner. No runner or cloud GPU is provisioned by this repo,
and no laptop is automatically registered or used. Without a matching runner,
the requested GPU job will queue rather than verify anything.

CPU and GPU jobs upload separate JUnit result artifacts. A green CPU job or a
skipped GPU job is not evidence that CUDA compilation or execution passed.
