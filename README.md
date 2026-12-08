# anofox-ggml-adapter

ONNX inference graphs on [ggml](https://github.com/ggml-org/ggml): the engine that runs the models of the anofox DuckDB extensions
([anofox-tabfm](https://github.com/DataZooDE/anofox-tabfm): tabular foundation models, [anofox-decide](https://github.com/DataZooDE/anofox-decide):
decision models). It reads an ONNX graph with a small wire-format reader (no libonnx, no protobuf), evaluates everything that is known before
the data arrives on the host (shapes, constants), lowers the rest to a ggml graph and runs it on the CPU, or on a CUDA, HIP or other ggml GPU
device. Weights stay in the caller's buffers (or are uploaded once to a device); compiled graphs are cached per input-shape signature.

No ONNX Runtime is linked. ONNX Runtime is only the oracle of the per-op goldens (`tools/ggml_parity/gen_op_goldens.py`).

## Layout

| Path | What |
|---|---|
| `include/anofox_ggml_adapter/` | the API: `ggml_lower.hpp` (`GgmlExecutor`, `GgmlRunGraph`), `onnx_reader.hpp`, `shape_eval.hpp`, `ggml_ops.hpp` (the op table), `ggml_engine.hpp` (`GgmlRefusal`), `cpu_support.hpp` |
| `src/` | the engine |
| `cmake/anofox_ggml_adapter.cmake` | how a consumer builds it: the sources, `vendor/ggml` as static archives with hidden visibility, the `anofox_ggml` link target |
| `vendor/ggml` | ggml, a git submodule |
| `test/` | Catch2 tests and the per-op goldens (`test/fixtures/ggml_ops`) |
| `tools/ggml_parity/` | the golden generator (ONNX Runtime as oracle) and a standalone driver for real-weight graphs |

## Use it

```cmake
include(vendor/anofox-ggml-adapter/cmake/anofox_ggml_adapter.cmake)
list(APPEND MY_SOURCES ${ANOFOX_GGML_ADAPTER_SOURCES})
add_dependencies(my_target ggml)
target_link_libraries(my_target anofox_ggml)
```

```cpp
#include "anofox_ggml_adapter/ggml_lower.hpp"
using namespace anofox::ggml_adapter;

auto graph = ::anofox::onnxread::ParseModelFile("model.onnx");
GgmlExecutorConfig config;
config.threads = 8;
config.weights = my_weight_lookup;            // name, dims -> ExternalWeight{data, count, onnx_type}; the buffers must outlive the executor
GgmlExecutor executor(graph, config);
HostTensors outputs = executor.Run({{"x", {{1, 4}, {0.f, 1.f, 2.f, 3.f}}}}, GgmlRunOptions{});
```

For bounded CPU parallelism, `executor.Fork(threads)` returns an independent executor
sharing the original's preloaded immutable packed/upcast weights. Each sibling owns
its threadpool, shape cache and activation arena; the host must budget the sum of
threads of concurrently running siblings. Packed storage survives destruction of
the original executor. The graph and caller-backed f32 weights must still outlive
every sibling. Forking device executors is rejected.

Data inputs such as token IDs and attention masks should use `HostTensors` (exactly
representable integers as floats), which rebinds buffers on each run and caches by
shape. `GgmlRunOptions::int_inputs` is for constants that steer shape evaluation;
its values participate in the cache key. Do not remove those values from the key.

## Quantized weights (q8_0)

The default is `WeightType::F32`: existing callers keep the same float32 execution and outputs. To quantize compatible weights once
at load on the **plain CPU executor**:

```cpp
GgmlExecutorConfig config;
config.weight_type = WeightType::Q8_0;
config.weights = my_weight_lookup; // optional for inline ONNX initializers; fp32, fp16 or bf16 external bytes
GgmlExecutor executor(graph, config);
executor.PreloadWeights();        // optional: otherwise conversion happens on first use
HostTensors result = executor.Run(inputs, {});
size_t weight_bytes = executor.ResidentWeightBytes();
```

The one-shot API also accepts `GgmlRunOptions::weight_type`. A reusable executor uses its own configuration. CUDA, ROCm, MLX and
`cpu-sched` do not support this mode; requesting q8_0 on a device executor throws a clear runtime error. The plugin ABI is unchanged.

Only 2-D float weights used exclusively as MatMul/Gemm's right operand or as an axis-0 Gather table qualify. The **execution row**
must contain a multiple of 32 values. MatMul and Gemm with `transB=0` transpose the matrix before packing, so this is their reduction
dimension K, not the last dimension of the original ONNX B. Gemm with `transB=1` and Gather retain ONNX row order. Every consumer must
agree on the layout. Gather currently qualifies when its indices are a graph input or an inline integer initializer.

Biases, LayerNorm parameters, 1-D weights, incompatible dimensions, graph input/output initializers, and weights also consumed by
other operations stay f32. This includes explicit ONNX Transpose/Reshape consumers and Gather with computed indices. These conservative
fallbacks avoid passing q8 blocks to float kernels. MatMul supports batched activations, both Gemm transpose forms keep alpha/beta/bias,
and quantized projections continue to feed the ordinary fused attention and exact-GELU paths. Quantized initializers cannot be selected
as raw outputs with `GgmlRunOptions::outputs`.

Packed files can be injected without quantizing again, independently of the executor's `weight_type`:

```cpp
ExternalWeight weight;
weight.count = rows * columns;      // logical ONNX element count
weight.weight_type = WeightType::Q8_0;
weight.bytes = mapped_bytes;
weight.byte_size = mapped_size;     // exactly count / 32 * 34
weight.transposed = true;           // MatMul B or Gemm(transB=0); false for Gather / Gemm(transB=1)
// Return weight from the WeightLookup for this external initializer.
```

The layout is exactly ggml's `block_q8_0`: each block stores a native-endian IEEE fp16 scale, then 32 signed int8 values, without padding
(34 bytes). Rows cannot split blocks. The executor checks the byte count, logical element count, consumer compatibility and transpose
flag, then copies the bytes once. Prepared weights survive graph-cache eviction and `Trim()`. `ResidentWeightBytes()` counts each
materialized/preloaded weight once, using its actual format; it excludes allocator padding, activations and the caller's original buffers
for converted weights. `UploadedBytes()` retains its device-transfer meaning and remains zero on the plain CPU.

For offline files, `QuantizeQ8_0(const float *data, size_t rows, size_t columns)` returns packed bytes for a row-major matrix. Transpose B
first when required above. The NumPy reference provides the same rounding, including halfway values (away from zero):

```bash
uv run tools/q8_0.py weight.npy weight.q8 --transpose  # MatMul / Gemm(transB=0)
uv run tools/q8_0.py embedding.npy embedding.q8       # Gather / Gemm(transB=1)
uv run tools/q8_0.py --check-golden                   # fixed Python/C++ byte-parity fixture
```

Python writes little-endian files (the supported CPU platforms are little-endian). Neither helper writes a container header; retain the
logical shape and transpose flag alongside safetensors metadata. Non-finite weights or unrepresentable scales/reciprocals are refused.
Quantization at load uses bounded float chunks instead of retaining a second full float checkpoint. Inline quantized initializers also
remain unknown to the host shape pass, preventing full float copies or constant folding of their original values.

Q8_0 is lossy. Each block rounds with error at most its maximum absolute value divided by 254, plus fp16 scale rounding; ggml's CPU
matmul also quantizes the activations for its integer dot product. The deterministic tests hold relative L2 error below 0.8% per op and
1.5% for a small encoder, with peak-normalized maximum error bounds of 1.6% and 3%, respectively. Observed relative L2 errors on the
AVX2 CPU are 0.72% for MatMul/Gemm(transB=0), 0.54% for Gemm(transB=1), 0.51% for Gather, and 0.90% for the encoder. Elementwise relative
error is not bounded near zero/cancellation. These tests do not establish full-model NER accuracy or speed; validate both on the target models.

Quantized tensors occupy `34 / (32 * 4) = 0.265625` of their f32 bytes (73.44% less). Quantizing at load reduces the executor's weight
storage, not the original download or file size; publish packed files for those savings. Source buffers and activations still affect process
RAM. A 709 MB f32 checkpoint becomes about 188 MB even if every tensor qualifies, so q8_0 alone does not establish a footprint below a
178 MB OpenVINO model.

## Gather tables (q6_K)

Q6_K is a CPU-only option for 2-D embedding tables used **exclusively** by supported axis-0 Gather nodes. Indices must be graph inputs
or inline integer constants, as with q8_0. Each row must contain a multiple of 256 values; an explicit q6_K request for a qualifying table
with any other row length is refused. MatMul/Gemm weights cannot use q6_K.

To quantize Gather tables at load while retaining q8_0 projections:

```cpp
GgmlExecutorConfig config;
config.weight_type = WeightType::Q8_0;
config.gather_weight_type = WeightType::Q6_K;
config.weights = my_weight_lookup;
GgmlExecutor executor(graph, config);
executor.PreloadWeights();
```

`GgmlRunOptions` has the same optional `gather_weight_type` field for one-shot execution. Unset means inherit `weight_type`, preserving
both existing f32 and q8_0 behavior. Explicit `F32` keeps Gather tables unquantized. `Q6_K` is accepted only in `gather_weight_type`, not
in the general `weight_type` setting. A table shared with MatMul/Gemm stays f32 when the requested formats differ; other unsafe consumers
and computed indices also retain f32 during automatic conversion. Pre-packed q6_K injection refuses these uses.

The override applies to **all eligible Gather tables**. To store only the word-embedding table in q6_K, return a packed `ExternalWeight`
for that initializer and retain the other weights' formats:

```cpp
ExternalWeight word_embeddings;
word_embeddings.weight_type = WeightType::Q6_K;
word_embeddings.count = vocabulary_size * hidden_size;
word_embeddings.bytes = mapped_q6_bytes;
word_embeddings.byte_size = word_embeddings.count / 256 * 210;
word_embeddings.transposed = false;
```

Packed tags take precedence over the executor's conversion settings. The executor checks consumers, dimensions, byte count and layout,
then copies packed bytes once. Q6_K must remain in ONNX row order. Its ggml `block_q6_K` is exactly 210 bytes: 128 bytes of low four bits,
64 bytes of high two bits, 16 signed int8 group scales, and a native-endian fp16 super-block scale. The header documents the bit packing.
`ResidentWeightBytes()` counts **210/256 = 0.8203125 bytes per value**, or **20.5078125% of f32** (about 22.8% smaller than q8_0 for that table).
Cached graphs share this storage; `Trim()` preserves it. Device/plugin executors refuse q6_K.

`QuantizeQ6_K(const float *data, size_t rows, size_t columns)` uses ggml's unweighted reference quantizer. It accepts fp32 ONNX rows and
returns native-endian blocks. Automatic conversion also accepts fp16/bf16 sources. The NumPy implementation mirrors ggml's weighted scale
search, float32 accumulation order, nearest-even rounding and bit packing; it is a correctness reference, so use C++ for full checkpoints.
Both helpers reject non-finite inputs and magnitudes above 1e5 to keep the reference's weighted-search intermediates finite.

```bash
uv run tools/q6_k.py word_embeddings.npy word_embeddings.q6
uv run tools/q6_k.py --check-golden
```

Python writes little-endian blocks without a container header. The fixed 4,096-value golden includes random values, zero blocks, signs,
rounding boundaries, differing group scales and half-scale underflow, and Catch checks every byte against ggml and the C++ helper.

For deterministic normal-weight tables with widths 256, 512 and 768, measured relative L2 errors are 1.84%, 1.76% and 1.79%; the largest
absolute error is 0.06061 and the largest error normalized by the reference peak is 1.53%. Tests allow 3% relative L2 and 2% peak-relative
maximum: signed 6-bit levels contribute roughly a group maximum divided by 64 in rounding error, plus group/block scale quantization.
Elementwise relative error can reach 100% near zero. Packed injection and conversion at load are bit-identical. These tensor checks do not
replace full-model label-agreement or download-size gates on the published artifacts.

## Rules

- **A new ONNX op or attribute form** needs a golden first (`tools/ggml_parity/gen_op_goldens.py`, ONNX Runtime is the oracle;
  regenerate with `uv run tools/ggml_parity/gen_op_goldens.py`, compare with `check_goldens.py`), then the lowering in `src/ggml_lower.cpp` and its row in `ggml_ops.hpp`.
  `GgmlRefusal` names any op the engine lacks. Never compare a golden with a loose tolerance to make it pass: exact ops are bit-exact.
- The adapter knows nothing about its hosts: error texts take the host's advice (`GgmlExecutorConfig::out_of_memory_remedy`, the
  `remedy` of `GgmlRefusal`).

## Build and test

```bash
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ./build/adapter_tests
```

## History

Extracted from anofox-tabfm (`src/tabfm_ggml_lower.cpp` and friends) at commit dd2b4f6 (release v2026.11.23); see its
`docs/GGML_PLAN.md` for how the engine was built and verified op by op against ONNX Runtime.

## License

MIT. ggml is MIT (`vendor/ggml/LICENSE`).
