#pragma once

//===----------------------------------------------------------------------===//
// ggml_lower.hpp — lower an ONNX graph to ONE ggml graph for a concrete input shape and run it
// (docs/GGML_PLAN.md, P3). The shape pass (shape_eval.hpp) supplies every tensor's shape and the folded
// integer constants; the lowering emits ggml ops for the float tensors only.
//
// P3 grows this op by op against ORT goldens (tools/ggml_parity/gen_op_goldens.py). A graph that needs an op or a
// layout the lowering lacks is refused by name, never run wrongly.
//===----------------------------------------------------------------------===//

#include "anofox_ggml_adapter/onnx_reader.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace anofox {
namespace ggml_adapter {

//! A float32 tensor on the host (row-major, ONNX layout).
struct HostTensor {
	std::vector<int64_t> shape;
	std::vector<float> data;
};

using HostTensors = std::map<std::string, HostTensor>;

//! Resident weight format. Quantized formats are opt-in and plain CPU only; Q6_K is restricted to Gather tables.
enum class WeightType { F32, Q8_0, Q6_K };

//! Pack a nonempty fp32 row-major matrix into ggml q8_0 blocks (native endian, 34 bytes per 32 values). columns must be divisible
//! by 32. Uses ggml's deterministic reference rounding (ties away from zero); rejects non-finite values/scales/reciprocals and bad
//! dimensions. Transpose MatMul B / Gemm(transB=0) before calling; this helper does not transpose or write a file header.
std::vector<uint8_t> QuantizeQ8_0(const float *data, size_t rows, size_t columns);

//! Pack ONNX row-major Gather rows using ggml's q6_K reference quantizer (native endian, 210 bytes per 256 values).
//! columns must be divisible by 256. Rejects invalid dimensions, non-finite values and abs(value)>1e5 (the reference's weighted
//! scale search can overflow on extreme inputs). Does not transpose or write a file header.
std::vector<uint8_t> QuantizeQ6_K(const float *data, size_t rows, size_t columns);

//! A weight kept outside the ONNX file: `count` is its logical element count, checked against the initializer's shape.
struct ExternalWeight {
	const float *data = nullptr; // `count` elements of the type below (reinterpreted: for 10 and 16 these are 2-byte values, not floats)
	size_t count = 0;
	int onnx_type = 1;           // ONNX element type at data: 1 float32, 10 float16, 16 bfloat16; CPU upcasts 16-bit when quantization is enabled
	//! Pre-quantized injection is independent of the executor's format settings. For Q8_0/Q6_K, data/onnx_type are ignored; count is still
	//! the logical element count. Q8_0 bytes holds exactly byte_size=count/32*34 bytes, copied once into executor-owned storage.
	//! Each consecutive block of 32 values is ggml block_q8_0: a native-endian IEEE fp16 scale followed by 32 signed int8 values,
	//! without padding (34 bytes). Each row's inner dimension must be divisible by 32. The source may be unaligned/memory-mapped.
	//! Gather(axis=0) and Gemm(transB=1) use ONNX row-major blocks (transposed=false). MatMul's right operand and Gemm(transB=0)
	//! use blocks of the TRANSPOSED ONNX matrix (transposed=true). All consumers must agree on this layout and support q8_0.
	//! Q6_K is accepted only for tables whose consumers are all supported axis-0 Gather nodes (graph-input or constant indices).
	//! transposed must be false, row length a multiple of 256, byte_size=count/256*210. Each block_q6_K is 128 uint8 low-bit bytes,
	//! 64 uint8 high-bit bytes, 16 int8 group scales, then a native-endian IEEE fp16 super-block scale, without padding. Each half
	//! block packs four groups of 32 levels L in [0,63]: ql[l]=L[l]&15 | (L[l+64]&15)<<4, ql[l+32]=L[l+32]&15 | (L[l+96]&15)<<4;
	//! qh[l] holds their respective upper two bits in bits 0..1, 2..3, 4..5, 6..7. Values are d*scales[i/16]*(L[i]-32).
	//! MatMul/Gemm, other consumers, incompatible dimensions, malformed sizes and transposed Q6_K injection are refused.
	WeightType weight_type = WeightType::F32;
	const void *bytes = nullptr;
	size_t byte_size = 0;
	bool transposed = false;
};

//! Where an external initializer (safetensors) lives: the buffer for `name`, or null data/bytes when unknown. Buffers must outlive
//! the executor. Plain f32 CPU weights are read in place; converted/packed CPU weights and device weights are copied once.
using WeightLookup = std::function<ExternalWeight(const std::string &name, const std::vector<int64_t> &dims)>;

//! An integer graph input (train_size, d): its shape and values. The values steer shapes, so the host folds them.
struct IntInput {
	std::vector<int64_t> shape;
	std::vector<int64_t> values;
};

struct GgmlRunOptions {
	int threads = 1;
	WeightLookup weights;                       // external initializers (safetensors)
	std::map<std::string, IntInput> int_inputs; // integer graph inputs
	std::set<std::string> bool_inputs;          // float-held graph inputs that are bool masks (their data is 0/1)
	std::vector<std::string> outputs;           // outputs to return; empty = all graph outputs. Nodes nothing requested depends on are not run.
	std::string device = "cpu";                 // see GgmlExecutorConfig::device (used by the one-shot GgmlRunGraph; an executor has its own)
	bool strict_fp32 = false;                   // see GgmlExecutorConfig::strict_fp32 (the executor fills this in from its own configuration)
	bool batch_invariant = false;               // see GgmlExecutorConfig::batch_invariant (likewise)
	WeightType weight_type = WeightType::F32;    // see GgmlExecutorConfig::weight_type (likewise)
	std::optional<WeightType> gather_weight_type; // unset inherits weight_type; see GgmlExecutorConfig (likewise)
};

//! Run `graph` on the float `inputs` (plus the typed inputs in `options`) and return its outputs, through ggml. Inline initializers are read from the
//! graph, external ones through `options.weights`. Throws std::runtime_error naming the node and op when something is not supported.
HostTensors GgmlRunGraph(const ::anofox::onnxread::Graph &graph, const HostTensors &inputs, const GgmlRunOptions &options);

//! A reusable executor for ONE graph. It compiles (shape pass, lowering, ggml graph, activation arena) once per input-shape signature and keeps the
//! last few compiled graphs, so repeated calls with the same shapes (the context cache's query batches, a SQL scan) skip all of that; it owns the
//! CPU thread pool and reads the caller's weight buffers in place. Calls are serialised. `graph` must outlive the executor, and so must the
//! buffers behind `weights` (the same lifetime contract as a session's injected initializers).
struct GgmlExecutorConfig {
	int threads = 1;
	WeightLookup weights;
	size_t cache_entries = 2; // compiled graphs kept (each keeps its activation arena resident)
	//! Where the graph runs. "cpu" (default): the CPU backend straight from the caller's buffers. "gpu" or "gpu:N": the N-th ggml GPU device the build contains
	//! (CUDA, HIP, Metal, Vulkan...): the weights are uploaded once into device memory and every op ggml's backend cannot run (the custom kernels) runs on the CPU
	//! through the backend scheduler. "cpu-sched": the same scheduler path on the CPU backend with executor-owned weight copies (how the GPU code path is tested
	//! without a GPU). A "gpu" request with no GPU device in the build throws, naming what the build contains.
	std::string device = "cpu";
	//! Strict float32 matmuls on a GPU. ggml's CUDA backend multiplies float32 weights with tensor-core TF32 instructions when the activations have 16 or
	//! fewer rows (its small-batch kernel), and the NVIDIA TF32 switch does not reach that kernel. With this set, every weight matmul is padded to 17 activation
	//! rows (zero rows, sliced off afterwards) so ggml takes its cuBLAS path, which honours the switch. Costs a few rows of extra work on tiny matmuls.
	bool strict_fp32 = false;
	//! A row's result must not depend on how many rows share the call (anofox-tabfm answers a row the same however the rows are batched).
	//! Keeps off the paths whose blocking depends on the row count: Accelerate's SGEMM on Apple builds. ggml's own kernels are row-invariant.
	bool batch_invariant = false;
	//! Free device memory in bytes (a test seam, and for backends ggml cannot ask): when set it replaces the query of the device itself in PreloadWeights.
	std::function<size_t()> device_memory_probe;
	//! What the host tells its user to do when the device runs out of memory (appended to the error).
	std::string out_of_memory_remedy = "Free the device (unload models you no longer use), use a smaller model, or run on the CPU.";
	//! Q8_0 quantizes compatible 2-D MatMul/Gemm weights and axis-0 Gather tables once, on preload/first use. All consumers must
	//! support one packed layout, with an inner dimension divisible by 32; everything else stays f32. Plain CPU only.
	WeightType weight_type = WeightType::F32;
	//! Override the format for tables used exclusively by supported Gather nodes. Unset inherits weight_type; F32 keeps tables
	//! unquantized, Q8_0 packs 32-value blocks, Q6_K packs 256-value blocks (other row lengths are refused for Q6_K). A table shared
	//! with MatMul/Gemm stays f32 when the requested formats differ. Q6_K is not allowed in weight_type. Plain CPU only.
	std::optional<WeightType> gather_weight_type;
};

//! The ggml devices this build can run on, e.g. "CPU", "CUDA0", "ROCm0": a diagnostic for `device` errors and the backend table.
std::vector<std::string> GgmlDeviceNames();

class GgmlExecutor {
public:
	//! `graph` must outlive the executor and stay where it is (not moved, copied over or edited): the compiled graphs read its float32
	//! initializers in place on every run, so a full model's weights are not copied once per cached shape.
	GgmlExecutor(const ::anofox::onnxread::Graph &graph, GgmlExecutorConfig config);
	~GgmlExecutor();
	GgmlExecutor(const GgmlExecutor &) = delete;
	GgmlExecutor &operator=(const GgmlExecutor &) = delete;

	//! Run on `inputs` (the integer/bool/output selections of `options` are part of the compile signature; its threads and weights are ignored:
	//! the executor's own configuration applies).
	HostTensors Run(const HostTensors &inputs, const GgmlRunOptions &options);

	//! Uploads every float32 external weight into device memory now (a device executor does it lazily, the first time a graph needs each one), so device
	//! out-of-memory and the one-time upload cost land at load, not in the first query. A weight whose layout the lowering cannot place is skipped here
	//! and reported by the run that needs it. On the plain CPU, prepares eligible quantized weights (including packed injection). Returns the number newly prepared/uploaded.
	size_t PreloadWeights();
	//! Drop every compiled graph and its activation memory (the next call recompiles).
	void Trim();
	//! A test and diagnostics hook: compiles (or reuses) the graph for these inputs WITHOUT running it and returns, for every matrix multiplication in it, the
	//! number of activation rows the backend will see (src1->ne[1]).
	std::vector<int64_t> MulMatActivationRows(const HostTensors &inputs, const GgmlRunOptions &options);
	//! A test and diagnostics hook: compiles (or reuses) the graph for these inputs WITHOUT running it and counts the ggml ops it computes, by ggml's op
	//! name ("MUL_MAT", "SOFT_MAX", "FLASH_ATTN_EXT", ...). Views and reshapes count too.
	std::map<std::string, int> GraphOpCounts(const HostTensors &inputs, const GgmlRunOptions &options);

	//! Number of graphs compiled so far (a test hook: a repeated signature must not recompile).
	size_t CompileCount() const;
	//! Bytes of the CPU activation arena(s) this executor holds (a test and diagnostics hook): one arena serves every cached graph, sized
	//! for the largest, instead of one per cached input shape.
	size_t ActivationBytes() const;
	//! Bytes this executor has copied to its device so far (weights, constants, inputs; 0 on the plain CPU path): a test and diagnostics hook.
	size_t UploadedBytes() const;
	//! Bytes of initializer copies the cached compiled graphs hold (inline weights the lowering had to decode; float32 ones are read in place).
	size_t InitializerCopyBytes() const;
	//! Logical resident bytes of materialized/preloaded weights, including caller-backed f32 and executor-owned quantized storage. Counts each
	//! weight once across cached shapes, excludes allocator padding, activations and the caller's original buffers for converted weights.
	size_t ResidentWeightBytes() const;

	//! CPU-only sibling with its own threadpool, compiled graphs and activation arena. Preloads and shares immutable
	//! packed/upcast weights with this executor (one allocation, retained even if the original executor dies).
	//! Graph and external f32 buffers retain their ordinary caller-owned lifetime. Other configuration is unchanged.
	std::unique_ptr<GgmlExecutor> Fork(int threads);
	//! Bytes of prepared CPU storage shared with a sibling (diagnostic; f32 caller-backed buffers excluded).
	size_t SharedWeightBytes(const GgmlExecutor &other) const;

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

//! Convenience form for float-only graphs.
HostTensors GgmlRunGraph(const ::anofox::onnxread::Graph &graph, const HostTensors &inputs, int threads = 1, const WeightLookup &weights = nullptr);

} // namespace ggml_adapter
} // namespace anofox
