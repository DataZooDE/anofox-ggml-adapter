//===----------------------------------------------------------------------===//
// Opt-in q8_0 weights: execution layouts, accuracy, persistence and refusals.
// Written red first: WeightType, the packed injection fields and ResidentWeightBytes do not exist yet.
//===----------------------------------------------------------------------===//
#include "catch.hpp"
#include "anofox_ggml_adapter/ggml_lower.hpp"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <future>

using namespace anofox::ggml_adapter;
namespace {
using namespace anofox::onnxread;

std::vector<float> Normal(size_t n, float scale = 1.0f) {
	std::mt19937 rng(42);
	std::normal_distribution<float> dist;
	std::vector<float> v(n);
	for (auto &x : v) x = scale * dist(rng);
	return v;
}

Graph OpGraph(const std::string &op, int trans_b = 0, int64_t k = 64) {
	Graph g;
	g.inputs = {"x"};
	g.outputs = {"y"};
	Tensor w;
	w.name = "w";
	w.data_type = 1;
	w.dims = op == "Gather" ? std::vector<int64_t> {96, k} : trans_b ? std::vector<int64_t> {96, k} : std::vector<int64_t> {k, 96};
	g.initializers.push_back(w);
	Node n;
	n.name = op;
	n.op_type = op;
	n.inputs = op == "Gather" ? std::vector<std::string> {"w", "x"} : std::vector<std::string> {"x", "w"};
	n.outputs = {"y"};
	if (op == "Gemm") {
		Attribute a;
		a.name = "transB"; a.type = 2; a.i = trans_b;
		n.attributes.push_back(a);
	}
	if (op == "Gather") g.input_types["x"] = 7;
	g.nodes.push_back(n);
	return g;
}

std::vector<uint8_t> Pack(const std::vector<float> &v, int64_t rows, int64_t cols, bool transpose) {
	std::vector<float> layout(v.size());
	for (int64_t r = 0; r < rows; r++) {
		for (int64_t c = 0; c < cols; c++) layout[transpose ? c * rows + r : r * cols + c] = v[r * cols + c];
	}
	std::vector<uint8_t> bytes(v.size() / 32 * 34);
	ggml_quantize_chunk(GGML_TYPE_Q8_0, layout.data(), bytes.data(), 0, transpose ? cols : rows, transpose ? rows : cols, nullptr);
	return bytes;
}

ExternalWeight Packed(const std::vector<uint8_t> &bytes, size_t count, bool transpose) {
	ExternalWeight w;
	w.count = count;
	w.weight_type = WeightType::Q8_0;
	w.bytes = bytes.data();
	w.byte_size = bytes.size();
	w.transposed = transpose;
	return w;
}

void Compare(const std::string &label, const HostTensor &got, const HostTensor &want, double bound = .012) {
	REQUIRE(got.shape == want.shape);
	REQUIRE(got.data.size() == want.data.size());
	double max_abs = 0, peak = 0, sq_error = 0, sq_reference = 0, max_relative = 0;
	for (size_t i = 0; i < got.data.size(); i++) {
		REQUIRE(std::isfinite(got.data[i]));
		double e = std::abs(double(got.data[i]) - want.data[i]);
		max_abs = std::max(max_abs, e);
		peak = std::max(peak, std::abs(double(want.data[i])));
		max_relative = std::max(max_relative, e / std::max(1e-12, std::abs(double(want.data[i]))));
		sq_error += e * e;
		sq_reference += double(want.data[i]) * want.data[i];
	}
	// q8_0 rounds each value to a step of max(abs(block))/127. For normal data a 32-value block's maximum is
	// about 2.4 sigma, so the rounding error has a standard deviation of about 0.55% of sigma per operand. On the
	// CPU ggml also quantizes the activations to q8_0, which gives an expected relative L2 error of about 0.8%.
	// With few outputs (the 3x13 case) the measured value scatters around that mean (0.90% on macOS arm64 and
	// Windows x64), so the bound is 1.5 times the expected value; the maximum gets twice that.
	// Elementwise relative error is reported, not bounded, because outputs can cancel to zero.
	std::cout << "q8 " << label << ": max_abs=" << max_abs << " max_rel=" << max_relative
	          << " max_abs/peak=" << max_abs / peak << " rel_l2=" << std::sqrt(sq_error / sq_reference) << '\n';
	REQUIRE(max_abs / peak < 2 * bound);
	REQUIRE(std::sqrt(sq_error / sq_reference) < bound);
}
}

TEST_CASE("q8: MatMul, Gemm and Gather accept packed and load-quantized weights", "[adapter][q8]") {
	for (const std::string op : {"MatMul", "Gemm0", "Gemm1", "Gather"}) {
		const bool trans_b = op == "Gemm1";
		auto g = OpGraph(op.substr(0, 4) == "Gemm" ? "Gemm" : op, trans_b);
		const bool transpose = op != "Gather" && !trans_b;
		auto v = Normal(64 * 96);
		HostTensors inputs = op == "Gather" ? HostTensors {{"x", {{4}, {0, 17, -1, 42}}}} : HostTensors {{"x", {{7, 64}, Normal(7 * 64)}}};
		GgmlExecutorConfig f;
		f.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {v.data(), v.size(), 1}; };
		GgmlExecutor reference(g, f);
		auto want = reference.Run(inputs, {}).at("y");
		for (bool injected : {false, true}) {
			CAPTURE(op, injected);
			auto bytes = Pack(v, g.initializers[0].dims[0], g.initializers[0].dims[1], transpose);
			auto cfg = f;
			cfg.weight_type = injected ? WeightType::F32 : WeightType::Q8_0;
			if (injected) cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return Packed(bytes, v.size(), transpose); };
			GgmlExecutor q(g, cfg);
			REQUIRE(q.PreloadWeights() == 1);
			auto got = q.Run(inputs, {}).at("y");
			Compare(op + (injected ? " injected" : " loaded"), got, want);
			REQUIRE(q.ResidentWeightBytes() == v.size() / 32 * 34);
			REQUIRE(reference.ResidentWeightBytes() == v.size() * 4);
			REQUIRE(q.PreloadWeights() == 0);
			const auto resident = q.ResidentWeightBytes();
			q.Trim();
			REQUIRE(q.Run(inputs, {}).at("y").data == got.data);
			REQUIRE(q.ResidentWeightBytes() == resident);
			REQUIRE(q.InitializerCopyBytes() == 0);
			if (op != "Gather") {
				inputs["x"].shape = {1, 7, 64};
				if (op == "MatMul") REQUIRE(q.Run(inputs, {}).at("y").data == got.data);
				inputs["x"].shape = {7, 64};
			}
		}
	}
}

TEST_CASE("q8: the encoder fixture keeps attention and GELU fused", "[adapter][q8]") {
	auto g = anofox::onnxread::ParseModelFile("test/fixtures/q8/encoder.onnx");
	HostTensors inputs {{"ids", {{1, 4}, {2, 17, 33, 99}}}};
	GgmlExecutor reference(g, {});
	auto want = reference.Run(inputs, {}).at("y");
	GgmlExecutorConfig cfg;
	cfg.weight_type = WeightType::Q8_0;
	GgmlExecutor q(g, cfg);
	REQUIRE(q.PreloadWeights() == 3);
	// Three serial quantized weights, normalization and attention compound the single-op error: 1.5% relative L2.
	Compare("encoder", q.Run(inputs, {}).at("y"), want, .015);
	auto ops = q.GraphOpCounts(inputs, {});
	REQUIRE(ops["FLASH_ATTN_EXT"] == 1);
	REQUIRE(ops["UNARY"] == 1);
	REQUIRE(reference.ResidentWeightBytes() - q.ResidentWeightBytes() == (128 * 64 + 2 * 64 * 64) * (4 - 34.0 / 32));
}

TEST_CASE("q8: incompatible consumers and short rows remain f32", "[adapter][q8]") {
	for (int kind = 0; kind < 5; kind++) {
		auto g = OpGraph("MatMul", 0, kind == 0 ? 33 : 64);
		auto v = Normal(g.initializers[0].dims[0] * 96);
		if (kind == 1) {
			Node n; n.op_type = "Identity"; n.inputs = {"w"}; n.outputs = {"other"};
			g.nodes.push_back(n); g.outputs.push_back("other");
		} else if (kind == 2) {
			g.outputs.push_back("w");
		} else if (kind == 3) {
			Node n; n.op_type = "Transpose"; n.inputs = {"w"}; n.outputs = {"other"};
			g.nodes.push_back(n); g.outputs.push_back("other");
		} else if (kind == 4) {
			Node n; n.op_type = "Gather"; n.inputs = {"w", "ids"}; n.outputs = {"other"};
			g.nodes.push_back(n); g.outputs.push_back("other"); g.inputs.push_back("ids"); g.input_types["ids"] = 7;
		}
		HostTensors inputs {{"x", {{2, g.initializers[0].dims[0]}, Normal(2 * g.initializers[0].dims[0])}}};
		if (kind == 4) inputs["ids"] = {{1}, {0}};
		GgmlExecutorConfig cfg;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {v.data(), v.size(), 1}; };
		auto want = GgmlExecutor(g, cfg).Run(inputs, {}).at("y");
		cfg.weight_type = WeightType::Q8_0;
		GgmlExecutor q(g, cfg);
		REQUIRE(q.Run(inputs, {}).at("y").data == want.data);
		REQUIRE(q.ResidentWeightBytes() == v.size() * 4);
	}
}

TEST_CASE("q8: fp16 and bf16 are widened before quantization", "[adapter][q8]") {
	for (int type : {10, 16}) {
		auto g = OpGraph("Gemm", 1);
		auto v = Normal(96 * 64);
		std::vector<uint16_t> half(v.size());
		for (size_t i = 0; i < v.size(); i++) {
			if (type == 10) { half[i] = ggml_fp32_to_fp16(v[i]); v[i] = ggml_fp16_to_fp32(half[i]); }
			else { uint32_t bits; std::memcpy(&bits, &v[i], 4); half[i] = bits >> 16; bits &= 0xffff0000; std::memcpy(&v[i], &bits, 4); }
		}
		HostTensors inputs {{"x", {{4, 64}, Normal(4 * 64)}}};
		GgmlExecutorConfig cfg;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {v.data(), v.size(), 1}; };
		auto want = GgmlExecutor(g, cfg).Run(inputs, {}).at("y");
		cfg.weight_type = WeightType::Q8_0;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {reinterpret_cast<const float *>(half.data()), half.size(), type}; };
		GgmlExecutor q(g, cfg);
		Compare("16-bit " + std::to_string(type), q.Run(inputs, {}).at("y"), want);
		REQUIRE(q.ResidentWeightBytes() == v.size() / 32 * 34);
		g.initializers[0].data_type = type;
		g.initializers[0].raw.assign(reinterpret_cast<const char *>(half.data()), half.size() * 2);
		cfg.weights = nullptr;
		GgmlExecutor inline_q(g, cfg);
		Compare("inline 16-bit " + std::to_string(type), inline_q.Run(inputs, {}).at("y"), want);
	}
}

TEST_CASE("q8: bad packed weights and device requests are refused", "[adapter][q8]") {
	auto g = OpGraph("MatMul");
	HostTensors inputs {{"x", {{2, 64}, Normal(128)}}};
	GgmlExecutorConfig cfg;
	cfg.weight_type = WeightType::Q8_0;
	for (const std::string device : {"gpu", "gpu:0", "cpu-sched", "mlx", "cuda", "rocm"}) {
		cfg.device = device;
		REQUIRE_THROWS_WITH(GgmlExecutor(g, cfg), Catch::Contains("q8_0") && Catch::Contains("CPU"));
	}
	cfg.device = "cpu";
	auto bytes = Pack(Normal(64 * 96), 64, 96, true);
	for (int kind = 0; kind < 4; kind++) {
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) {
			auto w = Packed(bytes, 64 * 96, true);
			if (kind == 0) w.byte_size--;
			if (kind == 1) w.transposed = false;
			if (kind == 2) w.count--;
			if (kind == 3) w.bytes = nullptr;
			return w;
		};
		REQUIRE_THROWS_AS(GgmlExecutor(g, cfg).Run(inputs, {}), std::runtime_error);
	}
}

TEST_CASE("q8: execution rows, transA, bias and one-shot options", "[adapter][q8]") {
	for (const std::string op : {"MatMul", "Gemm"}) {
		auto g = OpGraph(op);
		g.initializers[0].dims = {64, 13}; // only the execution inner dimension K needs block alignment
		auto v = Normal(64 * 13);
		HostTensors inputs {{"x", {{3, 64}, Normal(3 * 64, .25f)}}};
		if (op == "Gemm") {
			inputs["x"].shape = {64, 3};
			Attribute trans_a; trans_a.name = "transA"; trans_a.type = 2; trans_a.i = 1;
			Attribute alpha; alpha.name = "alpha"; alpha.type = 1; alpha.f = .75f;
			Attribute beta; beta.name = "beta"; beta.type = 1; beta.f = .25f;
			g.nodes[0].attributes.insert(g.nodes[0].attributes.end(), {trans_a, alpha, beta});
			Tensor bias; bias.name = "bias"; bias.data_type = 1; bias.dims = {13}; bias.floats = Normal(13);
			g.initializers.push_back(bias); g.nodes[0].inputs.push_back("bias");
		}
		GgmlRunOptions opts;
		opts.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {v.data(), v.size(), 1}; };
		auto want = GgmlRunGraph(g, inputs, opts).at("y");
		opts.weight_type = WeightType::Q8_0;
		Compare(op + " K-aligned", GgmlRunGraph(g, inputs, opts).at("y"), want);
		if (op == "MatMul") {
			inputs["x"].shape = {1, 1, 1, 3, 64};
			auto got = GgmlRunGraph(g, inputs, opts).at("y");
			want.shape = {1, 1, 1, 3, 13};
			Compare("rank5", got, want);
		}
	}
}

TEST_CASE("q8: inline Gather constants and dynamic index fallback", "[adapter][q8]") {
	for (bool dynamic : {false, true}) {
		auto g = OpGraph("Gather");
		g.initializers[0].floats = Normal(96 * 64);
		Tensor ids; ids.name = "ids"; ids.data_type = 7; ids.dims = {2}; ids.int64s = {17, 42};
		g.initializers.push_back(ids);
		g.nodes[0].inputs[1] = "ids";
		g.inputs.clear();
		HostTensors inputs;
		if (dynamic) {
			g.inputs.push_back("x");
			inputs["x"] = {{2}, {0, 0}};
			Node add; add.op_type = "Add"; add.inputs = {"x", "ids"}; add.outputs = {"computed"};
			g.nodes[0].inputs[1] = "computed";
			g.nodes.insert(g.nodes.begin(), add);
		}
		GgmlExecutor reference(g, {});
		auto want = reference.Run(inputs, {}).at("y");
		GgmlExecutorConfig cfg; cfg.weight_type = WeightType::Q8_0;
		GgmlExecutor q(g, cfg);
		auto got = q.Run(inputs, {}).at("y");
		if (dynamic) {
			REQUIRE(got.data == want.data);
			REQUIRE(q.ResidentWeightBytes() == 96 * 64 * 4);
		} else {
			Compare("constant Gather", got, want);
			REQUIRE(q.ResidentWeightBytes() == 96 * 64 / 32 * 34);
		}
	}
}

TEST_CASE("q8: packed buffers copy once and cannot become raw outputs", "[adapter][q8]") {
	auto g = OpGraph("MatMul");
	auto v = Normal(64 * 96);
	auto bytes = Pack(v, 64, 96, true);
	bytes.insert(bytes.begin(), 0); // deliberately unaligned memory-mapped source
	GgmlExecutorConfig cfg;
	cfg.weights = [&](const std::string &, const std::vector<int64_t> &) {
		auto w = Packed(bytes, v.size(), true);
		w.bytes = bytes.data() + 1; w.byte_size--;
		return w;
	};
	HostTensors inputs {{"x", {{2, 64}, Normal(128)}}};
	GgmlExecutor q(g, cfg);
	REQUIRE(q.PreloadWeights() == 1);
	auto want = q.Run(inputs, {}).at("y");
	std::fill(bytes.begin(), bytes.end(), 0);
	q.Trim();
	REQUIRE(q.Run(inputs, {}).at("y").data == want.data);
	GgmlRunOptions opts; opts.outputs = {"y", "w"};
	REQUIRE_THROWS_WITH(q.Run(inputs, opts), Catch::Contains("q8_0"));
	cfg.device = "cpu-sched";
	GgmlExecutor device(g, cfg);
	REQUIRE_THROWS_WITH(device.PreloadWeights(), Catch::Contains("q8_0") && Catch::Contains("CPU"));
	REQUIRE_THROWS_WITH(device.Run(inputs, {}), Catch::Contains("q8_0") && Catch::Contains("CPU"));
}

TEST_CASE("q8: C++ packing matches the Python reference bytes", "[adapter][q8]") {
	std::ifstream input("test/fixtures/q8/reference.f32", std::ios::binary);
	std::ifstream golden("test/fixtures/q8/reference.q8", std::ios::binary);
	REQUIRE(input.good());
	REQUIRE(golden.good());
	std::vector<float> values(256);
	input.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float));
	REQUIRE(input.gcount() == static_cast<std::streamsize>(values.size() * sizeof(float)));
	std::vector<uint8_t> expected(std::istreambuf_iterator<char>(golden), {});
	REQUIRE(expected.size() == 272);
	REQUIRE(QuantizeQ8_0(values.data(), 8, 32) == expected);
	REQUIRE_THROWS_AS(QuantizeQ8_0(nullptr, 8, 32), std::runtime_error);
	REQUIRE_THROWS_AS(QuantizeQ8_0(values.data(), 0, 32), std::runtime_error);
	REQUIRE_THROWS_AS(QuantizeQ8_0(values.data(), 8, 31), std::runtime_error);
	REQUIRE_THROWS_AS(QuantizeQ8_0(values.data(), SIZE_MAX, 32), std::runtime_error);
	for (float bad : {INFINITY, NAN, 1e38f, 1e-40f}) {
		std::fill(values.begin(), values.end(), bad);
		REQUIRE_THROWS_AS(QuantizeQ8_0(values.data(), 8, 32), std::runtime_error);
	}
}

TEST_CASE("q8: forked executors share weights and independently rebind inputs", "[adapter][q8][fork]") {
    auto graph = OpGraph("Gather");
    const auto values = Normal(96 * 64);
    const auto bytes = Pack(values, 96, 64, false);
    GgmlExecutorConfig config;
    config.threads = 1;
    config.weights = [&](const std::string &, const std::vector<int64_t> &) { return Packed(bytes, values.size(), false); };
    auto original = std::make_unique<GgmlExecutor>(graph, config);
    auto sibling = original->Fork(2);
    REQUIRE(original->SharedWeightBytes(*sibling) == bytes.size());
    REQUIRE(sibling->PreloadWeights() == 0);
    HostTensors a {{"x", {{2}, {1, 2}}}}, b {{"x", {{2}, {3, 4}}}};
    auto expectedA = original->Run(a, {}).at("y");
    auto expectedB = original->Run(b, {}).at("y");
    REQUIRE(expectedA.data != expectedB.data);
    REQUIRE(original->CompileCount() == 1);
    auto running = std::async(std::launch::async, [&] { return sibling->Run(b, {}).at("y").data; });
    REQUIRE(original->Run(a, {}).at("y").data == expectedA.data);
    REQUIRE(running.get() == expectedB.data);
    original.reset(); // packed storage must survive its first owner's destruction
    REQUIRE(sibling->Run(a, {}).at("y").data == expectedA.data);
    REQUIRE(sibling->CompileCount() == 1);
    REQUIRE(sibling->SharedWeightBytes(*sibling) == bytes.size());
}
