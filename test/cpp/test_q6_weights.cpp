//===----------------------------------------------------------------------===//
// Gather-only q6_K: written red first against the missing format, override and helper.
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

using namespace anofox::ggml_adapter;
namespace {
using namespace anofox::onnxread;

Graph GatherGraph(int64_t columns = 512) {
	Graph g;
	g.inputs = {"ids"}; g.input_types["ids"] = 7; g.outputs = {"y"};
	Tensor t; t.name = "table"; t.data_type = 1; t.dims = {32, columns};
	g.initializers.push_back(t);
	Node n; n.name = "embedding"; n.op_type = "Gather"; n.inputs = {"table", "ids"}; n.outputs = {"y"};
	g.nodes.push_back(n);
	return g;
}

std::vector<float> Weights(size_t n) {
	std::mt19937 rng(815);
	std::normal_distribution<float> normal;
	std::vector<float> v(n);
	for (auto &x : v) x = normal(rng);
	return v;
}

std::vector<uint8_t> PackQ6(const std::vector<float> &v, size_t columns) {
	std::vector<uint8_t> bytes(v.size() / 256 * 210);
	ggml_quantize_chunk(GGML_TYPE_Q6_K, v.data(), bytes.data(), 0, v.size() / columns, columns, nullptr);
	return bytes;
}

ExternalWeight PackedQ6(const std::vector<uint8_t> &bytes, size_t count) {
	ExternalWeight w;
	w.count = count; w.weight_type = WeightType::Q6_K;
	w.bytes = bytes.data(); w.byte_size = bytes.size();
	return w;
}

void CompareQ6(const HostTensor &got, const HostTensor &want) {
	REQUIRE(got.shape == want.shape);
	REQUIRE(got.data.size() == want.data.size());
	double max_abs = 0, peak = 0, sum_error = 0, sum_ref = 0, max_rel = 0;
	for (size_t i = 0; i < got.data.size(); i++) {
		REQUIRE(std::isfinite(got.data[i]));
		double ref = want.data[i], error = std::abs(got.data[i] - ref);
		max_abs = std::max(max_abs, error); peak = std::max(peak, std::abs(ref));
		max_rel = std::max(max_rel, error / std::max(1e-12, std::abs(ref)));
		sum_error += error * error; sum_ref += ref * ref;
	}
	// Signed 6-bit levels give roughly max(group)/64 rounding error, with quantized per-group and fp16 block scales.
	// For normal weights, allow 3% relative L2 and 2% peak-relative maximum; relative error near zero is only reported.
	std::cout << "q6_K Gather: max_abs=" << max_abs << " max_rel=" << max_rel << " max_abs/peak=" << max_abs / peak
	          << " rel_l2=" << std::sqrt(sum_error / sum_ref) << '\n';
	REQUIRE(std::sqrt(sum_error / sum_ref) < .03);
	REQUIRE(max_abs / peak < .02);
}
}

TEST_CASE("q6: Gather injection equals quantize-at-load and counts packed bytes", "[adapter][q6]") {
	for (int64_t columns : {256, 512, 768}) {
		CAPTURE(columns);
		auto g = GatherGraph(columns);
		auto values = Weights(32 * columns);
		HostTensors inputs {{"ids", {{2, 4}, {0, 7, -1, 21, 3, 5, 11, 17}}}};
		GgmlExecutorConfig cfg;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {values.data(), values.size(), 1}; };
		auto reference = GgmlExecutor(g, cfg).Run(inputs, {}).at("y");
		cfg.gather_weight_type = WeightType::Q6_K;
		GgmlExecutor loaded(g, cfg);
		REQUIRE(loaded.PreloadWeights() == 1);
		auto got = loaded.Run(inputs, {}).at("y");
		CompareQ6(got, reference);
		REQUIRE(loaded.ResidentWeightBytes() == values.size() / 256 * 210);
		REQUIRE(loaded.InitializerCopyBytes() == 0);
		REQUIRE(loaded.PreloadWeights() == 0);
		auto bytes = PackQ6(values, columns);
		cfg.gather_weight_type.reset();
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return PackedQ6(bytes, values.size()); };
		GgmlExecutor injected(g, cfg);
		REQUIRE(injected.PreloadWeights() == 1);
		std::fill(bytes.begin(), bytes.end(), 0); // executor owns its one-time copy
		auto injected_output = injected.Run(inputs, {}).at("y");
		REQUIRE(std::memcmp(injected_output.data.data(), got.data.data(), got.data.size() * sizeof(float)) == 0);
		injected.Trim();
		REQUIRE(injected.Run(inputs, {}).at("y").data == got.data);
		REQUIRE(injected.ResidentWeightBytes() == loaded.ResidentWeightBytes());
		GgmlRunOptions selected; selected.outputs = {"y", "table"};
		REQUIRE_THROWS_WITH(injected.Run(inputs, selected), Catch::Contains("q6_K"));
	}
}

TEST_CASE("q6: mixed q8 matmuls and inline q6 Gather keep defaults unchanged", "[adapter][q6]") {
	auto g = GatherGraph(256);
	g.initializers[0].floats = Weights(32 * 256);
	Tensor projection; projection.name = "projection"; projection.data_type = 1; projection.dims = {256, 16}; projection.floats = Weights(256 * 16);
	g.initializers.push_back(projection);
	g.nodes[0].outputs = {"embedding"};
	Node mm; mm.op_type = "MatMul"; mm.inputs = {"embedding", "projection"}; mm.outputs = {"y"};
	g.nodes.push_back(mm);
	HostTensors inputs {{"ids", {{4}, {0, 5, 17, -1}}}};
	auto f32 = GgmlRunGraph(g, inputs).at("y");
	GgmlRunOptions options;
	options.gather_weight_type = WeightType::F32;
	auto explicit_f32 = GgmlRunGraph(g, inputs, options).at("y");
	REQUIRE(std::memcmp(f32.data.data(), explicit_f32.data.data(), f32.data.size() * sizeof(float)) == 0);
	options.weight_type = WeightType::Q8_0; options.gather_weight_type.reset();
	auto q8 = GgmlRunGraph(g, inputs, options).at("y");
	options.gather_weight_type = WeightType::Q8_0;
	REQUIRE(GgmlRunGraph(g, inputs, options).at("y").data == q8.data);
	options.gather_weight_type = WeightType::Q6_K;
	auto mixed = GgmlRunGraph(g, inputs, options).at("y");
	GgmlExecutorConfig cfg; cfg.weight_type = WeightType::Q8_0; cfg.gather_weight_type = WeightType::Q6_K;
	GgmlExecutor executor(g, cfg);
	REQUIRE(executor.PreloadWeights() == 2);
	REQUIRE(executor.Run(inputs, {}).at("y").data == mixed.data);
	REQUIRE(executor.ResidentWeightBytes() == 32 * 210 + 256 * 16 / 32 * 34);
	// An explicit f32 Gather override keeps the table f32 while still packing the projection.
	cfg.gather_weight_type = WeightType::F32;
	GgmlExecutor keep_table(g, cfg);
	keep_table.Run(inputs, {});
	REQUIRE(keep_table.ResidentWeightBytes() == 32 * 256 * 4 + 256 * 16 / 32 * 34);
}

TEST_CASE("q6: constant indices and fp16 or bf16 tables", "[adapter][q6]") {
	for (int type : {1, 10, 16}) {
		auto g = GatherGraph(256);
		auto values = Weights(32 * 256);
		std::vector<uint16_t> half(values.size());
		for (size_t i = 0; type != 1 && i < values.size(); i++) {
			if (type == 10) { half[i] = ggml_fp32_to_fp16(values[i]); values[i] = ggml_fp16_to_fp32(half[i]); }
			else { uint32_t bits; std::memcpy(&bits, &values[i], 4); half[i] = bits >> 16; bits &= 0xffff0000; std::memcpy(&values[i], &bits, 4); }
		}
		g.inputs.clear();
		Tensor ids; ids.name = "ids"; ids.data_type = 7; ids.dims = {3}; ids.int64s = {0, 7, 31};
		g.initializers.push_back(ids);
		GgmlExecutorConfig cfg;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {values.data(), values.size(), 1}; };
		auto want = GgmlExecutor(g, cfg).Run({}, {}).at("y");
		cfg.gather_weight_type = WeightType::Q6_K;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {type == 1 ? values.data() : reinterpret_cast<const float *>(half.data()), values.size(), type}; };
		auto got = GgmlExecutor(g, cfg).Run({}, {}).at("y");
		CompareQ6(got, want);
		g.initializers[0].data_type = type;
		if (type == 1) g.initializers[0].floats = values;
		else g.initializers[0].raw.assign(reinterpret_cast<const char *>(half.data()), half.size() * 2);
		cfg.weights = nullptr;
		REQUIRE(GgmlExecutor(g, cfg).Run({}, {}).at("y").data == got.data);
	}
}

TEST_CASE("q6: incompatible consumers, layouts and devices are refused", "[adapter][q6]") {
	auto values = Weights(32 * 256);
	auto bytes = PackQ6(values, 256);
	for (const std::string op : {"MatMul", "Gemm", "Gather"}) {
		auto g = GatherGraph(256);
		if (op != "Gather") {
			g.nodes[0].op_type = op; g.nodes[0].inputs = {"ids", "table"};
		} else {
			Node n; n.op_type = "Identity"; n.inputs = {"table"}; n.outputs = {"other"}; g.nodes.push_back(n);
		}
		GgmlExecutorConfig cfg;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return PackedQ6(bytes, values.size()); };
		GgmlExecutor q(g, cfg);
		REQUIRE_THROWS_WITH(q.PreloadWeights(), Catch::Contains("q6_K") && Catch::Contains("Gather"));
		if (op != "Gather") {
			g.input_types.clear();
			GgmlExecutor run(g, cfg);
			REQUIRE_THROWS_WITH(run.Run({{"ids", {{2, 32}, Weights(64)}}}, {}), Catch::Contains("q6_K") && Catch::Contains("Gather"));
		}
	}
	for (int kind = 0; kind < 5; kind++) {
		auto g = GatherGraph(kind == 0 ? 128 : 256);
		GgmlExecutorConfig cfg;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) {
			auto w = PackedQ6(bytes, 32 * (kind == 0 ? 128 : 256));
			if (kind == 1) w.transposed = true;
			if (kind == 2) w.byte_size--;
			if (kind == 3) w.bytes = nullptr;
			if (kind == 4) w.count--;
			return w;
		};
		GgmlExecutor q(g, cfg);
		REQUIRE_THROWS_AS(q.PreloadWeights(), std::runtime_error);
	}
	auto g = GatherGraph();
	GgmlExecutorConfig cfg; cfg.weight_type = WeightType::Q6_K;
	REQUIRE_THROWS_WITH(GgmlExecutor(g, cfg), Catch::Contains("Gather"));
	cfg.weight_type = WeightType::F32; cfg.gather_weight_type = WeightType::Q6_K;
	for (const std::string device : {"gpu", "cpu-sched", "mlx", "cuda", "rocm"}) {
		cfg.device = device;
		REQUIRE_THROWS_WITH(GgmlExecutor(g, cfg), Catch::Contains("q6_K") && Catch::Contains("CPU"));
	}
	cfg.gather_weight_type.reset(); cfg.device = "cpu-sched";
	cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return PackedQ6(bytes, 32 * 512); };
	GgmlExecutor device(g, cfg);
	REQUIRE_THROWS_WITH(device.PreloadWeights(), Catch::Contains("q6_K") && Catch::Contains("CPU"));
	REQUIRE_THROWS_WITH(device.Run({{"ids", {{1}, {0}}}}, {}), Catch::Contains("q6_K") && Catch::Contains("CPU"));
}

TEST_CASE("q6: Python golden matches ggml and the C++ helper", "[adapter][q6]") {
	std::ifstream input("test/fixtures/q6/reference.f32", std::ios::binary);
	std::ifstream golden("test/fixtures/q6/reference.q6", std::ios::binary);
	REQUIRE(input.good()); REQUIRE(golden.good());
	std::vector<float> values(8 * 512);
	input.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float));
	REQUIRE(input.gcount() == static_cast<std::streamsize>(values.size() * sizeof(float)));
	std::vector<uint8_t> expected(std::istreambuf_iterator<char>(golden), {});
	REQUIRE(expected.size() == values.size() / 256 * 210);
	REQUIRE(PackQ6(values, 512) == expected);
	REQUIRE(QuantizeQ6_K(values.data(), 8, 512) == expected);
	REQUIRE_THROWS_AS(QuantizeQ6_K(nullptr, 8, 512), std::runtime_error);
	REQUIRE_THROWS_AS(QuantizeQ6_K(values.data(), 0, 512), std::runtime_error);
	REQUIRE_THROWS_AS(QuantizeQ6_K(values.data(), 8, 128), std::runtime_error);
	REQUIRE_THROWS_AS(QuantizeQ6_K(values.data(), SIZE_MAX, 512), std::runtime_error);
	for (float bad : {INFINITY, NAN, 1e38f}) {
		values[0] = bad;
		REQUIRE_THROWS_AS(QuantizeQ6_K(values.data(), 8, 512), std::runtime_error);
	}
}

TEST_CASE("q6: computed indices and conflicting shared consumers keep f32", "[adapter][q6]") {
	for (bool shared : {false, true}) {
		auto g = GatherGraph(256);
		auto values = Weights(32 * 256);
		HostTensors inputs {{"ids", {{3}, {0, 7, 31}}}};
		if (shared) {
			Node gemm; gemm.op_type = "Gemm"; gemm.inputs = {"x", "table"}; gemm.outputs = {"mm"};
			Attribute trans_b; trans_b.name = "transB"; trans_b.type = 2; trans_b.i = 1;
			gemm.attributes.push_back(trans_b);
			g.nodes.push_back(gemm); g.outputs.push_back("mm"); g.inputs.push_back("x");
			inputs["x"] = {{2, 256}, Weights(2 * 256)};
		} else {
			Node cast; cast.op_type = "Cast"; cast.inputs = {"ids"}; cast.outputs = {"computed"};
			Attribute to; to.name = "to"; to.type = 2; to.i = 7; cast.attributes.push_back(to);
			g.nodes[0].inputs[1] = "computed"; g.nodes.insert(g.nodes.begin(), cast);
		}
		GgmlExecutorConfig cfg;
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return ExternalWeight {values.data(), values.size(), 1}; };
		auto want = GgmlExecutor(g, cfg).Run(inputs, {});
		cfg.weight_type = WeightType::Q8_0; cfg.gather_weight_type = WeightType::Q6_K;
		GgmlExecutor q(g, cfg);
		REQUIRE(q.PreloadWeights() == 0);
		auto got = q.Run(inputs, {});
		for (const auto &out : want) REQUIRE(got.at(out.first).data == out.second.data);
		REQUIRE(q.ResidentWeightBytes() == values.size() * sizeof(float));
		auto bytes = PackQ6(values, 256);
		cfg.weights = [&](const std::string &, const std::vector<int64_t> &) { return PackedQ6(bytes, values.size()); };
		GgmlExecutor packed(g, cfg);
		REQUIRE_THROWS_WITH(packed.PreloadWeights(), Catch::Contains("q6_K") && Catch::Contains("Gather"));
	}
	// An explicit q6_K request for a supported table with a short row fails before ggml can assert on its block alignment.
	auto g = GatherGraph(128);
	g.initializers[0].floats = Weights(32 * 128);
	GgmlExecutorConfig cfg; cfg.gather_weight_type = WeightType::Q6_K;
	GgmlExecutor short_rows(g, cfg);
	REQUIRE_THROWS_WITH(short_rows.PreloadWeights(), Catch::Contains("256"));
}
