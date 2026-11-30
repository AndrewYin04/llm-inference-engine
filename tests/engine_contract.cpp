#include "engine.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace inference;
using json = nlohmann::json;

void check(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void valid_output(const TokenOutput& output)
{
    check(output.logits.size() == vocabulary_size, "Incorrect logits size");
    for (float value : output.logits)
        check(std::isfinite(value), "Nonfinite logits");
    auto token = std::max_element(output.logits.begin(), output.logits.end()) - output.logits.begin();
    check(output.token == token, "Output token is not greedy argmax");
}

float tolerance(float expected)
{
    return 0.25f + 0.02f * std::abs(expected);
}

// Greedy choices that differ only because two logits are within the
// tolerance of each other. Counted and printed, never silent.
int near_ties = 0;

// A differing token passes only as a near tie: in `logits` (from the run
// that chose `chosen`), the other run's choice `other` scores within the
// logit tolerance of the maximum.
bool near_tie(const std::vector<float>& logits, int chosen, int other)
{
    return logits[other] >= logits[chosen] - tolerance(logits[chosen]);
}

void same_token(int actual, int expected, const std::vector<float>& expected_logits,
                const std::vector<float>& actual_logits, const std::string& what)
{
    if (actual == expected)
        return;
    const bool tie = !expected_logits.empty() && near_tie(expected_logits, expected, actual) &&
                     (actual_logits.empty() || near_tie(actual_logits, actual, expected));
    std::string detail = " (token " + std::to_string(actual) + " instead of " + std::to_string(expected);
    if (!expected_logits.empty())
        detail += "; expected logits " + std::to_string(expected_logits[expected]) + " vs " +
                  std::to_string(expected_logits[actual]);
    detail += ")";
    check(tie, what + " changed the token" + detail);
    ++near_ties;
    std::cout << "near tie accepted: " << what << detail << '\n';
}

void same_output(const TokenOutput& actual, const TokenOutput& expected, const std::string& what = "Batching or slot reuse")
{
    valid_output(actual);
    valid_output(expected);
    same_token(actual.token, expected.token, expected.logits, actual.logits, what);
    for (std::size_t i = 0; i < actual.logits.size(); ++i)
        check(std::abs(actual.logits[i] - expected.logits[i]) <= tolerance(expected.logits[i]),
              what + " changed logits beyond tolerance");
}

std::string describe(const EngineOptions& o)
{
    return std::string("attention=") + to_string(o.attention) + " fused_norm=" + (o.fused_norm ? "on" : "off") +
           " gemm=" + to_string(o.gemm) + " output=" + to_string(o.output) +
           " graphs=" + (o.cuda_graphs ? "on" : "off");
}

const std::vector<int> short_prompt = {128000, 15043, 11, 1917};

std::vector<int> make_prompt(int length, int seed)
{
    std::vector<int> prompt(length);
    prompt[0] = 128000;
    for (int i = 1; i < length; ++i)
        prompt[i] = 1000 + (i * 7919 + seed * 104729) % 90000;
    return prompt;
}

// The original slot, batching, and capacity contracts.
void base_contracts(Engine& engine)
{
    std::vector<int> long_prompt(max_prompt_tokens, 42);
    long_prompt[0] = 128000;
    auto short_first = engine.prefill(11, short_prompt);
    auto short_second = engine.decode_step({11}, {short_first.token}).at(0);
    auto short_third = engine.decode_step({11}, {short_second.token}).at(0);
    engine.release(11);
    auto long_first = engine.prefill(22, long_prompt);
    auto long_second = engine.decode_step({22}, {long_first.token}).at(0);
    engine.release(22);

    same_output(engine.prefill(11, short_prompt), short_first);
    same_output(engine.prefill(22, long_prompt), long_first);
    auto reordered = engine.decode_step({22, 11}, {long_first.token, short_first.token});
    check(reordered.size() == 2, "Decode result count differs from request count");
    same_output(reordered[0], long_second);
    same_output(reordered[1], short_second);
    engine.release(11);
    engine.release(22);
    same_output(engine.prefill(99, short_prompt), short_first);
    engine.release(99);

    std::vector<RequestId> ids;
    std::vector<int> tokens;
    for (int id = 0; id < max_requests; ++id) {
        same_output(engine.prefill(id, short_prompt), short_first);
        ids.push_back(id);
        tokens.push_back(short_first.token);
    }
    bool rejected = false;
    try {
        engine.prefill(max_requests, short_prompt);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "Request limit was not enforced");
    auto outputs = engine.decode_step(ids, tokens);
    check(outputs.size() == max_requests, "Sixteen-request decode returned the wrong result count");
    for (const auto& output : outputs)
        same_output(output, short_second);
    for (auto id : ids)
        engine.release(id);

    // Continuous batching admits a request while others are mid-decode. The
    // new prefill must not disturb the running request's cache or tokens.
    same_output(engine.prefill(5, short_prompt), short_first);
    same_output(engine.decode_step({5}, {short_first.token}).at(0), short_second);
    same_output(engine.prefill(6, long_prompt), long_first);
    auto joined = engine.decode_step({5, 6}, {short_second.token, long_first.token});
    same_output(joined.at(0), short_third);
    same_output(joined.at(1), long_second);
    engine.release(5);
    engine.release(6);
}

struct Trace
{
    std::vector<TokenOutput> outputs;  // first tokens, then each decode step's rows
};

// Mixed lengths, batched or serial prefill, then decode steps whose batch
// shrinks after the third step. With a teacher trace, every step consumes the
// teacher's tokens, so a near-tie token choice cannot change later inputs.
Trace scenario(Engine& engine, bool batched, const Trace* teacher = nullptr)
{
    const std::vector<std::vector<int>> prompts = {make_prompt(4, 1), make_prompt(97, 2), make_prompt(300, 3),
                                                   make_prompt(33, 4)};
    std::vector<RequestId> ids = {70, 71, 72, 73};
    Trace trace;
    std::vector<int> last;
    if (batched) {
        trace.outputs = engine.prefill_batch(ids, prompts);
    } else {
        for (std::size_t i = 0; i < ids.size(); ++i)
            trace.outputs.push_back(engine.prefill(ids[i], prompts[i]));
    }
    std::size_t consumed = 0;  // outputs whose tokens were fed back
    auto next_token = [&](std::size_t index) {
        return teacher ? teacher->outputs.at(index).token : trace.outputs.at(index).token;
    };
    for (std::size_t i = 0; i < trace.outputs.size(); ++i)
        last.push_back(next_token(i));
    consumed = trace.outputs.size();
    for (int step = 0; step < 5; ++step) {
        if (step == 3) {
            engine.release(ids.back());
            ids.pop_back();
            last.pop_back();
        }
        auto outputs = engine.decode_step(ids, last);
        trace.outputs.insert(trace.outputs.end(), outputs.begin(), outputs.end());
        for (std::size_t i = 0; i < outputs.size(); ++i)
            last[i] = next_token(consumed + i);
        consumed += outputs.size();
    }
    for (auto id : ids)
        engine.release(id);
    return trace;
}

void same_trace(const Trace& actual, const Trace& expected, const std::string& what)
{
    check(actual.outputs.size() == expected.outputs.size(), what + " returned a different number of outputs");
    for (std::size_t i = 0; i < actual.outputs.size(); ++i) {
        const auto& a = actual.outputs[i];
        const auto& e = expected.outputs[i];
        if (e.logits.empty() || a.logits.empty())
            same_token(a.token, e.token, e.logits, a.logits, what);
        else
            same_output(a, e, what);
    }
}

// Every kernel and projection mode reproduces the original engine within the
// logit tolerance; batched prefill matches serial prefill; GPU and fused
// selection match the CPU argmax; graph replay matches direct launches.
void mode_contracts(Engine& engine)
{
    EngineOptions baseline;
    engine.set_options(baseline);
    const Trace reference = scenario(engine, false);
    for (auto attention : {AttentionKernel::naive, AttentionKernel::fast})
        for (bool fused_norm : {false, true})
            for (auto gemm : {GemmMode::separate, GemmMode::fused, GemmMode::lt, GemmMode::custom}) {
                EngineOptions options;
                options.attention = attention;
                options.fused_norm = fused_norm;
                options.gemm = gemm;
                engine.set_options(options);
                const Trace serial = scenario(engine, false, &reference);
                same_trace(serial, reference, describe(options));
                same_trace(scenario(engine, true, &reference), serial, describe(options) + " with batched prefill");
                for (auto output : {OutputMode::gpu, OutputMode::fused}) {
                    options.output = output;
                    engine.set_options(options);
                    const Trace selected = scenario(engine, true, &reference);
                    for (const auto& row : selected.outputs)
                        check(row.logits.empty(), "GPU selection returned logits");
                    same_trace(selected, serial, describe(options));
                    options.cuda_graphs = true;
                    engine.set_options(options);
                    // Twice: the first run captures each batch size, the second replays.
                    same_trace(scenario(engine, true, &reference), serial, describe(options) + " (capturing)");
                    same_trace(scenario(engine, true, &reference), serial, describe(options) + " (replaying)");
                    options.cuda_graphs = false;
                }
                options.output = OutputMode::cpu;
                std::cout << "passed " << describe(options) << " with every output mode, graphs, batched prefill\n";
            }
    engine.set_options(baseline);
}

// Isolated reference traces are created in a separate Engine before any long
// history is installed. Reuse runs consume reference tokens (teacher forcing).
Trace isolated_trace(Engine& engine, const std::vector<int>& prompt)
{
    Trace trace;
    trace.outputs.push_back(engine.prefill(900, prompt));
    for (int step = 0; step < 3; ++step)
        trace.outputs.push_back(engine.decode_step({900}, {trace.outputs.back().token}).at(0));
    engine.release(900);
    return trace;
}

void cache_contracts(const std::string& model)
{
    const std::vector<std::vector<int>> prompts = {make_prompt(4, 41), make_prompt(17, 42), make_prompt(33, 43)};
    std::vector<Trace> expected;
    Trace graph_reference;
    {
        Engine fresh(model);
        for (const auto& prompt : prompts)
            expected.push_back(isolated_trace(fresh, prompt));
        graph_reference = scenario(fresh, false);
    }
    for (auto attention : {AttentionKernel::naive, AttentionKernel::fast})
        for (bool fusion : {false, true})
            for (bool batched : {false, true}) {
                EngineOptions options;
                options.attention = attention;
                options.fused_rope_cache = fusion;
                Engine dirty(model, options);
                // Lowest free slot assignment guarantees slots 0,1,2 here.
                auto long_a = dirty.prefill(100, make_prompt(512, 80));
                auto long_b = dirty.prefill(101, make_prompt(512, 81));
                auto neighbor = dirty.prefill(102, prompts[2]);
                same_output(neighbor, expected[2].outputs[0], "neighbor before reuse");
                auto advanced = dirty.decode_step({101, 100}, {long_b.token, long_a.token});
                check(advanced.size() == 2, "long-history decode count");
                dirty.release(101);  // slot 1 has 513 tokens, and is NOT cleared
                // New rows map to slots 1 and 3, not row indices 0 and 1.
                std::vector<TokenOutput> first;
                if (batched)
                    first = dirty.prefill_batch({200, 201}, {prompts[0], prompts[1]});
                else
                    first = {dirty.prefill(200, prompts[0]), dirty.prefill(201, prompts[1])};
                for (int row = 0; row < 2; ++row)
                    same_output(first.at(row), expected[row].outputs[0], "long-to-short prefill");
                // Reordered rows plus a live neighbor check both slot isolation
                // and stale tails over several appends, not just first logits.
                for (int step = 1; step <= 3; ++step) {
                    auto outputs = dirty.decode_step({201, 102, 200},
                        {expected[1].outputs[step - 1].token, expected[2].outputs[step - 1].token,
                         expected[0].outputs[step - 1].token});
                    check(outputs.size() == 3, "reuse decode count");
                    same_output(outputs[0], expected[1].outputs[step], "new slot after reuse");
                    same_output(outputs[1], expected[2].outputs[step], "live neighbor during reuse");
                    same_output(outputs[2], expected[0].outputs[step], "short request after long history");
                }
                for (auto id : {100, 102, 200, 201})
                    dirty.release(id);
                std::cout << "passed long-to-short cache reuse attention=" << to_string(attention)
                          << " fusion=" << fusion << " batched_prefill=" << batched << '\n';
            }
    // Capture/replay both variants, then switch back: stale graphs must not
    // survive a fusion option change. GPU selection is required for graphs.
    Engine graphs(model);
    EngineOptions options;
    options.attention = AttentionKernel::fast;
    options.fused_norm = true;
    options.output = OutputMode::gpu;
    options.cuda_graphs = true;
    for (bool fusion : {false, true, false}) {
        options.fused_rope_cache = fusion;
        graphs.set_options(options);
        same_trace(scenario(graphs, true, &graph_reference), graph_reference, "cache fusion graph capture");
        same_trace(scenario(graphs, true, &graph_reference), graph_reference, "cache fusion graph replay");
    }
    std::cout << "passed cache fusion graph capture, replay and option switching\n";
}

void write_steps(Engine& engine, const json& requests, std::ostream& output)
{
    check(requests.is_array() && !requests.empty(), "Requests must be a nonempty JSON list");
    for (const auto& request : requests) {
        auto id = request.at("id").get<RequestId>();
        auto prompt = request.at("prompt_tokens").get<std::vector<int>>();
        int count = request.at("max_new_tokens").get<int>();
        check(count > 0 && prompt.size() + count <= max_sequence_tokens, "Invalid generation length");
        auto teacher = request.value("teacher_tokens", std::vector<int>{});
        check(teacher.empty() || teacher.size() == static_cast<std::size_t>(count - 1),
              "teacher_tokens must have max_new_tokens-1 entries");
        auto result = engine.prefill(id, prompt);
        for (int step = 0; step < count; ++step) {
            valid_output(result);
            output << json({{"id", id}, {"step", step}, {"token", result.token}, {"logits", result.logits}}).dump()
                   << '\n';
            if (step + 1 < count) {
                int token = teacher.empty() ? result.token : teacher[step];
                result = engine.decode_step({id}, {token}).at(0);
            }
        }
        engine.release(id);
    }
}

int main(int argc, char** argv)
{
    try {
        std::string model, input, output;
        bool test_contracts = false, test_modes = false, test_cache = false;
        EngineOptions options;  // --requests uses these; logits stay on the CPU
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto value = [&] {
                check(i + 1 < argc, "missing value for " + arg);
                return std::string(argv[++i]);
            };
            if (arg == "--contracts")
                test_contracts = true;
            else if (arg == "--modes")
                test_modes = true;
            else if (arg == "--cache-contracts")
                test_cache = true;
            else if (arg == "--model")
                model = value();
            else if (arg == "--requests")
                input = value();
            else if (arg == "--output")
                output = value();
            else if (arg == "--fused-norm")
                options.fused_norm = true;
            else if (arg == "--fused-rope-cache")
                options.fused_rope_cache = true;
            else if (arg == "--attention") {
                auto v = value();
                check(v == "naive" || v == "fast", "--attention must be naive or fast");
                options.attention = v == "fast" ? AttentionKernel::fast : AttentionKernel::naive;
            } else if (arg == "--gemm") {
                auto v = value();
                check(v == "separate" || v == "fused" || v == "lt" || v == "custom",
                      "--gemm must be separate, fused, lt, or custom");
                options.gemm = v == "lt"       ? GemmMode::lt
                               : v == "fused"  ? GemmMode::fused
                               : v == "custom" ? GemmMode::custom
                                               : GemmMode::separate;
            } else
                throw std::runtime_error("Usage: engine_contract --model DIR [--contracts] [--modes] [--cache-contracts] OR --requests "
                                         "JSON --output JSONL [--attention naive|fast] [--fused-norm] "
                                         "[--gemm separate|fused|lt|custom] [--fused-rope-cache]");
        }
        check(!model.empty(), "--model is required");
        if (test_contracts || test_modes || test_cache) {
            if (test_cache)
                cache_contracts(model);
            Engine engine(model);
            if (test_contracts) {
                base_contracts(engine);
                EngineOptions optimized{AttentionKernel::fast, true, GemmMode::lt, OutputMode::cpu, false, false};
                engine.set_options(optimized);
                base_contracts(engine);
                std::cout << "passed base contracts, baseline and optimized kernels\n";
            }
            if (test_modes)
                mode_contracts(engine);
            std::cout << "near ties accepted: " << near_ties << '\n';
            std::cout << "{\"status\":\"passed\"}\n";
        } else {
            check(!input.empty() && !output.empty(), "--requests and --output are required");
            check(!std::filesystem::exists(output), "Output already exists; choose a new path");
            std::ifstream requests_file(input);
            check(static_cast<bool>(requests_file), "Cannot open requests file");
            auto requests = json::parse(requests_file);
            std::ofstream result_file(output);
            check(static_cast<bool>(result_file), "Cannot open output file");
            Engine engine(model, options);
            write_steps(engine, requests, result_file);
            check(static_cast<bool>(result_file), "Failed writing output file");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "engine_contract: " << error.what() << '\n';
        return 1;
    }
}
