#include "engine.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace inference;
using json = nlohmann::json;

void check(bool condition, const char* message)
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

void same_output(const TokenOutput& actual, const TokenOutput& expected)
{
    valid_output(actual);
    valid_output(expected);
    check(actual.token == expected.token, "Batching or slot reuse changed the token");
    for (std::size_t i = 0; i < actual.logits.size(); ++i)
        check(std::abs(actual.logits[i] - expected.logits[i]) <= 0.25f + 0.02f * std::abs(expected.logits[i]),
              "Batching or slot reuse changed logits beyond tolerance");
}

void contracts(Engine& engine)
{
    const std::vector<int> short_prompt = {128000, 15043, 11, 1917};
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

    // GPU greedy selection must choose the CPU argmax token.
    engine.set_return_logits(false);
    auto selected_first = engine.prefill(7, long_prompt);
    auto selected_second = engine.decode_step({7}, {selected_first.token}).at(0);
    engine.release(7);
    engine.set_return_logits(true);
    check(selected_first.logits.empty() && selected_second.logits.empty(), "GPU selection returned logits");
    check(selected_first.token == long_first.token && selected_second.token == long_second.token,
          "GPU selection differs from the CPU argmax");

    // Replaying captured decode graphs must match direct kernel launches,
    // including when the batch shrinks to a size captured earlier.
    auto generate = [&](bool graphs) {
        engine.set_return_logits(false);
        engine.set_cuda_graphs(graphs);
        std::vector<RequestId> batch = {40, 41, 42, 43};
        std::vector<int> last, all;
        for (auto id : batch)
            last.push_back(engine.prefill(id, id % 2 ? long_prompt : short_prompt).token);
        for (int step = 0; step < 6; ++step) {
            if (step == 3) {
                engine.release(batch.back());
                batch.pop_back();
                last.pop_back();
            }
            auto outputs = engine.decode_step(batch, last);
            for (std::size_t i = 0; i < outputs.size(); ++i)
                last[i] = outputs[i].token;
            all.insert(all.end(), last.begin(), last.end());
        }
        for (auto id : batch)
            engine.release(id);
        engine.set_cuda_graphs(false);
        engine.set_return_logits(true);
        return all;
    };
    auto direct = generate(false);
    check(generate(true) == direct && generate(true) == direct, "CUDA graph replay changed generated tokens");
    std::cout << "{\"status\":\"passed\"}\n";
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
        bool test_contracts = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--contracts")
                test_contracts = true;
            else if ((arg == "--model" || arg == "--requests" || arg == "--output") && i + 1 < argc) {
                auto value = std::string(argv[++i]);
                if (arg == "--model")
                    model = value;
                else if (arg == "--requests")
                    input = value;
                else
                    output = value;
            } else
                throw std::runtime_error("Usage: engine_contract --model DIR --contracts OR --requests JSON --output JSONL");
        }
        check(!model.empty(), "--model is required");
        if (test_contracts) {
            Engine engine(model);
            contracts(engine);
        } else {
            check(!input.empty() && !output.empty(), "--requests and --output are required");
            check(!std::filesystem::exists(output), "Output already exists; choose a new path");
            std::ifstream requests_file(input);
            check(static_cast<bool>(requests_file), "Cannot open requests file");
            auto requests = json::parse(requests_file);
            std::ofstream result_file(output);
            check(static_cast<bool>(result_file), "Cannot open output file");
            Engine engine(model);
            write_steps(engine, requests, result_file);
            check(static_cast<bool>(result_file), "Failed writing output file");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "engine_contract: " << error.what() << '\n';
        return 1;
    }
}
