#include "g4/chat.hpp"
#include "g4/gguf.hpp"
#include "g4/json.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("chat_tool_test failed: ") + msg);
}

void test_json() {
    auto v = g4::parse_json(R"({"b":1,"a":"hello \"world\"\n한글\u0041","arr":[true,false,null,3.5],"obj":{"k":"v"}})");
    require(v.is_object(), "json object");
    require(v.find("b")->as_int() == 1, "json int");
    require(v.find("a")->as_string() == "hello \"world\"\n한글A", "json string + unicode");
    require(v.find("arr")->as_array().size() == 4, "json array size");
    require(v.find("arr")->as_array()[0].as_bool() == true, "json bool true");
    require(v.find("arr")->as_array()[2].is_null(), "json null");
    require(std::fabs(v.find("arr")->as_array()[3].as_double() - 3.5) < 1e-9, "json double");

    const std::string dumped = g4::dump_json(v);
    auto v2 = g4::parse_json(dumped);
    require(g4::dump_json(v2) == dumped, "json roundtrip");

    // Surrogate pair decoding (U+1F600 grinning face).
    auto em = g4::parse_json(R"("\uD83D\uDE00")");
    require(em.as_string() == "\xF0\x9F\x98\x80", "json surrogate pair");
    std::cout << "[PASS] json parser/serializer\n";
}

void test_tool_call_dsl_and_strip() {
    auto tc1 = g4::parse_gemma4_tool_call(
        "call:get_weather{city:<|\"|>Seoul<|\"|>,count:3,metric:true,tags:[<|\"|>now<|\"|>,<|\"|>hourly<|\"|>]}", 7);
    require(tc1.has_value(), "parse_gemma4_tool_call valid");
    require(tc1->id == "call_g4_7", "tool call id");
    require(tc1->name == "get_weather", "tool call name");
    auto args = g4::parse_json(tc1->arguments_json);
    require(args.find("city")->as_string() == "Seoul", "tool arg string");
    require(args.find("count")->as_int() == 3, "tool arg int");
    require(args.find("metric")->as_bool() == true, "tool arg bool");
    require(args.find("tags")->as_array().size() == 2, "tool arg array");
    require(args.find("tags")->as_array()[1].as_string() == "hourly", "tool arg array elem");

    // Nested object with commas and quotes inside string value.
    auto tc2 = g4::parse_gemma4_tool_call(
        "call:search{filter:{q:<|\"|>a, b: {c}<|\"|>,limit:10}}", 0);
    require(tc2.has_value(), "nested dsl parse");
    auto args2 = g4::parse_json(tc2->arguments_json);
    require(args2.find("filter")->find("q")->as_string() == "a, b: {c}", "nested string with delimiters");
    require(args2.find("filter")->find("limit")->as_int() == 10, "nested int");

    // strip_gemma4_thinking
    const std::string stripped = g4::strip_gemma4_thinking("<|channel>thought\nsecret plan\n<channel|>Final answer.");
    require(stripped == "Final answer.", "strip_gemma4_thinking");

    // OpenAI media rejection (text-only contract).
    bool rejected = false;
    try {
        auto bad = g4::parse_json(R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}])");
        (void)g4::parse_openai_messages(bad);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "reject image_url in messages");

    std::cout << "[PASS] tool call DSL + strip_thinking + media rejection\n";
}

void test_model_chat_thinking_budget_and_tools(const std::string& model_path) {
    g4::GgufReader reader(model_path);
    g4::Tokenizer tok(reader);

    // 1. Verify Thinking OFF matches encode_chat_user bit-for-bit.
    {
        std::vector<g4::ChatMessage> msgs{{"user", "Hello world", "", {}, "", ""}};
        g4::ChatTemplateOptions opts;
        opts.enable_thinking = false;
        auto a = g4::encode_gemma4_chat(tok, msgs, opts);
        auto b = tok.encode_chat_user("Hello world");
        require(a == b, "encode_gemma4_chat(thinking=false) matches encode_chat_user");
    }

    // 2. Verify Thinking ON injects <|think|> in system turn and omits empty thought close.
    {
        std::vector<g4::ChatMessage> msgs{
            {"system", "Be concise.", "", {}, "", ""},
            {"user", "What is 17 * 23?", "", {}, "", ""}
        };
        g4::ChatTemplateOptions opts;
        opts.enable_thinking = true;
        auto ids = g4::encode_gemma4_chat(tok, msgs, opts);
        const std::string rendered = tok.decode(ids, g4::DecodePolicy::all_special);
        require(rendered.find("<|turn>system\n<|think|>\nBe concise.<turn|>\n") != std::string::npos,
                "thinking ON system turn with <|think|>");
        require(rendered.ends_with("<|turn>model\n"), "thinking ON leaves thought channel open");
    }

    // 3. Verify Tool Declarations + Tool Call + Tool Response multi-turn encoding.
    {
        auto tools_json = g4::parse_json(R"([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                        },
                        "required": ["city"]
                    }
                }
            }
        ])");
        g4::ChatTemplateOptions opts;
        opts.enable_thinking = false;
        opts.tools = g4::parse_openai_tools(tools_json);

        std::vector<g4::ChatMessage> msgs{
            {"user", "Weather in Seoul?", "", {}, "", ""},
            {"assistant", "", "", {{"call_1", "get_weather", R"({"city":"Seoul","unit":"celsius"})"}}, "", ""},
            {"tool", R"({"temp_c":18,"condition":"sunny"})", "", {}, "call_1", "get_weather"}
        };
        auto ids = g4::encode_gemma4_chat(tok, msgs, opts);
        const std::string rendered = tok.decode(ids, g4::DecodePolicy::all_special);
        require(rendered.find("<|tool>declaration:get_weather{") != std::string::npos, "tool declaration emitted");
        require(rendered.find("<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,unit:<|\"|>celsius<|\"|>}<tool_call|>") != std::string::npos,
                "tool call emitted");
        require(rendered.find("<|tool_response>response:get_weather{condition:<|\"|>sunny<|\"|>,temp_c:18}<tool_response|>") != std::string::npos,
                "tool response emitted");
    }

    // 4. Live GPU tests: Thinking ON, Thinking Budget force-close, Tool Calling, and GPU Penalties.
    g4::ModelOptions mopts;
    mopts.context = 4096;
    mopts.sessions = 2;
    mopts.diagnostic_name = "chat_tool_test";
    mopts.kv_format = g4::KvFormat::f16;
    mopts.paged_kv = true;
    mopts.kv_pool_tokens = 2048;
    mopts.prefill_backend = g4::PrefillBackend::wmma;
    mopts.prefill_chunk = 1024;
    mopts.fast_attention = true;
    mopts.tiled_prefill_attention = true;
    mopts.decode_graph = true;
    mopts.sampling.greedy = true;

    g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);
    g4::Model model(reader, mopts);

    // 4a. Live Thinking ON -> verify model produces reasoning_content AND content.
    {
        std::vector<g4::ChatMessage> msgs{{"user", "What is 17 * 23? Reply with just the number.", "", {}, "", ""}};
        g4::ChatTemplateOptions copts;
        copts.enable_thinking = true;
        auto enc = g4::encode_gemma4_chat(tok, msgs, copts);
        std::vector<uint32_t> prompt(enc.begin(), enc.end());

        model.reset(0);
        uint32_t cur = model.prefill(0, prompt);
        g4::Gemma4OutputParser parser(tok, false);
        for (int step = 0; step < 192; ++step) {
            if (model.is_stop(cur)) break;
            parser.push(g4::TokenId(cur));
            if (step + 1 < 192) cur = model.step(0, cur);
        }
        parser.finish();
        require(parser.saw_thinking(), "live GPU thinking ON entered thought channel");
        require(!parser.full_reasoning().empty(), "live GPU thinking ON produced reasoning_content");
        require(!parser.full_content().empty(), "live GPU thinking ON produced final content");
        require(parser.full_content().find("391") != std::string::npos, "live GPU thinking ON computed 17*23=391");
        std::cout << "[PASS] live GPU thinking ON (reasoning=" << parser.thinking_tokens()
                  << " tok, content=" << parser.full_content() << ")\n";
    }

    // 4b. Live Thinking Budget force-close (budget = 16 tokens).
    {
        std::vector<g4::ChatMessage> msgs{{"user", "Explain why the sky is blue in one sentence.", "", {}, "", ""}};
        g4::ChatTemplateOptions copts;
        copts.enable_thinking = true;
        auto enc = g4::encode_gemma4_chat(tok, msgs, copts);
        std::vector<uint32_t> prompt(enc.begin(), enc.end());

        const g4::TokenId id_close = tok.special_token("<channel|>");
        model.reset(0);
        uint32_t cur = model.prefill(0, prompt);
        g4::Gemma4OutputParser parser(tok, false);
        bool closed_by_budget = false;
        for (int step = 0; step < 128; ++step) {
            if (model.is_stop(cur)) break;
            parser.push(g4::TokenId(cur));
            if (!closed_by_budget && parser.in_thinking() && parser.thinking_tokens() >= 16) {
                closed_by_budget = true;
                (void)model.step(0, cur);
                cur = model.step(0, uint32_t(id_close));
                parser.push(id_close);
                continue;
            }
            if (step + 1 < 128) cur = model.step(0, cur);
        }
        parser.finish();
        require(closed_by_budget, "thinking budget triggered");
        require(parser.thinking_tokens() == 16, "thinking tokens capped exactly at budget=16");
        require(!parser.full_content().empty(), "model generated answer after thinking budget force-close");
        std::cout << "[PASS] live GPU thinking budget (capped at " << parser.thinking_tokens()
                  << " tok, content len=" << parser.full_content().size() << ")\n";
    }

    // 4c. Live Tool Calling -> model emits structured <|tool_call> parsed into JSON arguments.
    {
        auto tools_json = g4::parse_json(R"([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"}
                        },
                        "required": ["city"]
                    }
                }
            }
        ])");
        g4::ChatTemplateOptions copts;
        copts.enable_thinking = false;
        copts.tools = g4::parse_openai_tools(tools_json);
        std::vector<g4::ChatMessage> msgs{
            {"system", "Always use the get_weather tool when asked about weather.", "", {}, "", ""},
            {"user", "What is the current weather in Seoul?", "", {}, "", ""}
        };
        auto enc = g4::encode_gemma4_chat(tok, msgs, copts);
        std::vector<uint32_t> prompt(enc.begin(), enc.end());

        model.reset(0);
        uint32_t cur = model.prefill(0, prompt);
        g4::Gemma4OutputParser parser(tok, false);
        for (int step = 0; step < 64; ++step) {
            if (model.is_stop(cur)) break;
            parser.push(g4::TokenId(cur));
            if (step + 1 < 64) cur = model.step(0, cur);
        }
        parser.finish();
        require(!parser.tool_calls().empty(), "live GPU emitted tool call");
        require(parser.tool_calls()[0].name == "get_weather", "live GPU called get_weather");
        auto args = g4::parse_json(parser.tool_calls()[0].arguments_json);
        require(args.find("city") != nullptr && args.find("city")->as_string().find("Seoul") != std::string::npos,
                "live GPU tool call passed Seoul");
        std::cout << "[PASS] live GPU tool call (" << parser.tool_calls()[0].name
                  << " args=" << parser.tool_calls()[0].arguments_json << ")\n";
    }

    // 4d. Live GPU dynamic sampling & penalties (verify per-session penalty path works in decode graph).
    {
        g4::SamplingOptions sp;
        sp.greedy = false;
        sp.temperature = 0.7f;
        sp.top_k = 64;
        sp.top_p = 0.95f;
        sp.min_p = 0.05f;
        sp.repeat_penalty = 1.15f;
        sp.presence_penalty = 0.2f;
        sp.frequency_penalty = 0.1f;
        sp.repeat_last_n = 64;
        sp.seed = 123;
        model.set_session_sampling(0, sp);

        g4::SamplingOptions sp1;
        sp1.greedy = true;
        model.set_session_sampling(1, sp1);

        auto p0_i = tok.encode_chat_user("Count from 1 to 5.");
        auto p1_i = tok.encode_chat_user("Say hello.");
        std::vector<uint32_t> p0(p0_i.begin(), p0_i.end()), p1(p1_i.begin(), p1_i.end());
        model.reset(0);
        model.reset(1);
        uint32_t t0 = model.prefill(0, p0);
        uint32_t t1 = model.prefill(1, p1);
        for (int step = 0; step < 12; ++step) {
            std::vector<g4::DecodeInput> batch{{0, t0}, {1, t1}};
            auto nxt = model.step_batch(batch);
            t0 = nxt[0];
            t1 = nxt[1];
        }
        std::cout << "[PASS] live GPU mixed per-session penalties + greedy batched decode graph\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_json();
        test_tool_call_dsl_and_strip();
        if (argc > 1) {
            test_model_chat_thinking_budget_and_tools(argv[1]);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
