#include "g4/chat.hpp"
#include "g4/gguf.hpp"
#include "g4/image.hpp"
#include "g4/json.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"

#include <cmath>
#include <cstdint>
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

std::vector<uint8_t> make_solid_bmp24(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
    const uint32_t row_stride = (w * 3 + 3u) & ~3u;
    const uint32_t img_bytes = row_stride * h;
    const uint32_t file_size = 54u + img_bytes;
    std::vector<uint8_t> out(file_size, 0);
    auto put16 = [&](size_t off, uint16_t v) {
        out[off] = static_cast<uint8_t>(v & 0xffu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    };
    auto put32 = [&](size_t off, uint32_t v) {
        out[off] = static_cast<uint8_t>(v & 0xffu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
        out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xffu);
        out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xffu);
    };
    out[0] = 'B'; out[1] = 'M';
    put32(2, file_size);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, h);
    put16(26, 1);
    put16(28, 24);
    put32(34, img_bytes);
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = out.data() + 54 + size_t(y) * row_stride;
        for (uint32_t x = 0; x < w; ++x) {
            row[3 * x + 0] = b;
            row[3 * x + 1] = g;
            row[3 * x + 2] = r;
        }
    }
    return out;
}

std::string encode_base64_str(const std::vector<uint8_t>& data) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < data.size()) ? data[i + 1] : 0;
        const uint32_t b2 = (i + 2 < data.size()) ? data[i + 2] : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTbl[(v >> 18) & 63]);
        out.push_back(kTbl[(v >> 12) & 63]);
        out.push_back(i + 1 < data.size() ? kTbl[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < data.size() ? kTbl[v & 63] : '=');
    }
    return out;
}

void test_multimodal_image_chat_and_prefix_cache() {
    // 1. Gemma 4 geometry across all 5 official tiers + extreme aspect ratios.
    for (uint32_t tier : {70u, 140u, 280u, 560u, 1120u}) {
        require(g4::is_valid_vision_max_tokens(tier), "valid vision tier");
        for (auto [w, h] : std::vector<std::pair<uint32_t, uint32_t>>{
                 {48, 48}, {640, 480}, {1920, 1080}, {1080, 1920}, {2000, 20}, {20, 2000}}) {
            const auto g = g4::compute_gemma4_image_geometry(w, h, tier);
            require(g.resized_width % 48 == 0 && g.resized_height % 48 == 0, "divisible by 48");
            require(g.soft_token_count >= 1 && g.soft_token_count <= tier, "soft_token_count within tier");
            require(g.patch_count == g.soft_token_count * 9, "patch_count == 9 * soft_token_count");
            require(g.grid_w * g.grid_h == g.patch_count, "grid_w * grid_h == patch_count");
        }
    }
    require(!g4::is_valid_vision_max_tokens(100), "reject invalid vision tier");

    // 2. BMP decode + data URL + 128-bit hash + CHW [-1, 1] patchify + caps.
    const auto bmp_a = make_solid_bmp24(96, 96, 255, 0, 128);
    const auto bmp_b = make_solid_bmp24(96, 96, 254, 0, 128); // Same resolution, different pixel!
    const std::string url_a = "data:image/bmp;base64," + encode_base64_str(bmp_a);
    const std::string url_b = "data:image/bmp;base64," + encode_base64_str(bmp_b);

    const auto dec_a = g4::decode_data_url_image(url_a);
    require(dec_a == bmp_a, "data URL base64 roundtrip");
    const auto info_a = g4::probe_image_bytes(dec_a);
    const auto info_b = g4::probe_image_bytes(bmp_b);
    require(info_a.width == 96 && info_a.height == 96, "probed BMP dimensions");
    require(!info_a.content_hash.is_zero(), "non-zero image content hash");
    require(info_a.content_hash != info_b.content_hash, "same-resolution different images have distinct 128-bit hashes");
    require(info_a.content_hash == g4::compute_image_hash(bmp_a), "deterministic content hash");

    // Check CHW [3, 16, 16] patch layout & [-1, 1] normalization.
    g4::ImagePreprocessOptions popts;
    popts.max_soft_tokens = 280;
    const auto prep_a = g4::preprocess_gemma4_image(dec_a, popts);
    require(prep_a.patches.size() == size_t(prep_a.geometry.patch_count) * 768, "patch float count");
    require(prep_a.pos_x.size() == prep_a.geometry.patch_count && prep_a.pos_y.size() == prep_a.geometry.patch_count,
            "patch 2D positions size");
    const float exp_r = 1.0f;
    const float exp_g = -1.0f;
    const float exp_b = 2.0f * (128.0f / 255.0f) - 1.0f;
    require(std::fabs(prep_a.patches[0] - exp_r) < 1e-4f, "CHW R plane normalized to +1");
    require(std::fabs(prep_a.patches[256] - exp_g) < 1e-4f, "CHW G plane normalized to -1");
    require(std::fabs(prep_a.patches[512] - exp_b) < 1e-4f, "CHW B plane normalized to [-1,1]");

    // Valid 1x1 RGB PNG (255, 0, 128) decode + data:image/png;base64,... + corrupt payload rejection.
    const std::vector<uint8_t> png_1x1 = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
        0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xd0, 0x00,
        0x00, 0x03, 0x81, 0x01, 0x80, 0xa2, 0xad, 0x96, 0x81, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
        0x44, 0xae, 0x42, 0x60, 0x82
    };
    const std::string png_url = "data:image/png;base64," + encode_base64_str(png_1x1);
    const auto png_dec = g4::decode_data_url_image(png_url);
    require(png_dec == png_1x1, "PNG data URL roundtrip");
    const auto png_prep = g4::preprocess_gemma4_image(png_dec, popts);
    require(png_prep.geometry.orig_width == 1 && png_prep.geometry.orig_height == 1, "PNG 1x1 dims");
    require(std::fabs(png_prep.patches[0] - exp_r) < 1e-4f &&
            std::fabs(png_prep.patches[256] - exp_g) < 1e-4f &&
            std::fabs(png_prep.patches[512] - exp_b) < 1e-4f,
            "PNG CHW pixel normalization");
    bool rejected_corrupt = false;
    try {
        const std::vector<uint8_t> junk = {0x00, 0x01, 0x02, 0x03, 0x04};
        (void)g4::probe_image_bytes(junk);
    } catch (const std::invalid_argument&) { rejected_corrupt = true; }
    require(rejected_corrupt, "reject corrupt image header");

    // Exact Pillow 10.2.0 Image.Resampling.BICUBIC reference parity (0-LSB uint8 match)
    // for BOTH upsampling (96x96 -> 384x384) and downsampling (768x768 -> 384x384) at tier=70.
    {
        struct GoldenPx { uint32_t x, y; uint8_t r, g, b; };
        auto check_pillow_bicubic = [&](uint32_t w, uint32_t h, const std::vector<GoldenPx>& pts, const char* label) {
            std::vector<uint8_t> rgb(size_t(w) * h * 3);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t idx = (size_t(y) * w + x) * 3;
                    rgb[idx + 0] = static_cast<uint8_t>(((x * 37u + y * 53u) ^ ((x / 3u) * 255u)) & 255u);
                    rgb[idx + 1] = static_cast<uint8_t>((x * 19u + y * 97u) & 255u);
                    rgb[idx + 2] = static_cast<uint8_t>(((x + y) & 1u) ? 255u : 0u);
                }
            }
            g4::ImagePreprocessOptions o;
            o.max_soft_tokens = 70;
            const auto prep = g4::preprocess_gemma4_rgb(rgb, w, h, o);
            require(prep.geometry.resized_width == 384 && prep.geometry.resized_height == 384, label);
            const uint32_t grid_w = prep.geometry.grid_w;
            for (const auto& gp : pts) {
                const uint32_t gx = gp.x / 16, gy = gp.y / 16;
                const uint32_t px = gp.x % 16, py = gp.y % 16;
                const size_t base = (size_t(gy) * grid_w + gx) * 768 + size_t(py) * 16 + px;
                const float er = 2.0f * (gp.r / 255.0f) - 1.0f;
                const float eg = 2.0f * (gp.g / 255.0f) - 1.0f;
                const float eb = 2.0f * (gp.b / 255.0f) - 1.0f;
                require(std::fabs(prep.patches[base + 0] - er) < 1e-6f &&
                        std::fabs(prep.patches[base + 256] - eg) < 1e-6f &&
                        std::fabs(prep.patches[base + 512] - eb) < 1e-6f, label);
            }
        };
        check_pillow_bicubic(96, 96, {
            {0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {15, 15, 235, 134, 110},
            {16, 17, 181, 201, 85}, {191, 192, 61, 152, 145}, {383, 383, 124, 0, 0}
        }, "Pillow BICUBIC 96->384 upsample exact parity");
        check_pillow_bicubic(768, 768, {
            {0, 0, 52, 76, 125}, {1, 0, 99, 111, 128}, {15, 15, 78, 128, 128},
            {16, 17, 108, 125, 128}, {191, 192, 88, 146, 128}, {383, 383, 110, 88, 125}
        }, "Pillow BICUBIC 768->384 downsample exact parity");

        // Verify ImagePreprocessScratch produces bit-identical output and reuses buffer capacities.
        g4::ImagePreprocessScratch scratch;
        g4::ImageLimits lims;
        g4::preprocess_gemma4_image(dec_a, popts, lims, &scratch);
        require(scratch.patches == prep_a.patches &&
                scratch.pos_x == prep_a.pos_x &&
                scratch.pos_y == prep_a.pos_y &&
                scratch.content_hash == prep_a.content_hash,
                "ImagePreprocessScratch bit-exact parity with preprocess_gemma4_image (call 1)");
        const float* patches_ptr_1 = scratch.patches.data();
        const size_t patches_cap_1 = scratch.patches.capacity();
        g4::preprocess_gemma4_image(png_dec, popts, lims, &scratch);
        require(scratch.patches == png_prep.patches &&
                scratch.pos_x == png_prep.pos_x &&
                scratch.pos_y == png_prep.pos_y,
                "ImagePreprocessScratch bit-exact parity across different image (call 2)");
        g4::preprocess_gemma4_image(dec_a, popts, lims, &scratch);
        require(scratch.patches == prep_a.patches &&
                scratch.patches.data() == patches_ptr_1 &&
                scratch.patches.capacity() == patches_cap_1,
                "ImagePreprocessScratch reuses patch buffer without reallocation");
        scratch.release();
        require(scratch.patches.capacity() == 0 && scratch.resized_rgb.capacity() == 0,
                "ImagePreprocessScratch::release() frees capacities");
    }

    // Security caps: remote URL rejected, pixel cap rejected before decode.
    bool rejected_http = false;
    try { (void)g4::decode_data_url_image("https://example.com/test.png"); }
    catch (const std::invalid_argument&) { rejected_http = true; }
    require(rejected_http, "reject remote HTTP/HTTPS URL");

    bool rejected_cap = false;
    try {
        g4::ImageLimits tiny;
        tiny.max_pixels = 100;
        (void)g4::probe_image_bytes(bmp_a, tiny);
    } catch (const std::invalid_argument&) { rejected_cap = true; }
    require(rejected_cap, "reject image exceeding max_pixels cap");

    // 3. Opt-in parse_openai_messages: default still rejects; allow_images=true parses & enforces caps.
    const std::string req_json_str =
        R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":")" + url_a +
        R"("}},{"type":"text","text":"Describe this image."}]}])";
    const auto req_json = g4::parse_json(req_json_str);
    bool default_rejected = false;
    try { (void)g4::parse_openai_messages(req_json); }
    catch (const std::invalid_argument&) { default_rejected = true; }
    require(default_rejected, "parse_openai_messages default allow_images=false still rejects images");

    const auto mm_msgs = g4::parse_openai_messages(req_json, /*allow_images=*/true, /*vision_max_tokens=*/280);
    require(mm_msgs.size() == 1 && mm_msgs[0].images.size() == 1 && mm_msgs[0].parts.size() == 2,
            "opt-in multimodal message parsed");
    require(mm_msgs[0].parts[0].is_image && !mm_msgs[0].parts[1].is_image, "part ordering preserved");
    require(mm_msgs[0].images[0].info.content_hash == info_a.content_hash, "parsed image hash matches");

    // Audio/video remain rejected even when allow_images=true.
    bool rejected_audio = false;
    try {
        auto audio_json = g4::parse_json(R"([{"role":"user","content":[{"type":"input_audio","data":"AA=="}]}])");
        (void)g4::parse_openai_messages(audio_json, /*allow_images=*/true, 280);
    } catch (const std::invalid_argument&) { rejected_audio = true; }
    require(rejected_audio, "audio remains rejected when allow_images=true");

    // Max images per request cap enforced (explicit cap = 1 rejects 2 images).
    bool rejected_count = false;
    try {
        const std::string two_imgs =
            R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":")" + url_a +
            R"("}},{"type":"image_url","image_url":{"url":")" + url_b + R"("}}]}])";
        g4::ImageLimits lim;
        lim.max_images_per_request = 1;
        (void)g4::parse_openai_messages(g4::parse_json(two_imgs), /*allow_images=*/true, 280, lim);
    } catch (const std::invalid_argument&) { rejected_count = true; }
    require(rejected_count, "max_images_per_request enforced");

    // Default cap supports 10-image requests cleanly (no rejection at 9th/10th image).
    {
        std::string ten_json = R"([{"role":"user","content":[)";
        for (int idx = 0; idx < 10; ++idx) {
            if (idx > 0) ten_json += ",";
            const auto bmp_i = make_solid_bmp24(48, 48, static_cast<uint8_t>(idx * 20), 10, 200);
            ten_json += R"({"type":"image_url","image_url":{"url":"data:image/bmp;base64,)" +
                        encode_base64_str(bmp_i) + R"("}})";
        }
        ten_json += R"(,{"type":"text","text":"Compare all 10 images."}]}])";
        const auto ten_msgs = g4::parse_openai_messages(g4::parse_json(ten_json), /*allow_images=*/true, 280);
        require(ten_msgs.size() == 1 && ten_msgs[0].images.size() == 10 && ten_msgs[0].parts.size() == 11,
                "10-image request parsed cleanly under default ImageLimits");
        for (size_t i = 0; i < 10; ++i) {
            require(!ten_msgs[0].images[i].info.content_hash.is_zero(), "each of 10 images hashed");
            if (i > 0) {
                require(ten_msgs[0].images[i].info.content_hash != ten_msgs[0].images[i - 1].info.content_hash,
                        "distinct images among 10 have distinct hashes");
            }
        }
    }

    // 4. Prefix-cache image-hash isolation & atomic boundary safety.
    std::vector<uint32_t> prompt_t1(320, 42);
    prompt_t1[10] = 255999;
    for (uint32_t k = 11; k < 291; ++k) prompt_t1[k] = 258880;
    prompt_t1[291] = 258882;
    std::vector<uint32_t> prompt_t2 = prompt_t1;
    prompt_t2.insert(prompt_t2.end(), 20, 99);

    const std::vector<g4::CachedImageSpan> img_span_a{{10, 292, info_a.content_hash, 11, 291}};
    const std::vector<g4::CachedImageSpan> img_span_b{{10, 292, info_b.content_hash, 11, 291}};

    // Turn 2 with SAME image A: hits all 320 tokens past EOI (skips BOTH ViT & prefill).
    const uint32_t hit_same = g4::safe_multimodal_prefix_match(prompt_t1, img_span_a, prompt_t2, img_span_a, 339);
    require(hit_same == 320, "same image in Turn 2 hits full prefix past image span");

    // Different same-resolution image B with identical token IDs: NEVER collides -> clamped to BOI (10).
    const uint32_t hit_diff = g4::safe_multimodal_prefix_match(prompt_t1, img_span_a, prompt_t2, img_span_b, 339);
    require(hit_diff == 10, "different same-resolution image clamped before BOI (no cache collision)");

    // Truncation inside image span [10, 292): clamped back to 10 (NEVER cuts inside image span).
    const uint32_t hit_mid = g4::safe_multimodal_prefix_match(prompt_t1, img_span_a, prompt_t2, img_span_a, 150);
    require(hit_mid == 10, "prefix match never truncates inside an image span");

    // Chunk-aligned partial prefix matching (synchronized with coalesced Model::prefill_multimodal):
    // 4a. Short single-chunk Turn 1 (305 <= 1024) -> Turn 2 (340 <= 1024): chunk shape changed
    //     from [0, 305) to [0, 340), so partial hit returns 0 to preserve 100% cold==warm parity.
    const uint32_t chunk_hit_t2 = g4::safe_multimodal_chunk_aligned_prefix(
        prompt_t1, /*cached_prompt_size=*/305, img_span_a, prompt_t2, img_span_a, /*prefill_chunk=*/1024, false);
    require(chunk_hit_t2 == 0, "short coalesced single-chunk prompt returns 0 on shape change");

    // 4b. Multi-chunk prompt (> prefill_chunk=1024) with same image A inside Chunk 0 [0, 1024):
    //     reuses exact coalesced Chunk 0 boundary (1024), skipping BOTH ViT and [0, 1024) prefill!
    std::vector<uint32_t> long_c1(1150, 42);
    long_c1[10] = 255999;
    for (uint32_t k = 11; k < 291; ++k) long_c1[k] = 258880;
    long_c1[291] = 258882;
    std::vector<uint32_t> long_c2 = long_c1;
    long_c2.insert(long_c2.end(), 60, 77);
    const uint32_t chunk_hit_coal = g4::safe_multimodal_chunk_aligned_prefix(
        long_c1, /*cached_prompt_size=*/1150, img_span_a, long_c2, img_span_a, /*prefill_chunk=*/1024, false);
    require(chunk_hit_coal == 1024, "coalesced multi-chunk Turn 2 hits exact chunk 0 boundary (1024)");

    // 4c. Different same-resolution image B inside Chunk 0 [0, 1024): returns 0 (ZERO false hit!).
    const uint32_t chunk_hit_diff = g4::safe_multimodal_chunk_aligned_prefix(
        long_c1, /*cached_prompt_size=*/1150, img_span_a, long_c2, img_span_b, /*prefill_chunk=*/1024, false);
    require(chunk_hit_diff == 0, "different same-resolution image inside coalesced chunk returns 0");

    // 4d. Staged image (280 > prefill_chunk=256) with staging_cap=408: coalesces [0, 408) + 256-tok text blocks!
    const uint32_t chunk_hit_staged = g4::safe_multimodal_chunk_aligned_prefix(
        long_c1, /*cached_prompt_size=*/1150, img_span_a, long_c2, img_span_a, /*prefill_chunk=*/256, false, /*staging_cap=*/408);
    require(chunk_hit_staged == 408 + 512, "staged coalesced chunk + full 256-tok text blocks reused");

    // 4e. Multi-image spanning across chunk boundary (Image 0 at [11, 291), Image 1 at [900, 1180) > 1024):
    //     Chunk 0 clamps strictly before Image 1 at 900; different Image 1 still reuses [0, 900) (Image 0)!
    std::vector<uint32_t> two_toks(1250, 42);
    const std::vector<g4::CachedImageSpan> two_cached{
        {10, 292, info_a.content_hash, 11, 291}, {899, 1181, info_a.content_hash, 900, 1180}};
    const std::vector<g4::CachedImageSpan> two_new{
        {10, 292, info_a.content_hash, 11, 291}, {899, 1181, info_b.content_hash, 900, 1180}};
    const uint32_t hit_two = g4::safe_multimodal_prefix_match(two_toks, two_cached, two_toks, two_new, 1249);
    require(hit_two == 899, "multi-image keeps matching first image and stops before differing second image");
    const uint32_t chunk_hit_two = g4::safe_multimodal_chunk_aligned_prefix(
        two_toks, 1250, two_cached, two_toks, two_new, 1024, false);
    require(chunk_hit_two == 900, "chunk-aligned multi-image keeps coalesced Chunk 0 [0, 900), stops at Image 2 soft_start");

    // 4f. Verify strict MediaKind and grid_h/grid_w checks in safe_multimodal_prefix_match.
    {
        g4::CachedMediaSpan sp_g1{10, 292, info_a.content_hash, 11, 291, g4::MediaKind::image, 16, 18};
        g4::CachedMediaSpan sp_g2{10, 292, info_a.content_hash, 11, 291, g4::MediaKind::image, 18, 16};
        g4::CachedMediaSpan sp_aud{10, 292, info_a.content_hash, 11, 291, g4::MediaKind::audio, 16, 18};
        const uint32_t hit_grid_diff = g4::safe_multimodal_prefix_match(
            prompt_t1, std::span(&sp_g1, 1), prompt_t2, std::span(&sp_g2, 1), 339);
        require(hit_grid_diff == 10, "different grid_h/grid_w must not collide in prefix match");
        const uint32_t hit_kind_diff = g4::safe_multimodal_prefix_match(
            prompt_t1, std::span(&sp_g1, 1), prompt_t2, std::span(&sp_aud, 1), 339);
        require(hit_kind_diff == 10, "different MediaKind must not collide in prefix match");
    }

    // 4g. Qwen4 parse_openai_messages multimodal tier [16, 4096], user+tool images, audio/video fail-closed.
    {
        const std::string qwen_req =
            R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":")" + url_a +
            R"("}},{"type":"text","text":"Describe"}]},)"
            R"({"role":"tool","tool_call_id":"c1","content":[{"type":"image","url":")" + url_b +
            R"("},{"type":"text","text":"crop"}]}])";
        const auto qmsgs = g4::parse_openai_messages(
            g4::parse_json(qwen_req), /*allow_images=*/true, /*vision_max_tokens=*/576, {}, false,
            g4::TokenizerFamily::qwen_bpe);
        require(qmsgs.size() == 2 && qmsgs[0].images.size() == 1 && qmsgs[1].images.size() == 1,
                "Qwen4 parse_openai_messages accepts images in user and tool roles");
        bool bad_tier = false;
        try {
            (void)g4::parse_openai_messages(g4::parse_json(qwen_req), true, 8, {}, false,
                                            g4::TokenizerFamily::qwen_bpe);
        } catch (const std::invalid_argument&) { bad_tier = true; }
        require(bad_tier, "Qwen4 rejects vision_max_tokens < 16");
        bool audio_rej = false;
        try {
            const auto aj = g4::parse_json(R"([{"role":"user","content":[{"type":"input_audio","data":"AA=="}]}])");
            (void)g4::parse_openai_messages(aj, true, 576, {}, false, g4::TokenizerFamily::qwen_bpe);
        } catch (const std::invalid_argument&) { audio_rej = true; }
        require(audio_rej, "Qwen4 rejects input_audio");
        bool video_rej = false;
        try {
            const auto vj = g4::parse_json(R"([{"role":"user","content":[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AA=="}}]}])");
            (void)g4::parse_openai_messages(vj, true, 576, {}, false, g4::TokenizerFamily::qwen_bpe);
        } catch (const std::invalid_argument&) { video_rej = true; }
        require(video_rej, "Qwen4 rejects video_url");
    }

    std::cout << "[PASS] multimodal image decode/preprocess + hash + opt-in chat + prefix-cache safety\n";
}

void test_qwen_chat_offline() {
    require(g4::strip_qwen_thinking("<think>secret</think>answer") == "answer",
            "strip_qwen_thinking strips balanced think block");
    require(g4::strip_qwen_thinking("prefix <think>a</think> mid <think>b</think> suffix") == "prefix  mid  suffix",
            "strip_qwen_thinking strips multiple think blocks");

    auto tc = g4::parse_qwen_tool_call(
        "\n<function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n",
        0);
    require(tc.has_value(), "parse_qwen_tool_call parses XML function block");
    require(tc->name == "get_weather", "parse_qwen_tool_call extracts name");
    auto args = g4::parse_json(tc->arguments_json);
    require(args.find("city") && args.find("city")->as_string() == "Seoul", "parse_qwen_tool_call string param");
    require(args.find("days") && args.find("days")->as_int() == 3, "parse_qwen_tool_call numeric JSON param");
    const auto schema = g4::parse_openai_tools(g4::parse_json(
        R"([{"type":"function","function":{"name":"write","description":"","strict":true,"parameters":{"properties":{"z":{"type":"string"},"a":{"type":"boolean"}}}}}])",
        /*preserve_order=*/true));
    const auto converted = g4::parse_qwen_tool_call(
        "\r\n<function=write>\r\n<parameter=z>\r\n  {\"k\":1} </function> </parameter> \r\n</parameter>\r\n"
        "<parameter=a>\r\n75001\r\n</parameter>\r\n</function>\r\n", 0, schema);
    require(converted.has_value(), "parse Qwen4 parameters with CRLF and embedded markup");
    require(converted->arguments_json == "{\"z\": \"  {\\\"k\\\":1} </function> </parameter> \", \"a\": \"75001\"}",
            "Qwen4 schema preserves exact string bytes, checks JSON type, and retains parameter order");
    require(!g4::parse_qwen_tool_call("<function=write>\n<parameter=z>\npartial\n</function>"),
            "Qwen4 rejects unclosed parameters");
    std::cout << "[PASS] Qwen4 offline thinking strip + tool call XML parser\n";
}

void test_qwen_model_chat_template(const g4::Tokenizer& tok) {
    // 1. Official Qwen4 reasoning_effort values: xhigh, high, low, off.
    const std::vector<g4::ChatMessage> msgs{{"user", "Hello", "", {}, "", ""}};
    for (const char* eff : {"xhigh", "high", "low", "off"}) {
        g4::ChatTemplateOptions opts;
        opts.enable_thinking = (std::string_view(eff) != "off");
        opts.enable_thinking_explicit = true;
        opts.reasoning_effort = eff;
        const auto ids = g4::encode_qwen_chat(tok, msgs, opts);
        const std::string s = tok.decode(ids, g4::DecodePolicy::all_special);
        require(s.find(std::string("Reasoning effort is set to ") + eff + ".") != std::string::npos,
                (std::string("Qwen4 effort header for ") + eff).c_str());
        if (std::string_view(eff) == "off") {
            require(s.ends_with("<|im_start|>assistant\n<think></think>"), "Qwen4 effort=off closes <think>");
            require(!g4::chat_starts_in_thinking(tok, opts), "Qwen4 effort=off does not start in thinking");
        } else {
            require(s.ends_with("<|im_start|>assistant\n<think>"), "Qwen4 thinking effort leaves <think> open");
            require(g4::chat_starts_in_thinking(tok, opts), "Qwen4 thinking effort starts in thinking");
        }
    }

    // 2. Auto-resolution when enable_thinking is not explicitly set (matches Jinja enable_thinking is none).
    {
        g4::ChatTemplateOptions opts;
        opts.enable_thinking = false;
        opts.enable_thinking_explicit = false;
        opts.reasoning_effort = "high";
        const auto ids = g4::encode_qwen_chat(tok, msgs, opts);
        const std::string s = tok.decode(ids, g4::DecodePolicy::all_special);
        require(s.find("Reasoning effort is set to high.") != std::string::npos,
                "omitted enable_thinking allows reasoning_effort=high");
    }

    // 3. Conflict rejection: enable_thinking=true + effort=off, AND explicit enable_thinking=false + effort!=off.
    {
        bool threw = false;
        try {
            g4::ChatTemplateOptions opts;
            opts.enable_thinking = true;
            opts.enable_thinking_explicit = true;
            opts.reasoning_effort = "off";
            (void)g4::encode_qwen_chat(tok, msgs, opts);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "Qwen4 rejects enable_thinking=true with reasoning_effort=off");
    }
    for (const char* eff : {"low", "high", "xhigh"}) {
        bool threw = false;
        try {
            g4::ChatTemplateOptions opts;
            opts.enable_thinking = false;
            opts.enable_thinking_explicit = true;
            opts.reasoning_effort = eff;
            (void)g4::encode_qwen_chat(tok, msgs, opts);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, (std::string("Qwen4 rejects explicit enable_thinking=false with reasoning_effort=") + eff).c_str());
    }

    // 4. preserve_thinking=true retains prior assistant reasoning before last user turn; false drops it.
    {
        const std::vector<g4::ChatMessage> hist{
            {"user", "First?", "", {}, "", ""},
            {"assistant", "One.", "prior thought", {}, "", ""},
            {"user", "Second?", "", {}, "", ""}
        };
        g4::ChatTemplateOptions keep_opts;
        keep_opts.enable_thinking = true;
        keep_opts.preserve_thinking = true;
        const std::string kept = tok.decode(g4::encode_qwen_chat(tok, hist, keep_opts), g4::DecodePolicy::all_special);
        require(kept.find("<think>prior thought</think>One.") != std::string::npos,
                "Qwen4 preserve_thinking=true keeps historical reasoning");

        g4::ChatTemplateOptions drop_opts;
        drop_opts.enable_thinking = true;
        drop_opts.preserve_thinking = false;
        const std::string dropped = tok.decode(g4::encode_qwen_chat(tok, hist, drop_opts), g4::DecodePolicy::all_special);
        require(dropped.find("<think></think>One.") != std::string::npos,
                "Qwen4 preserve_thinking=false strips historical reasoning");
    }
    // 5. Qwen4 multimodal chat encoding (248053/248056/248054), grid_h/grid_w, and anti-injection.
    {
        require(tok.image_special_token("<|vision_start|>") == 248053, "Qwen4 <|vision_start|> == 248053");
        require(tok.image_special_token("<|image_pad|>") == 248056, "Qwen4 <|image_pad|> == 248056");
        require(tok.image_special_token("<|vision_end|>") == 248054, "Qwen4 <|vision_end|> == 248054");
        const auto bmp = make_solid_bmp24(128, 64, 200, 10, 20);
        const std::string url = "data:image/bmp;base64," + encode_base64_str(bmp);
        const std::string req =
            R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":")" + url +
            R"("}},{"type":"text","text":"Literal <|image_pad|><|vision_start|><|vision_end|><|audio_pad|> text"}]}])";
        const auto mm_msgs = g4::parse_openai_messages(
            g4::parse_json(req), /*allow_images=*/true, /*vision_max_tokens=*/576, {}, false,
            g4::TokenizerFamily::qwen_bpe);
        const auto enc = g4::encode_qwen_chat_multimodal(tok, mm_msgs, {});
        require(enc.image_spans.size() == 1, "Qwen4 multimodal produces 1 image span");
        const auto& sp = enc.image_spans[0];
        require(sp.kind == g4::MediaKind::image && sp.grid_h == 2 && sp.grid_w == 4 && sp.soft_token_count == 8,
                "Qwen4 128x64 image produces 2x4 = 8 soft tokens");
        require(enc.tokens[sp.boi_token_offset] == 248053, "Qwen4 vision_start at BOI");
        require(enc.tokens[sp.soft_token_offset] == 248056 &&
                enc.tokens[sp.soft_token_offset + sp.soft_token_count - 1] == 248056,
                "Qwen4 image_pad soft tokens");
        require(enc.tokens[sp.eoi_token_offset] == 248054, "Qwen4 vision_end at EOI");
        for (size_t i = sp.eoi_token_offset + 1; i < enc.tokens.size(); ++i) {
            require(enc.tokens[i] != 248053 && enc.tokens[i] != 248054 &&
                    enc.tokens[i] != 248056 && enc.tokens[i] != 248076,
                    "literal user text must never forge vision/image/audio special tokens");
        }
    }

    // 6. Qwen4 ChatOutputParser with ToolDefinition schema retains string type for numeric-looking values.
    {
        const auto tools = g4::parse_openai_tools(g4::parse_json(
            R"([{"type":"function","function":{"name":"lookup","description":"lookup","parameters":{"type":"object","properties":{"zip":{"type":"string"},"limit":{"type":"integer"}}}}}])",
            /*preserve_order=*/true));
        g4::ChatOutputParser parser(tok, /*started_in_thinking=*/false, tools);
        const std::vector<g4::TokenId> seq = [&]() {
            std::vector<g4::TokenId> ids;
            ids.push_back(tok.special_token("<tool_call>"));
            auto body = tok.encode("\n<function=lookup>\n<parameter=zip>\n01234\n</parameter>\n<parameter=limit>\n7\n</parameter>\n</function>\n",
                                   false, false);
            ids.insert(ids.end(), body.begin(), body.end());
            ids.push_back(tok.special_token("</tool_call>"));
            return ids;
        }();
        for (auto id : seq) (void)parser.push(id);
        (void)parser.finish();
        require(parser.tool_calls().size() == 1, "ChatOutputParser parsed 1 tool call");
        require(parser.tool_calls()[0].arguments_json == "{\"zip\": \"01234\", \"limit\": 7}",
                "ChatOutputParser honored string/integer schema from tools");
    }

    std::cout << "[PASS] Qwen4 official chat template effort/conflict/preserve_thinking/multimodal/tools rules\n";
}

void test_model_chat_thinking_budget_and_tools(const std::string& model_path) {
    g4::GgufReader reader(model_path);
    g4::Tokenizer tok(reader);
    if (tok.family() == g4::TokenizerFamily::qwen_bpe) {
        test_qwen_model_chat_template(tok);
        return;
    }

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

    // 3b. Verify opt-in multimodal image special tokens & chat encoding (while special_token() still rejects).
    {
        bool special_rejected = false;
        try { (void)tok.special_token("<|image|>"); }
        catch (const std::runtime_error&) { special_rejected = true; }
        require(special_rejected, "Tokenizer::special_token still rejects <|image|>");
        require(tok.image_special_token("<|image>") == 255999, "BOI token ID 255999");
        require(tok.image_special_token("<|image|>") == 258880, "soft image token ID 258880");
        require(tok.image_special_token("<image|>") == 258882, "EOI token ID 258882");

        const auto bmp = make_solid_bmp24(96, 96, 12, 34, 56);
        const std::string url = "data:image/bmp;base64," + encode_base64_str(bmp);
        const auto req = g4::parse_json(
            R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":")" + url +
            R"("}},{"type":"text","text":"What color?"}]}])");
        auto mm_msgs = g4::parse_openai_messages(req, /*allow_images=*/true, /*vision_max_tokens=*/70);
        bool text_only_encode_rejected = false;
        try { (void)g4::encode_gemma4_chat(tok, mm_msgs); }
        catch (const std::invalid_argument&) { text_only_encode_rejected = true; }
        require(text_only_encode_rejected, "encode_gemma4_chat rejects image messages");

        const auto enc = g4::encode_gemma4_chat_multimodal(tok, mm_msgs);
        require(enc.image_spans.size() == 1, "one encoded image span");
        const auto& sp = enc.image_spans[0];
        require(sp.soft_token_count == mm_msgs[0].images[0].geometry.soft_token_count, "soft token count matches geometry");
        require(enc.tokens[sp.boi_token_offset] == 255999, "BOI emitted at span start");
        require(enc.tokens[sp.soft_token_offset] == 258880 &&
                enc.tokens[sp.soft_token_offset + sp.soft_token_count - 1] == 258880,
                "soft image tokens emitted");
        require(enc.tokens[sp.eoi_token_offset] == 258882, "EOI emitted after soft tokens");
        require(sp.atomic_end() == sp.boi_token_offset + sp.soft_token_count + 2, "atomic span is N_soft + 2");
        std::cout << "[PASS] checkpoint multimodal chat token emission (N_soft=" << sp.soft_token_count << ")\n";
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
        test_qwen_chat_offline();
        test_multimodal_image_chat_and_prefix_cache();
        if (argc > 1) {
            test_model_chat_thinking_budget_and_tools(argv[1]);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
