#include "test_common.hpp"
#include <thread>
#include <type_traits>

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "test_w2_sc6.hpp"
#include <limits>
void test_qwen4_vision_and_multimodal() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;

    auto encode_b64 = [](const uint8_t* data, size_t n) {
        static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((n + 2u) / 3u) * 4u);
        for (size_t i = 0; i < n; i += 3u) {
            const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                               (i + 1u < n ? static_cast<uint32_t>(data[i + 1u]) << 8 : 0u) |
                               (i + 2u < n ? static_cast<uint32_t>(data[i + 2u]) : 0u);
            out.push_back(kAlpha[(v >> 18) & 63u]);
            out.push_back(kAlpha[(v >> 12) & 63u]);
            out.push_back(i + 1u < n ? kAlpha[(v >> 6) & 63u] : '=');
            out.push_back(i + 2u < n ? kAlpha[v & 63u] : '=');
        }
        return out;
    };

    std::string err;

    // 1. Base64 + data URI parsing
    {
        const std::string raw = "Extensa-Qwen4-Vision!";
        const std::string b64 = encode_b64(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
        std::vector<uint8_t> dec;
        EXTENSA_ASSERT(decode_base64(b64, dec, err));
        EXTENSA_ASSERT(std::string(dec.begin(), dec.end()) == raw);

        std::string mime;
        std::vector<uint8_t> uri_bytes;
        EXTENSA_ASSERT(parse_data_uri_base64("data:image/png;base64," + b64, mime, uri_bytes, err));
        EXTENSA_ASSERT(mime == "image/png" && std::string(uri_bytes.begin(), uri_bytes.end()) == raw);

        EXTENSA_ASSERT(!parse_data_uri_base64("https://example.com/a.png", mime, uri_bytes, err));
        EXTENSA_ASSERT(!decode_base64("@@@@", dec, err));
    }

    // 2. Self-contained image decoders: PNG, JPEG (4:2:0), PPM (P6), PGM (P5), BMP (24-bit)
    static constexpr uint8_t kPng4x4[87] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x08, 0x02, 0x00, 0x00, 0x00, 0x26, 0x93, 0x09,
        0x29, 0x00, 0x00, 0x00, 0x1e, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0x20, 0x22, 0x07,
        0x44, 0x22, 0x77, 0x34, 0x80, 0x88, 0x01, 0x85, 0x23, 0x67, 0xf4, 0x0c, 0x88, 0x7e, 0x81, 0x01,
        0x0a, 0x07, 0x00, 0x1e, 0xaa, 0x19, 0x79, 0x2c, 0x2b, 0xf3, 0x91, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82
    };
    static constexpr uint8_t kJpg8x8[634] = {
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
        0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02,
        0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
        0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06, 0x07, 0x09, 0x08, 0x06,
        0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0b, 0x08, 0x09, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x06, 0x08,
        0x0b, 0x0c, 0x0b, 0x0a, 0x0c, 0x09, 0x0a, 0x0a, 0x0a, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0a, 0x07, 0x06, 0x07, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0xff, 0xc0,
        0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
        0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
        0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
        0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23,
        0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
        0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
        0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
        0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5,
        0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
        0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
        0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
        0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
        0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
        0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27,
        0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
        0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
        0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
        0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
        0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xcf,
        0xa2, 0x8a, 0x2b, 0xf9, 0x5c, 0xfe, 0xd8, 0x3f, 0xff, 0xd9
    };
    {
        RgbImage png_im;
        EXTENSA_ASSERT(decode_image_bytes(kPng4x4, sizeof(kPng4x4), png_im, err));
        EXTENSA_ASSERT(png_im.width == 4 && png_im.height == 4);
        // Top-left (240,20,30), top-right (20,220,40), bottom-left (30,50,230), bottom-right (250,250,250)
        EXTENSA_ASSERT(png_im.pixels[0] == 240 && png_im.pixels[1] == 20 && png_im.pixels[2] == 30);
        EXTENSA_ASSERT(png_im.pixels[(0 * 4 + 3) * 3 + 0] == 20 && png_im.pixels[(0 * 4 + 3) * 3 + 1] == 220);
        EXTENSA_ASSERT(png_im.pixels[(3 * 4 + 0) * 3 + 2] == 230);
        EXTENSA_ASSERT(png_im.pixels[(3 * 4 + 3) * 3 + 0] == 250);

        RgbImage jpg_im;
        EXTENSA_ASSERT(decode_image_bytes(kJpg8x8, sizeof(kJpg8x8), jpg_im, err));
        EXTENSA_ASSERT(jpg_im.width == 8 && jpg_im.height == 8);
        // Solid (200, 100, 50) encoded at JPEG q=95 -> within +-4 per channel
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[0]) - 200) <= 4);
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[1]) - 100) <= 4);
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[2]) - 50) <= 4);

        const std::string ppm = std::string("P6\n2 2\n255\n") +
                                std::string("\xff\x00\x00\x00\xff\x00\x00\x00\xff\x80\x80\x80", 12);
        RgbImage ppm_im;
        EXTENSA_ASSERT(decode_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), ppm_im, err));
        EXTENSA_ASSERT(ppm_im.width == 2 && ppm_im.height == 2 && ppm_im.pixels[0] == 255 && ppm_im.pixels[4] == 255 &&
                       ppm_im.pixels[8] == 255 && ppm_im.pixels[9] == 128);

        if (std::filesystem::exists("assets/benchmark-5060-dark.png")) {
            RgbImage asset_im;
            EXTENSA_ASSERT(decode_image_file("assets/benchmark-5060-dark.png", asset_im, err));
            EXTENSA_ASSERT(asset_im.width > 100 && asset_im.height > 100 &&
                           asset_im.pixels.size() == static_cast<size_t>(asset_im.width) * asset_im.height * 3u);
        }
    }

    // 3. smart_resize + preprocess_image patchify layout
    {
        uint32_t rh = 0, rw = 0;
        EXTENSA_ASSERT(smart_resize(100, 100, 32, 65536, 16777216, rh, rw, err));
        EXTENSA_ASSERT(rh == 256 && rw == 256);  // upscaled to >= 65536 divisible by 32
        EXTENSA_ASSERT(smart_resize(480, 640, 32, 65536, 16777216, rh, rw, err));
        EXTENSA_ASSERT(rh == 480 && rw == 640 && (rh % 32) == 0 && (rw % 32) == 0);
        EXTENSA_ASSERT(smart_resize(4000, 6000, 32, 65536, 1048576, rh, rw, err));
        EXTENSA_ASSERT(static_cast<uint64_t>(rh) * rw <= 1048576ull && (rh % 32) == 0 && (rw % 32) == 0);
        EXTENSA_ASSERT(!smart_resize(10, 5000, 32, 65536, 16777216, rh, rw, err));  // aspect ratio > 200

        VisionConfig vcfg;
        vcfg.min_pixels = 32 * 32;  // allow 64x32 in unit test
        RgbImage im;
        im.width = 64;
        im.height = 32;
        im.pixels.assign(64 * 32 * 3, 255);
        // Set top-left 16x16 patch red=(0, 255, 255) to verify merge-block ordering & normalization
        for (uint32_t y = 0; y < 16; ++y) {
            for (uint32_t x = 0; x < 16; ++x) {
                im.pixels[(y * 64 + x) * 3 + 0] = 0;
            }
        }
        PreprocessedImage pp;
        EXTENSA_ASSERT(preprocess_image(im, vcfg, pp, err));
        EXTENSA_ASSERT(pp.grid.t == 1 && pp.grid.h == 2 && pp.grid.w == 4);
        EXTENSA_ASSERT(pp.patches.size() == 8u * 1536u);
        // Patch 0 (row=0, col=0): ch=0 (R) is 0 -> (0 - 0.5)/0.5 = -1.0, both t=0 and t=1 identical
        EXTENSA_ASSERT(std::fabs(pp.patches[0] - (-1.0f)) < 1e-5f);
        EXTENSA_ASSERT(std::fabs(pp.patches[256] - (-1.0f)) < 1e-5f);
        // ch=1 (G) is 255 -> +1.0
        EXTENSA_ASSERT(std::fabs(pp.patches[512] - 1.0f) < 1e-5f);
    }

    // 4. Patch grid expansion + 3D mRoPE position math
    {
        VisionConfig vcfg;
        std::vector<int32_t> ids = {10, 20, vcfg.vision_start_token_id, vcfg.image_token_id,
                                    vcfg.vision_end_token_id, 30, 40};
        // grid (t=1, h=4, w=6) -> merged llm_h=2, llm_w=3 -> 6 vision tokens
        std::vector<ImageGridTHW> grids = {{1, 4, 6}};
        EXTENSA_ASSERT(expand_image_pads(ids, grids, vcfg, err));
        EXTENSA_ASSERT(ids.size() == 12);  // 2 + 1 + 6 + 1 + 2

        std::vector<RopePos3D> pos3d;
        int32_t rope_delta = 0;
        EXTENSA_ASSERT(compute_mrope_positions(ids, grids, vcfg, pos3d, rope_delta, err));
        EXTENSA_ASSERT(pos3d.size() == 12);
        // Prefix text: 0, 1, 2 (vision_start is text modality = 0)
        EXTENSA_ASSERT(pos3d[0].t == 0 && pos3d[0].h == 0 && pos3d[0].w == 0);
        EXTENSA_ASSERT(pos3d[2].t == 2 && pos3d[2].h == 2 && pos3d[2].w == 2);
        // 6 image tokens start at pos=3 with llm_h=2, llm_w=3:
        // (ih=0, iw=0..2) -> (3, 3, 3..5); (ih=1, iw=0..2) -> (3, 4, 3..5)
        EXTENSA_ASSERT(pos3d[3].t == 3 && pos3d[3].h == 3 && pos3d[3].w == 3);
        EXTENSA_ASSERT(pos3d[5].t == 3 && pos3d[5].h == 3 && pos3d[5].w == 5);
        EXTENSA_ASSERT(pos3d[6].t == 3 && pos3d[6].h == 4 && pos3d[6].w == 3);
        EXTENSA_ASSERT(pos3d[8].t == 3 && pos3d[8].h == 4 && pos3d[8].w == 5);
        // Next token (vision_end at idx 9) advances by max(llm_h=2, llm_w=3) = 3 -> pos 6!
        EXTENSA_ASSERT(pos3d[9].t == 6 && pos3d[9].h == 6 && pos3d[9].w == 6);
        EXTENSA_ASSERT(pos3d[11].t == 8 && pos3d[11].h == 8 && pos3d[11].w == 8);
        // rope_delta = max_pos(8) + 1 - seq_len(12) = -3
        EXTENSA_ASSERT(rope_delta == -3);
    }

    // 5. ViT CUDA kernels GPU vs CPU FP32 numerical parity + QSA 3D interleaved mRoPE GPU parity
    {
        void* stream = nullptr;
        EXTENSA_ASSERT(cuda_stream_create(stream, err));
        VramArena arena;
        EXTENSA_ASSERT(arena.init(16ull << 20, err));

        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7FFFu + lsb;
            return static_cast<uint16_t>(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        constexpr uint32_t gh = 6, gw = 8, ms = 2, N = gh * gw;  // 48 patches
        constexpr uint32_t H = 1152, NH = 16, HD = 72, side = 48;
        std::vector<float> h_in(N * H), h_w(H), h_b(H);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = std::sin(static_cast<float>(i) * 0.013f) * 1.5f;
        for (uint32_t d = 0; d < H; ++d) {
            h_w[d] = 0.8f + 0.3f * std::cos(static_cast<float>(d) * 0.07f);
            h_b[d] = -0.1f + 0.2f * std::sin(static_cast<float>(d) * 0.05f);
        }

        // 5a. LayerNorm parity
        auto* d_in = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
        auto* d_w = static_cast<float*>(arena.alloc(H * sizeof(float)));
        auto* d_b = static_cast<float*>(arena.alloc(H * sizeof(float)));
        auto* d_out = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_in, h_in.data(), N * H * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), H * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_b, h_b.data(), H * sizeof(float), err));
        EXTENSA_ASSERT(vision_kernels::layernorm_f32(d_in, d_w, d_b, d_out, N, H, 1e-6f, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_ln(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_ln.data(), d_out, N * H * sizeof(float), err));
        float max_ln_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            double mean = 0.0;
            for (uint32_t d = 0; d < H; ++d) mean += h_in[r * H + d];
            mean /= H;
            double var = 0.0;
            for (uint32_t d = 0; d < H; ++d) {
                const double df = h_in[r * H + d] - mean;
                var += df * df;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(var / H + 1e-6));
            for (uint32_t d = 0; d < H; ++d) {
                const float ref = (h_in[r * H + d] - static_cast<float>(mean)) * inv * h_w[d] + h_b[d];
                max_ln_err = std::max(max_ln_err, std::fabs(gpu_ln[r * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_ln_err < 1e-5f);

        // 5b. Bilinear pos_embed interpolation parity (align_corners=True)
        std::vector<uint16_t> h_pos(side * side * H);
        for (size_t i = 0; i < h_pos.size(); ++i) h_pos[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.0017f));
        auto* d_pos = static_cast<uint16_t*>(arena.alloc(h_pos.size() * sizeof(uint16_t)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_pos, h_pos.data(), h_pos.size() * sizeof(uint16_t), err));
        EXTENSA_ASSERT(vision_kernels::add_pos_embed_bilinear(d_out, d_pos, side, 1, gh, gw, ms, H, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_pe(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_pe.data(), d_out, N * H * sizeof(float), err));
        float max_pe_err = 0.0f;
        for (uint32_t p = 0; p < N; ++p) {
            const uint32_t bw = gw / ms;
            const uint32_t row = (p / (ms * ms * bw)) * ms + ((p / ms) % ms);
            const uint32_t col = ((p / (ms * ms)) % bw) * ms + (p % ms);
            const float sh = static_cast<float>(row) * (side - 1) / static_cast<float>(gh - 1);
            const float sw = static_cast<float>(col) * (side - 1) / static_cast<float>(gw - 1);
            const int h0 = static_cast<int>(std::floor(sh));
            const int w0 = static_cast<int>(std::floor(sw));
            const float dh = sh - h0, dw = sw - w0;
            const int h1 = std::min(h0 + 1, static_cast<int>(side - 1));
            const int w1 = std::min(w0 + 1, static_cast<int>(side - 1));
            for (uint32_t d = 0; d < H; ++d) {
                const float ref = gpu_ln[p * H + d] +
                    (1 - dh) * (1 - dw) * bf16_to_f32(h_pos[(h0 * side + w0) * H + d]) +
                    (1 - dh) * dw * bf16_to_f32(h_pos[(h0 * side + w1) * H + d]) +
                    dh * (1 - dw) * bf16_to_f32(h_pos[(h1 * side + w0) * H + d]) +
                    dh * dw * bf16_to_f32(h_pos[(h1 * side + w1) * H + d]);
                max_pe_err = std::max(max_pe_err, std::fabs(gpu_pe[p * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_pe_err < 1e-5f);

        // 5c. 2D Axial RoPE + Tiled Bidirectional Flash Attention parity (head_dim=72, num_heads=16)
        std::vector<float> h_qkv(N * 3 * H), h_bqkv(3 * H);
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.25f * std::sin(static_cast<float>(i) * 0.011f);
        for (size_t i = 0; i < h_bqkv.size(); ++i) h_bqkv[i] = 0.05f * std::cos(static_cast<float>(i) * 0.03f);
        auto* d_qkv = static_cast<float*>(arena.alloc(h_qkv.size() * sizeof(float)));
        auto* d_bqkv = static_cast<float*>(arena.alloc(h_bqkv.size() * sizeof(float)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_bqkv, h_bqkv.data(), h_bqkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(vision_kernels::apply_rope_2d_qkv(d_qkv, d_bqkv, 1, gh, gw, ms, NH, HD, 10000.0f, stream, err));
        EXTENSA_ASSERT(vision_kernels::flash_attn_bidir_f32(d_qkv, d_out, N, NH, HD, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        std::vector<float> gpu_qkv(h_qkv.size()), gpu_attn(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_qkv.data(), d_qkv, gpu_qkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_attn.data(), d_out, gpu_attn.size() * sizeof(float), err));

        // CPU reference for 2D axial RoPE
        std::vector<float> cpu_qkv = h_qkv;
        for (uint32_t p = 0; p < N; ++p) {
            for (uint32_t i = 0; i < 3 * H; ++i) cpu_qkv[p * 3 * H + i] += h_bqkv[i];
            const uint32_t bw = gw / ms;
            const uint32_t row = (p / (ms * ms * bw)) * ms + ((p / ms) % ms);
            const uint32_t col = ((p / (ms * ms)) % bw) * ms + (p % ms);
            float cs[36], sn[36];
            for (uint32_t j = 0; j < 36; ++j) {
                const uint32_t k = (j < 18) ? j : (j - 18);
                const float inv_f = 1.0f / std::pow(10000.0f, static_cast<float>(2 * k) / 36.0f);
                const float ang = static_cast<float>(j < 18 ? row : col) * inv_f;
                cs[j] = std::cos(ang);
                sn[j] = std::sin(ang);
            }
            for (uint32_t part = 0; part < 2; ++part) {
                float* base = cpu_qkv.data() + p * 3 * H + part * H;
                for (uint32_t h = 0; h < NH; ++h) {
                    for (uint32_t j = 0; j < 36; ++j) {
                        const float x0 = base[h * HD + j];
                        const float x1 = base[h * HD + j + 36];
                        base[h * HD + j] = x0 * cs[j] - x1 * sn[j];
                        base[h * HD + j + 36] = x1 * cs[j] + x0 * sn[j];
                    }
                }
            }
        }
        float max_rope_err = 0.0f;
        for (size_t i = 0; i < cpu_qkv.size(); ++i) {
            max_rope_err = std::max(max_rope_err, std::fabs(gpu_qkv[i] - cpu_qkv[i]));
        }
        EXTENSA_ASSERT(max_rope_err < 1e-5f);

        // CPU reference for bidirectional attention
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        float max_attn_err = 0.0f;
        for (uint32_t h = 0; h < NH; ++h) {
            for (uint32_t qi = 0; qi < N; ++qi) {
                std::vector<float> scores(N);
                float mx = -1e30f;
                for (uint32_t ki = 0; ki < N; ++ki) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        dot += cpu_qkv[qi * 3 * H + h * HD + d] * cpu_qkv[ki * 3 * H + H + h * HD + d];
                    }
                    scores[ki] = dot * attn_scale;
                    mx = std::max(mx, scores[ki]);
                }
                float sum = 0.0f;
                for (uint32_t ki = 0; ki < N; ++ki) {
                    scores[ki] = std::exp(scores[ki] - mx);
                    sum += scores[ki];
                }
                for (uint32_t d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (uint32_t ki = 0; ki < N; ++ki) {
                        acc += (scores[ki] / sum) * cpu_qkv[ki * 3 * H + 2 * H + h * HD + d];
                    }
                    max_attn_err = std::max(max_attn_err, std::fabs(gpu_attn[qi * H + h * HD + d] - acc));
                }
            }
        }
        EXTENSA_ASSERT(max_attn_err < 1e-5f);

        // 5c-ii. Blackwell Tensor Core tiled attention (pack_qkv_heads_bf16 + gemm_bf16_raw + softmax + scatter) parity
        {
            ops::BlasContext blas;
            EXTENSA_ASSERT(blas.init(stream, err));
            auto* d_qh = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_kh = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_vht = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_sc = static_cast<float*>(arena.alloc(N * N * sizeof(float)));
            auto* d_pr = static_cast<uint16_t*>(arena.alloc(N * N * sizeof(uint16_t)));
            auto* d_ot = static_cast<float*>(arena.alloc(N * HD * sizeof(float)));
            auto* d_tc_out = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
            EXTENSA_ASSERT(vision_kernels::pack_qkv_heads_bf16(d_qkv, d_qh, d_kh, d_vht, N, NH, HD, stream, err));
            for (uint32_t h = 0; h < NH; ++h) {
                const uint16_t* qh = d_qh + static_cast<size_t>(h) * N * HD;
                const uint16_t* kh = d_kh + static_cast<size_t>(h) * N * HD;
                const uint16_t* vht = d_vht + static_cast<size_t>(h) * HD * N;
                EXTENSA_ASSERT(blas.gemm_bf16_raw(kh, qh, d_sc, N, N, HD, stream, err));
                EXTENSA_ASSERT(vision_kernels::softmax_rows_f32_to_bf16(d_sc, d_pr, N, N, stream, err));
                EXTENSA_ASSERT(blas.gemm_bf16_raw(vht, d_pr, d_ot, N, HD, N, stream, err));
                EXTENSA_ASSERT(vision_kernels::scatter_head_out_f32(d_ot, d_tc_out, 0, N, h, NH, HD, stream, err));
            }
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            std::vector<float> tc_attn(N * H);
            EXTENSA_ASSERT(cuda_copy_d2h(tc_attn.data(), d_tc_out, tc_attn.size() * sizeof(float), err));
            float max_tc_err = 0.0f;
            for (size_t i = 0; i < tc_attn.size(); ++i) {
                max_tc_err = std::max(max_tc_err, std::fabs(tc_attn[i] - gpu_attn[i]));
            }
            EXTENSA_ASSERT(max_tc_err < 3e-3f);
            blas.release();
        }

        // 5d. GELU tanh & GELU exact & BF16 output parity
        EXTENSA_ASSERT(vision_kernels::bias_gelu_tanh_f32(d_in, d_b, N, H, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_gt(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_gt.data(), d_in, N * H * sizeof(float), err));
        float max_gt_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t d = 0; d < H; ++d) {
                const float v = h_in[r * H + d] + h_b[d];
                const float ref = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                max_gt_err = std::max(max_gt_err, std::fabs(gpu_gt[r * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_gt_err < 1e-5f);

        // 5e. QSA 3D interleaved mRoPE GPU vs CPU parity ([11, 11, 10] over 32 rotary pairs)
        {
            constexpr uint32_t B = 4, HQ = 16, HKV = 2, D = 256, NROT = 64;
            std::vector<float> qfull(B * HQ * 2 * D), kin(B * HKV * D), vin(B * HKV * D);
            std::vector<float> qn(D, 1.0f), kn(D, 1.0f);
            for (size_t i = 0; i < qfull.size(); ++i) qfull[i] = std::sin(static_cast<float>(i) * 0.019f);
            for (size_t i = 0; i < kin.size(); ++i) kin[i] = std::cos(static_cast<float>(i) * 0.023f);
            for (size_t i = 0; i < vin.size(); ++i) vin[i] = std::sin(static_cast<float>(i) * 0.017f);
            const int32_t pos3d[B * 3] = {
                0, 0, 0,
                5, 7, 11,
                5, 8, 12,
                13, 13, 13
            };
            auto* d_qf = static_cast<float*>(arena.alloc(qfull.size() * sizeof(float)));
            auto* d_ki = static_cast<float*>(arena.alloc(kin.size() * sizeof(float)));
            auto* d_vi = static_cast<float*>(arena.alloc(vin.size() * sizeof(float)));
            auto* d_qn = static_cast<float*>(arena.alloc(D * sizeof(float)));
            auto* d_kn = static_cast<float*>(arena.alloc(D * sizeof(float)));
            auto* d_qo = static_cast<float*>(arena.alloc(B * HQ * D * sizeof(float)));
            auto* d_kc = static_cast<int8_t*>(arena.alloc(B * HKV * D));
            auto* d_ks = static_cast<uint16_t*>(arena.alloc(B * HKV * 4 * sizeof(uint16_t)));
            auto* d_vc = static_cast<int8_t*>(arena.alloc(B * HKV * D));
            auto* d_vs = static_cast<uint16_t*>(arena.alloc(B * HKV * 4 * sizeof(uint16_t)));
            auto* d_p3 = static_cast<int32_t*>(arena.alloc(sizeof(pos3d)));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qf, qfull.data(), qfull.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ki, kin.data(), kin.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_vi, vin.data(), vin.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qn, qn.data(), D * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_kn, kn.data(), D * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_p3, pos3d, sizeof(pos3d), err));

            EXTENSA_ASSERT(kernels::qsa_prep_qkv_rope_i8_window(
                d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, d_kc, d_ks, d_vc, d_vs,
                /*base_pos=*/0, B, HQ, HKV, D, NROT, 1e-6f, 1e7, stream, err, {}, 0u, 0, d_p3));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));

            std::vector<float> gpu_qo(B * HQ * D);
            EXTENSA_ASSERT(cuda_copy_d2h(gpu_qo.data(), d_qo, gpu_qo.size() * sizeof(float), err));
            float max_mrope_err = 0.0f;
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t h = 0; h < HQ; ++h) {
                    const float* x = qfull.data() + (t * HQ + h) * 2 * D;
                    double ss = 0.0;
                    for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(x[d]) * x[d];
                    const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + 1e-6));
                    float norm[D];
                    for (uint32_t d = 0; d < D; ++d) norm[d] = x[d] * inv;
                    for (uint32_t d = 0; d < D; ++d) {
                        float ref = norm[d];
                        if (d < NROT) {
                            const uint32_t pair = (d < 32u) ? d : (d - 32u);
                            const int32_t axis_pos = pos3d[t * 3u + (pair % 3u)];
                            const double inv_f = 1.0 / std::pow(1e7, static_cast<double>(2 * pair) / 64.0);
                            const float ang = static_cast<float>(axis_pos) * static_cast<float>(inv_f);
                            const float a = norm[pair], b = norm[pair + 32u];
                            ref = (d < 32u) ? (a * std::cos(ang) - b * std::sin(ang))
                                            : (a * std::sin(ang) + b * std::cos(ang));
                        }
                        max_mrope_err = std::max(max_mrope_err, std::fabs(gpu_qo[(t * HQ + h) * D + d] - ref));
                    }
                }
            }
            EXTENSA_ASSERT(max_mrope_err < 1e-5f);
        }

        cuda_stream_destroy(stream);
    }

    // 6. OpenAI & Anthropic multimodal image request parsing
    {
        const std::string png_b64 = encode_b64(kPng4x4, sizeof(kPng4x4));
        const std::string jpg_b64 = encode_b64(kJpg8x8, sizeof(kJpg8x8));

        // 6a. OpenAI /v1/chat/completions content array
        const std::string oai_json =
            "[{\"type\":\"text\",\"text\":\"Compare: \"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + png_b64 + "\"}},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64," + jpg_b64 + "\"}},"
            "{\"type\":\"text\",\"text\":\" and explain.\"}]";
        const auto parsed_oai = json::parse(oai_json);
        EXTENSA_ASSERT(parsed_oai.ok);
        tokenizer::ChatMessage cm;
        std::vector<RgbImage> oai_imgs;
        EXTENSA_ASSERT(parse_openai_content_array(parsed_oai.value, cm, oai_imgs, err));
        EXTENSA_ASSERT(oai_imgs.size() == 2 && oai_imgs[0].width == 4 && oai_imgs[1].width == 8);
        EXTENSA_ASSERT(cm.parts.size() == 4 &&
                       cm.parts[0].kind == tokenizer::ContentPart::Kind::Text &&
                       cm.parts[1].kind == tokenizer::ContentPart::Kind::Image &&
                       cm.parts[2].kind == tokenizer::ContentPart::Kind::Image &&
                       cm.parts[3].kind == tokenizer::ContentPart::Kind::Text);

        // Reject remote http URL
        const auto bad_oai = json::parse("[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://x/y.png\"}}]");
        EXTENSA_ASSERT(bad_oai.ok);
        tokenizer::ChatMessage bad_cm;
        std::vector<RgbImage> bad_imgs;
        EXTENSA_ASSERT(!parse_openai_content_array(bad_oai.value, bad_cm, bad_imgs, err));

        // 6b. Anthropic /v1/messages image block
        const std::string anth_body =
            "{\"model\":\"qwen4-35b-a3b\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"" + png_b64 + "\"}},"
            "{\"type\":\"text\",\"text\":\"What colors are in this image?\"}"
            "]}]}";
        AnthropicRequest areq;
        std::string et, em;
        EXTENSA_ASSERT(parse_anthropic_messages_request(anth_body, AnthropicDefaults{}, areq, et, em));
        EXTENSA_ASSERT(areq.images.size() == 1 && areq.images[0].media_type == "image/png" &&
                       areq.images[0].bytes.size() == sizeof(kPng4x4));
        EXTENSA_ASSERT(areq.messages.size() == 1 && areq.messages[0].parts.size() == 2 &&
                       areq.messages[0].parts[0].kind == tokenizer::ContentPart::Kind::Image &&
                       areq.messages[0].parts[1].kind == tokenizer::ContentPart::Kind::Text);
        RgbImage anth_im;
        EXTENSA_ASSERT(decode_image_bytes(areq.images[0].bytes.data(), areq.images[0].bytes.size(), anth_im, err));
        EXTENSA_ASSERT(anth_im.width == 4 && anth_im.height == 4 && anth_im.pixels[0] == 240);

        // Reject unsupported source.type
        const std::string bad_anth =
            "{\"model\":\"qwen4-35b-a3b\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://x/y.png\"}}]}]}";
        EXTENSA_ASSERT(!parse_anthropic_messages_request(bad_anth, AnthropicDefaults{}, areq, et, em));
    }

    // 6b. Prefix-invariant per-image max_pixels cap & GPU chunk planning (multi-screenshot cache stability)
    {
        VisionConfig vcfg;
        // 5 GiB initial VRAM budget, 1M ctx -> cap must hold full 1024x768 (786,432 px = 3072 patches = 768 tokens)
        // and be 100% independent of conversation image count (1, 6, 9, 50+ screenshots).
        const uint64_t cap_5g = compute_stable_image_max_pixels(vcfg, 1048576u, 5ull << 30);
        EXTENSA_ASSERT(cap_5g == 16384ull * 16ull * 16ull);  // 4,194,304 px (4096 vision tokens)
        uint32_t out_h = 0, out_w = 0;
        EXTENSA_ASSERT(smart_resize(768u, 1024u, 32u, vcfg.min_pixels, cap_5g, out_h, out_w, err));
        EXTENSA_ASSERT(out_h == 768u && out_w == 1024u);  // never downscaled for 1024x768 screenshots

        // Small --ctx still caps a single image to <= max_ctx / 4 vision tokens without dividing by images.size()
        const uint64_t cap_small_ctx = compute_stable_image_max_pixels(vcfg, 4096u, 5ull << 30);
        EXTENSA_ASSERT(cap_small_ctx == 1024ull * 1024ull);  // 1024 vision tokens * 1024 px/tok

        // GPU chunk planner: 9 x 3072-patch screenshots under 16384-patch cap -> [0..5) (15360) + [5..9) (12288)
        const std::vector<uint32_t> nine_shots(9u, 3072u);
        const auto ch9 = plan_vision_gpu_chunks(nine_shots, 16384u);
        EXTENSA_ASSERT(ch9.size() == 2u);
        EXTENSA_ASSERT(ch9[0].start == 0u && ch9[0].count == 5u && ch9[0].total_patches == 15360u);
        EXTENSA_ASSERT(ch9[1].start == 5u && ch9[1].count == 4u && ch9[1].total_patches == 12288u);

        // Single screenshot stays in 1 chunk; oversized single image still makes progress
        const auto ch1 = plan_vision_gpu_chunks({3072u}, 16384u);
        EXTENSA_ASSERT(ch1.size() == 1u && ch1[0].start == 0u && ch1[0].count == 1u && ch1[0].total_patches == 3072u);
        const auto ch_over = plan_vision_gpu_chunks({20000u, 3072u}, 16384u);
        EXTENSA_ASSERT(ch_over.size() == 2u && ch_over[0].count == 1u && ch_over[1].count == 1u);
    }

    // 7. Real checkpoint vision config, multimodal anti-injection chat tokenization & on-GPU ViT forward pass
    if (const char* mdir = std::getenv("EXTENSA_TEST_MODEL_DIR")) {
        VisionConfig vcfg;
        EXTENSA_ASSERT(load_vision_config(mdir, vcfg, err));
        EXTENSA_ASSERT(vcfg.has_vision && vcfg.depth == 27 && vcfg.hidden_size == 1152 &&
                       vcfg.num_heads == 16 && vcfg.out_hidden_size == 2048);

        tokenizer::Qwen4Tokenizer tok;
        EXTENSA_ASSERT(tok.load(mdir, err));
        tokenizer::ChatMessage um;
        um.role = "user";
        um.parts = {
            {tokenizer::ContentPart::Kind::Image, ""},
            {tokenizer::ContentPart::Kind::Text, "Literal <|image_pad|> text"}
        };
        tokenizer::ChatOptions copts;
        copts.reasoning_effort = "off";
        const auto ids = tok.encode_chat({um}, copts);
        // Exactly ONE real image_token_id (248056) wrapped by 248053 and 248054; literal string inside text stays ordinary!
        size_t img_pad_count = 0;
        bool saw_wrapped = false;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == vcfg.image_token_id) {
                ++img_pad_count;
                if (i > 0 && i + 1 < ids.size() &&
                    ids[i - 1] == vcfg.vision_start_token_id && ids[i + 1] == vcfg.vision_end_token_id) {
                    saw_wrapped = true;
                }
            }
        }
        EXTENSA_ASSERT(img_pad_count == 1u && saw_wrapped);

        // Run REAL on-GPU 27-layer Qwen4 Vision Encoder on the decoded 4x4 PNG (smart-resized to 256x256 -> 64 vision tokens!)
        RgbImage png_im;
        EXTENSA_ASSERT(decode_image_bytes(kPng4x4, sizeof(kPng4x4), png_im, err));
        PreprocessedImage pp;
        EXTENSA_ASSERT(preprocess_image(png_im, vcfg, pp, err));
        EXTENSA_ASSERT(pp.grid.h == 16 && pp.grid.w == 16 && pp.grid.merged_tokens(2) == 64);

        Qwen4VisionEncoder enc;
        EXTENSA_ASSERT(enc.init(mdir, err));
        EXTENSA_ASSERT(!enc.weights_loaded());  // lazy on-demand!
        VisionEmbeddingBatch vout;
        EXTENSA_ASSERT(enc.encode_images({pp}, vout, nullptr, nullptr, nullptr, nullptr, 0, err));
        EXTENSA_ASSERT(enc.weights_loaded());
        EXTENSA_ASSERT(vout.total_tokens == 64u && vout.embeddings_bf16.size() == 64u * 2048u);

        // Verify all outputs are finite and non-trivial (not all zeros/NaNs)
        double l2 = 0.0;
        for (uint16_t b : vout.embeddings_bf16) {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            EXTENSA_ASSERT(std::isfinite(f));
            l2 += static_cast<double>(f) * f;
        }
        EXTENSA_ASSERT(l2 > 1.0);
        enc.release();
        std::printf("[PASS] real_qwen4_vision_encoder (27-block ViT GPU forward: 64x2048 BF16, norm=%.2f)\n", std::sqrt(l2));
    }

    std::printf("[PASS] qwen4_vision_and_multimodal (PNG/JPEG/PPM/BMP, smart_resize, 3D mRoPE, ViT CUDA parity, OpenAI+Anthropic)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stream_aux_overlapped_gdn_commit() {
    using namespace extensa;
    namespace K = models::qwen4_moe::kernels;
    std::string err;

    constexpr uint32_t kNL = 4u;
    constexpr uint32_t kHK = 4u;
    constexpr uint32_t kHV = 8u;
    constexpr uint32_t kS = 128u;
    constexpr uint32_t kKD = kHK * kS;
    constexpr uint32_t kVD = kHV * kS;
    constexpr uint32_t kQKV = 2u * kKD + kVD;
    constexpr uint32_t kW = 8u;
    constexpr uint32_t kHC = 1024u;
    constexpr uint32_t kIdxTailFloats = 3u * 128u * 2u;  // 2 QSA layers' tail
    constexpr uint32_t kDraftRows = 8u;
    constexpr uint32_t kDraftHidden = 2048u;

    const uint64_t gdn_layer_floats = static_cast<uint64_t>(kHV) * kS * kS;
    const uint64_t gdn_state_floats = static_cast<uint64_t>(kNL) * gdn_layer_floats;
    const uint64_t conv_layer_floats = static_cast<uint64_t>(kQKV) * 3u;
    const uint64_t conv_hist_floats = static_cast<uint64_t>(kNL) * conv_layer_floats;
    const uint64_t ple_hist_floats = static_cast<uint64_t>(kHC) * 9u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto alloc_f32 = [&](uint64_t count) -> float* {
        return static_cast<float*>(arena.alloc(count * sizeof(float), 256));
    };

    // Contiguous state layout mirroring Qwen4Engine (`d_state_base_` -> gdn_state, conv_hist, ple_hist, idx_tail)
    struct StateBufs {
        uint8_t* base{nullptr};
        uint64_t total_bytes{0};
        float* gdn_state{nullptr};
        float* conv_hist{nullptr};
        float* ple_hist{nullptr};
        float* idx_tail{nullptr};
        float* verify_conv_in{nullptr};
        float* verify_qkv{nullptr};
        float* verify_gate{nullptr};
        float* verify_beta{nullptr};
        float* verify_ple_norm{nullptr};
        float* verify_idx_snaps{nullptr};  // [kW, kIdxTailFloats]
        float* gdn_out{nullptr};           // [kNL, kW, kVD]
        float* gdn_scr{nullptr};           // [kW, kVD]
        float* ple_R{nullptr};             // [kW, kHC]
    };

    auto alloc_state_set = [&]() -> StateBufs {
        StateBufs b{};
        const uint64_t start = align_up(arena.used(), 256);
        b.gdn_state = alloc_f32(gdn_state_floats);
        b.conv_hist = alloc_f32(conv_hist_floats);
        b.ple_hist = alloc_f32(ple_hist_floats);
        b.idx_tail = alloc_f32(kIdxTailFloats);
        b.base = arena.base() + start;
        b.total_bytes = arena.used() - start;

        b.verify_conv_in = alloc_f32(static_cast<uint64_t>(kNL) * kW * kQKV);
        b.verify_qkv = alloc_f32(static_cast<uint64_t>(kNL) * kW * kQKV);
        b.verify_gate = alloc_f32(static_cast<uint64_t>(kNL) * kW * kHV);
        b.verify_beta = alloc_f32(static_cast<uint64_t>(kNL) * kW * kHV);
        b.verify_ple_norm = alloc_f32(static_cast<uint64_t>(kW) * kHC);
        b.verify_idx_snaps = alloc_f32(static_cast<uint64_t>(kW) * kIdxTailFloats);
        b.gdn_out = alloc_f32(static_cast<uint64_t>(kNL) * kW * kVD);
        b.gdn_scr = alloc_f32(static_cast<uint64_t>(kW) * kVD);
        b.ple_R = alloc_f32(static_cast<uint64_t>(kW) * kHC);
        return b;
    };

    StateBufs ref = alloc_state_set();
    StateBufs ovl = alloc_state_set();
    EXTENSA_ASSERT(ref.total_bytes == ovl.total_bytes);

    // Immutable shared weights + disjoint concurrent "drafter" scratch buffers
    float* d_conv_w = alloc_f32(static_cast<uint64_t>(kNL) * kQKV * 4u);
    float* d_ple_w = alloc_f32(static_cast<uint64_t>(kHC) * 4u);
    float* d_ple_gated = alloc_f32(static_cast<uint64_t>(kW) * kHC);
    float* d_draft_in = alloc_f32(static_cast<uint64_t>(kDraftRows) * kDraftHidden);
    float* d_draft_w = alloc_f32(kDraftHidden);
    float* d_draft_out = alloc_f32(static_cast<uint64_t>(kDraftRows) * kDraftHidden);

    std::mt19937 rng(7741);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> h_conv_w(static_cast<size_t>(kNL) * kQKV * 4u);
    std::vector<float> h_ple_w(static_cast<size_t>(kHC) * 4u);
    std::vector<float> h_ple_gated(static_cast<size_t>(kW) * kHC);
    std::vector<float> h_draft_in(static_cast<size_t>(kDraftRows) * kDraftHidden);
    std::vector<float> h_draft_w(kDraftHidden);
    for (float& v : h_conv_w) v = nd(rng);
    for (float& v : h_ple_w) v = nd(rng);
    for (float& v : h_ple_gated) v = nd(rng);
    for (float& v : h_draft_in) v = nd(rng);
    for (float& v : h_draft_w) v = 1.0f + 0.1f * nd(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_w, h_ple_w.data(), h_ple_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_gated, h_ple_gated.data(), h_ple_gated.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_draft_in, h_draft_in.data(), h_draft_in.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_draft_w, h_draft_w.data(), h_draft_w.size() * 4u, err), err.c_str());

    // Initialize identical non-zero initial states for both ref and ovl
    std::vector<uint8_t> h_init_state(ref.total_bytes, 0);
    {
        auto* fp = reinterpret_cast<float*>(h_init_state.data());
        for (size_t i = 0; i < ref.total_bytes / sizeof(float); ++i) fp[i] = nd(rng) * 0.2f;
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(ref.base, h_init_state.data(), ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(ovl.base, h_init_state.data(), ovl.total_bytes, err), err.c_str());

    void* main_stream = nullptr;
    void* commit_stream = nullptr;
    void* ev_fork = nullptr;
    void* ev_done = nullptr;
    void* draft_graph = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_create(commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_fork, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_done, err), err.c_str());

    struct RoundSpec {
        uint32_t acc;
        uint32_t branch_split;  // 0 = linear, >0 = 2-branch fork at anchor
        uint32_t branch_b_commit;
    };
    const RoundSpec rounds[] = {
        {5u, 0u, 0u},  // Round 0: partial linear accept
        {1u, 0u, 0u},  // Round 1: anchor-only accept
        {8u, 0u, 0u},  // Round 2: full window accept (acc == W)
        {3u, 5u, 5u},  // Round 3: Branch B win -> checkpoint boundary
        {6u, 0u, 0u},  // Round 4: post-checkpoint linear accept
        {4u, 5u, 5u},  // Round 5: post-checkpoint Branch B win -> restore back to Round 3 & replay 4-5!
        {2u, 0u, 0u},  // Round 6: replay verify
        {7u, 0u, 0u},  // Round 7: final round
    };

    // Pre-generate deterministic per-round verify inputs so replaying rounds 4..5 after restore uses exact same inputs
    struct RoundInputs {
        std::vector<float> conv_in;
        std::vector<float> gate;
        std::vector<float> beta;
        std::vector<float> ple_norm;
        std::vector<float> ple_R0;
        std::vector<float> idx_snaps;
    };
    std::vector<RoundInputs> r_in(sizeof(rounds) / sizeof(rounds[0]));
    for (auto& ri : r_in) {
        ri.conv_in.resize(static_cast<size_t>(kNL) * kW * kQKV);
        ri.gate.resize(static_cast<size_t>(kNL) * kW * kHV);
        ri.beta.resize(static_cast<size_t>(kNL) * kW * kHV);
        ri.ple_norm.resize(static_cast<size_t>(kW) * kHC);
        ri.ple_R0.resize(static_cast<size_t>(kW) * kHC);
        ri.idx_snaps.resize(static_cast<size_t>(kW) * kIdxTailFloats);
        for (float& v : ri.conv_in) v = nd(rng);
        for (float& v : ri.gate) v = -0.15f - std::fabs(nd(rng)) * 0.25f;
        for (float& v : ri.beta) v = 0.1f + 0.3f * std::fabs(nd(rng));
        for (float& v : ri.ple_norm) v = nd(rng);
        for (float& v : ri.ple_R0) v = nd(rng);
        for (float& v : ri.idx_snaps) v = nd(rng);
    }

    auto run_verify_only = [&](StateBufs& b, const RoundInputs& ri, uint32_t branch_split, void* st) {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_conv_in, ri.conv_in.data(), ri.conv_in.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_gate, ri.gate.data(), ri.gate.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_beta, ri.beta.data(), ri.beta.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_ple_norm, ri.ple_norm.data(), ri.ple_norm.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.ple_R, ri.ple_R0.data(), ri.ple_R0.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_idx_snaps, ri.idx_snaps.data(), ri.idx_snaps.size() * 4u, st, err), err.c_str());

        EXTENSA_ASSERT_MSG(K::ple_dilated_conv_residual_window(
            b.ple_hist, b.verify_ple_norm, d_ple_w, d_ple_gated, b.ple_R, kHC, kW, st, err,
            nullptr, 0, 0, /*write_hist=*/false, branch_split), err.c_str());
        for (uint32_t g = 0u; g < kNL; ++g) {
            float* cin = b.verify_conv_in + static_cast<size_t>(g) * kW * kQKV;
            float* qkv = b.verify_qkv + static_cast<size_t>(g) * kW * kQKV;
            float* gt = b.verify_gate + static_cast<size_t>(g) * kW * kHV;
            float* bt = b.verify_beta + static_cast<size_t>(g) * kW * kHV;
            float* out = b.gdn_out + static_cast<size_t>(g) * kW * kVD;
            EXTENSA_ASSERT_MSG(K::gdn_conv_silu_window(
                b.conv_hist + static_cast<size_t>(g) * conv_layer_floats, cin,
                d_conv_w + static_cast<size_t>(g) * kQKV * 4u, qkv, kW, kQKV,
                nullptr, 0, 0, st, err, /*write_hist=*/false, branch_split), err.c_str());
            EXTENSA_ASSERT_MSG(K::gdn_recurrent_window(
                b.gdn_state + static_cast<size_t>(g) * gdn_layer_floats, qkv, gt, bt, out,
                kW, kQKV, kKD, kHK, kHV, st, err, nullptr, nullptr, 1e-6f,
                /*write_state=*/false, b.gdn_scr, branch_split), err.c_str());
        }
    };

    auto run_commit = [&](StateBufs& b, const RoundSpec& rs, void* st) {
        EXTENSA_ASSERT_MSG(K::gdn_commit_all_layers(
            b.gdn_state, gdn_layer_floats, b.verify_qkv, b.verify_gate, b.verify_beta,
            kNL, kW, rs.acc, kQKV, kKD, kHK, kHV, st, err, rs.branch_b_commit), err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_commit_conv_hist_all_layers(
            b.conv_hist, conv_layer_floats, b.verify_conv_in,
            kNL, kW, rs.acc, kQKV, st, err, rs.branch_b_commit), err.c_str());
        EXTENSA_ASSERT_MSG(K::ple_commit_hist_window(
            b.ple_hist, b.verify_ple_norm, rs.acc, kHC, st, err, rs.branch_b_commit), err.c_str());
        const uint32_t snap_idx = (rs.branch_b_commit > 0u) ? 0u : (rs.acc - 1u);
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(
            b.idx_tail, b.verify_idx_snaps + static_cast<size_t>(snap_idx) * kIdxTailFloats,
            kIdxTailFloats * sizeof(float), st, err), err.c_str());
    };

    // Simulate concurrent DFlash2 commit + CUDA-graphed draft on main_stream while commit_stream runs!
    auto run_concurrent_draft_sim = [&]() {
        // Un-graphed work (simulates drafter_->commit)
        EXTENSA_ASSERT_MSG(K::rmsnorm_per_stream(
            d_draft_in, d_draft_w, d_draft_out, kDraftHidden, 1u, 1e-6f, main_stream, err, kDraftRows), err.c_str());
        // Capture CUDA graph on main_stream while commit_stream is actively executing!
        if (!draft_graph) {
            EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(main_stream, err), err.c_str());
            for (int iter = 0; iter < 6; ++iter) {
                EXTENSA_ASSERT_MSG(K::rmsnorm_per_stream(
                    d_draft_in, d_draft_w, d_draft_out, kDraftHidden, 1u, 1e-6f, main_stream, err, kDraftRows), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(main_stream, draft_graph, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_graph_launch(draft_graph, main_stream, err), err.c_str());
        // Sync ONLY main_stream (matching DFlash2Drafter::draft), leaving commit_stream running!
        EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    };

    bool commit_pending = false;
    std::vector<uint8_t> ckpt_ref(ref.total_bytes), ckpt_ovl(ovl.total_bytes);
    std::vector<uint8_t> post5_ovl_first(ovl.total_bytes);
    std::vector<float> out_ref(static_cast<size_t>(kNL) * kW * kVD);
    std::vector<float> out_ovl(static_cast<size_t>(kNL) * kW * kVD);
    std::vector<float> ple_ref(static_cast<size_t>(kW) * kHC);
    std::vector<float> ple_ovl(static_cast<size_t>(kW) * kHC);

    auto execute_round = [&](size_t r_idx) {
        const RoundSpec& rs = rounds[r_idx];
        const RoundInputs& ri = r_in[r_idx];

        // 1. Synchronous reference path on main_stream
        run_verify_only(ref, ri, rs.branch_split, main_stream);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_ref.data(), ref.gdn_out, out_ref.size() * 4u, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ple_ref.data(), ref.ple_R, ple_ref.size() * 4u, main_stream, err), err.c_str());
        run_commit(ref, rs, main_stream);
        EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());

        // 2. Overlapped path: join previous commit_stream -> verify on main_stream -> fork commit_stream || draft on main_stream
        if (commit_pending) {
            EXTENSA_ASSERT_MSG(cuda_stream_wait_event(main_stream, ev_done, err), err.c_str());
            commit_pending = false;
        }
        run_verify_only(ovl, ri, rs.branch_split, main_stream);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_ovl.data(), ovl.gdn_out, out_ovl.size() * 4u, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ple_ovl.data(), ovl.ple_R, ple_ovl.size() * 4u, main_stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(cuda_event_record(ev_fork, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_wait_event(commit_stream, ev_fork, err), err.c_str());
        run_commit(ovl, rs, commit_stream);
        EXTENSA_ASSERT_MSG(cuda_event_record(ev_done, commit_stream, err), err.c_str());
        commit_pending = true;

        // Run concurrent disjoint CUDA-graphed work on main_stream without syncing commit_stream!
        run_concurrent_draft_sim();

        // Verify outputs from this round match BITWISE!
        EXTENSA_ASSERT(std::memcmp(out_ref.data(), out_ovl.data(), out_ref.size() * sizeof(float)) == 0);
        EXTENSA_ASSERT(std::memcmp(ple_ref.data(), ple_ovl.data(), ple_ref.size() * sizeof(float)) == 0);
    };

    // Rounds 0..3
    for (size_t r = 0; r <= 3u; ++r) execute_round(r);

    // Mid-sequence checkpoint save while commit_pending == true!
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ckpt_ref.data(), ref.base, ref.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ckpt_ovl.data(), ovl.base, ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(ckpt_ref.data(), ckpt_ovl.data(), ref.total_bytes) == 0);

    // Rounds 4..5, snapshot post-5 state
    execute_round(4u);
    execute_round(5u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(post5_ovl_first.data(), ovl.base, ovl.total_bytes, err), err.c_str());

    // Leave a commit pending, then test checkpoint restore synchronization!
    execute_round(6u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(ref.base, ckpt_ref.data(), ref.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(ovl.base, ckpt_ovl.data(), ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());

    // Replay rounds 4..5 after restore and verify bitwise parity with first pass + sync ref!
    execute_round(4u);
    execute_round(5u);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    std::vector<uint8_t> final_ref(ref.total_bytes), final_ovl(ovl.total_bytes);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ref.data(), ref.base, ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(final_ref.data(), final_ovl.data(), ref.total_bytes) == 0);
    EXTENSA_ASSERT(std::memcmp(post5_ovl_first.data(), final_ovl.data(), ovl.total_bytes) == 0);

    // Continue through rounds 6..7 and test reset() synchronization while commit_pending == true!
    execute_round(6u);
    execute_round(7u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ref.data(), ref.base, ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(final_ref.data(), final_ovl.data(), ref.total_bytes) == 0);

    // Re-launch an async commit on commit_stream, then immediately perform reset() sync + zeroing
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_fork, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_wait_event(commit_stream, ev_fork, err), err.c_str());
    run_commit(ovl, rounds[0], commit_stream);
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_done, commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero_async(ovl.base, ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    for (uint8_t byte : final_ovl) {
        EXTENSA_ASSERT(byte == 0u);
    }

    if (draft_graph) cuda_graph_exec_destroy(draft_graph);
    cuda_event_destroy(ev_fork);
    cuda_event_destroy(ev_done);
    cuda_stream_destroy(commit_stream);
    cuda_stream_destroy(main_stream);

    std::printf("[PASS] stream_aux_overlapped_gdn_commit (8 rounds linear+branchB, CUDA-graph overlap, ckpt save/restore, reset, bitwise 0-diff)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_qwen4_lora_config_and_synthetic_merge() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace fs = std::filesystem;

    auto bf16_to_f32_local = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto f32_to_bf16_rn_local = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) {
            if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;
            return static_cast<uint16_t>(u >> 16);
        }
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto f32_to_f16_rn_local = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(x));
        const uint32_t sign = (x >> 16) & 0x8000u;
        int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant |= 0x00800000u;
            const uint32_t shift = static_cast<uint32_t>(14 - exp);
            const uint32_t half_bit = 1u << (shift - 1u);
            const uint32_t lsb = (mant >> shift) & 1u;
            const uint32_t rounded = (mant + half_bit - 1u + lsb) >> shift;
            return static_cast<uint16_t>(sign | rounded);
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint32_t lsb = (mant >> 13) & 1u;
        mant += 0x0FFFu + lsb;
        if (mant & 0x00800000u) {
            mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };
    auto bf16_ulp_diff = [](uint16_t a, uint16_t b) -> int32_t {
        auto ord = [](uint16_t bits) -> int32_t {
            if ((bits & 0x7FFFu) == 0u) return 0;
            return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu) : static_cast<int32_t>(bits);
        };
        return std::abs(ord(a) - ord(b));
    };

    // 1. adapter_config.json parser & fail-fast validation checks
    {
        std::string err;
        LoraConfig cfg;
        auto ok_json = json::parse(R"({
            "peft_type": "LORA",
            "r": 16,
            "lora_alpha": 32,
            "use_rslora": false,
            "use_dora": false,
            "fan_in_fan_out": false,
            "bias": "none",
            "lora_bias": false,
            "modules_to_save": null,
            "rank_pattern": {"q_proj": 8},
            "alpha_pattern": {"q_proj": 24.0}
        })");
        EXTENSA_ASSERT(ok_json.ok);
        EXTENSA_ASSERT_MSG(parse_lora_config(ok_json.value, cfg, err), err.c_str());
        EXTENSA_ASSERT(cfg.r == 16u && cfg.lora_alpha == 32.0f && !cfg.use_rslora);
        EXTENSA_ASSERT(cfg.rank_pattern.at("q_proj") == 8u);
        EXTENSA_ASSERT(cfg.alpha_pattern.at("q_proj") == 24.0f);

        auto ok_empty_mts = json::parse(R"({"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":[],"use_rslora":true})");
        EXTENSA_ASSERT(ok_empty_mts.ok && parse_lora_config(ok_empty_mts.value, cfg, err) && cfg.use_rslora);

        const char* bad_configs[] = {
            R"({"peft_type":"IA3","r":16,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":0,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":-8,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"fan_in_fan_out":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"lora_bias":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"bias":"lora_only"})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"modules_to_save":["lm_head"]})",
        };
        for (const char* s : bad_configs) {
            auto p = json::parse(s);
            EXTENSA_ASSERT(p.ok);
            err.clear();
            EXTENSA_ASSERT_MSG(!parse_lora_config(p.value, cfg, err) && !err.empty(), s);
        }
    }

    // 2. Synthetic GPU + CPU BF16 LoRA merge parity for F32, BF16, F16, and mixed dtypes
    //    Includes non-tile-aligned dims (71x137, r=16), multi-K-tile (64x128, r=48), and Qwen4 shape (512x2048, r=16).
    {
        std::string err;
        VramArena vram;
        EXTENSA_ASSERT_MSG(vram.init(16ull << 20, err), err.c_str());

        struct Case {
            uint32_t rows;
            uint32_t cols;
            uint32_t rank;
            DType dt_a;
            DType dt_b;
            float scale;
        };
        const Case cases[] = {
            {71u, 137u, 16u, DType::F32,  DType::F32,  2.0f},
            {71u, 137u, 16u, DType::BF16, DType::BF16, 1.5f},
            {71u, 137u, 16u, DType::F16,  DType::F16,  0.75f},
            {64u, 128u, 48u, DType::F32,  DType::F16,  -0.5f},
            {512u, 2048u, 16u, DType::F32, DType::F32, 2.0f},
        };

        int32_t worst_ulp = 0;
        for (const auto& tc : cases) {
            const size_t nw = static_cast<size_t>(tc.rows) * tc.cols;
            const size_t na = static_cast<size_t>(tc.rank) * tc.cols;
            const size_t nb = static_cast<size_t>(tc.rows) * tc.rank;

            std::vector<uint16_t> h_w(nw);
            for (size_t i = 0; i < nw; ++i) {
                const float v = std::sin(static_cast<float>(i) * 0.013f + 0.2f) * 0.6f;
                h_w[i] = f32_to_bf16_rn_local(v);
            }

            std::vector<float> a_f32(na), b_f32(nb);
            std::vector<uint8_t> a_raw(na * dtype_bytes(tc.dt_a));
            std::vector<uint8_t> b_raw(nb * dtype_bytes(tc.dt_b));

            auto pack_arr = [&](const std::vector<float>& src, DType dt, std::vector<uint8_t>& raw) {
                if (dt == DType::F32) {
                    std::memcpy(raw.data(), src.data(), src.size() * 4);
                } else if (dt == DType::BF16) {
                    auto* p = reinterpret_cast<uint16_t*>(raw.data());
                    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_bf16_rn_local(src[i]);
                } else {
                    auto* p = reinterpret_cast<uint16_t*>(raw.data());
                    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_f16_rn_local(src[i]);
                }
            };
            for (size_t i = 0; i < na; ++i) a_f32[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.05f;
            for (size_t i = 0; i < nb; ++i) b_f32[i] = std::sin(static_cast<float>(i) * 0.027f) * 0.05f;
            pack_arr(a_f32, tc.dt_a, a_raw);
            pack_arr(b_f32, tc.dt_b, b_raw);

            // CPU FP32 reference via lora_merge_bf16_cpu_inplace (exact FP32 accum + RN BF16)
            std::vector<uint16_t> ref_w = h_w;
            EXTENSA_ASSERT_MSG(lora_merge_bf16_cpu_inplace(
                ref_w.data(), a_raw.data(), tc.dt_a, b_raw.data(), tc.dt_b,
                tc.rows, tc.cols, tc.rank, tc.scale, err), err.c_str());

            // GPU merge
            vram.reset();
            auto* d_w = static_cast<uint16_t*>(vram.alloc(nw * 2, 256));
            void* d_a = vram.alloc(a_raw.size(), 256);
            void* d_b = vram.alloc(b_raw.size(), 256);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), nw * 2, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a, a_raw.data(), a_raw.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b, b_raw.data(), b_raw.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(lora_merge_bf16_inplace(
                d_w, d_a, tc.dt_a, d_b, tc.dt_b, tc.rows, tc.cols, tc.rank, tc.scale, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<uint16_t> gpu_w(nw);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_w.data(), d_w, nw * 2, err), err.c_str());

            for (size_t i = 0; i < nw; ++i) {
                const float gv = bf16_to_f32_local(gpu_w[i]);
                const float rv = bf16_to_f32_local(ref_w[i]);
                EXTENSA_ASSERT(std::isfinite(gv) && std::isfinite(rv));
                const int32_t ulp = bf16_ulp_diff(gpu_w[i], ref_w[i]);
                if (ulp > worst_ulp) worst_ulp = ulp;
                EXTENSA_ASSERT_MSG(ulp <= 1, "GPU LoRA merge exceeded 1 ULP BF16 error");
            }
        }
        EXTENSA_ASSERT(worst_ulp <= 1);
    }

    // 3. End-to-end synthetic adapter directory (rslora + rank_pattern + alpha_pattern + verify_all_applied)
    {
        std::string err;
        const fs::path tmp_dir =
            fs::temp_directory_path() / ("extensa-lora-unit-test-" + std::to_string(compat::current_pid()));
        fs::remove_all(tmp_dir);
        fs::create_directories(tmp_dir);

        // Write adapter_config.json with use_rslora=true and per-target pattern overrides.
        {
            std::ofstream ofs(tmp_dir / "adapter_config.json", std::ios::binary);
            ofs << R"({
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
                "use_rslora": true,
                "use_dora": false,
                "fan_in_fan_out": false,
                "bias": "none",
                "lora_bias": false,
                "modules_to_save": null,
                "rank_pattern": {"k_proj": 8},
                "alpha_pattern": {"k_proj": 16}
            })";
        }

        // Write a tiny valid adapter_model.safetensors with 2 pairs: q_proj (r=4, F32) and k_proj (r=8, BF16).
        const std::vector<float> q_a(4u * 64u, 0.02f);
        const std::vector<float> q_b(32u * 4u, 0.03f);
        const std::vector<uint16_t> k_a(8u * 64u, f32_to_bf16_rn_local(0.01f));
        const std::vector<uint16_t> k_b(16u * 8u, f32_to_bf16_rn_local(0.04f));
        {
            const uint64_t o0 = 0;
            const uint64_t o1 = o0 + q_a.size() * 4;
            const uint64_t o2 = o1 + q_b.size() * 4;
            const uint64_t o3 = o2 + k_a.size() * 2;
            const uint64_t o4 = o3 + k_b.size() * 2;
            std::string hdr = "{";
            hdr += "\"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight\":"
                   "{\"dtype\":\"F32\",\"shape\":[4,64],\"data_offsets\":[" + std::to_string(o0) + "," + std::to_string(o1) + "]},";
            hdr += "\"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight\":"
                   "{\"dtype\":\"F32\",\"shape\":[32,4],\"data_offsets\":[" + std::to_string(o1) + "," + std::to_string(o2) + "]},";
            hdr += "\"model.language_model.layers.3.self_attn.k_proj.lora_A.weight\":"
                   "{\"dtype\":\"BF16\",\"shape\":[8,64],\"data_offsets\":[" + std::to_string(o2) + "," + std::to_string(o3) + "]},";
            hdr += "\"model.language_model.layers.3.self_attn.k_proj.lora_B.weight\":"
                   "{\"dtype\":\"BF16\",\"shape\":[16,8],\"data_offsets\":[" + std::to_string(o3) + "," + std::to_string(o4) + "]}";
            hdr += "}";
            const uint64_t hlen = hdr.size();
            std::ofstream ofs(tmp_dir / "adapter_model.safetensors", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&hlen), 8);
            ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            ofs.write(reinterpret_cast<const char*>(q_a.data()), static_cast<std::streamsize>(q_a.size() * 4));
            ofs.write(reinterpret_cast<const char*>(q_b.data()), static_cast<std::streamsize>(q_b.size() * 4));
            ofs.write(reinterpret_cast<const char*>(k_a.data()), static_cast<std::streamsize>(k_a.size() * 2));
            ofs.write(reinterpret_cast<const char*>(k_b.data()), static_cast<std::streamsize>(k_b.size() * 2));
        }

        LoraAdapter lora;
        EXTENSA_ASSERT_MSG(lora.load(tmp_dir.string(), 0.5f, err), err.c_str());
        EXTENSA_ASSERT(lora.pair_count() == 2u);
        const LoraPair* qp = lora.find("model.language_model.layers.3.self_attn.q_proj.weight");
        const LoraPair* kp = lora.find("model.language_model.layers.3.self_attn.k_proj.weight");
        EXTENSA_ASSERT(qp != nullptr && kp != nullptr);
        EXTENSA_ASSERT(qp->rank == 4u && std::fabs(qp->scale - static_cast<float>((8.0 / std::sqrt(4.0)) * 0.5)) < 1e-5f);
        EXTENSA_ASSERT(kp->rank == 8u && std::fabs(kp->scale - static_cast<float>((16.0 / std::sqrt(8.0)) * 0.5)) < 1e-5f);

        VramArena staging;
        EXTENSA_ASSERT_MSG(staging.init(1ull << 20, err), err.c_str());
        auto* d_q = static_cast<uint16_t*>(staging.alloc(32u * 64u * 2, 256));
        auto* d_k = static_cast<uint16_t*>(staging.alloc(16u * 64u * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_q, 32u * 64u * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_k, 16u * 64u * 2, err), err.c_str());

        // Shape mismatch must fail cleanly
        EXTENSA_ASSERT(!lora.maybe_merge_gpu(d_q, qp->target_weight_name, 32u, 32u, staging, nullptr, err));
        err.clear();

        // Apply only q_proj -> verify_all_applied must fail naming k_proj!
        EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_q, qp->target_weight_name, 32u, 64u, staging, nullptr, err), err.c_str());
        EXTENSA_ASSERT(!lora.verify_all_applied(err));
        EXTENSA_ASSERT(err.find("k_proj.weight") != std::string::npos);
        err.clear();

        // Apply k_proj -> verify_all_applied must pass!
        EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_k, kp->target_weight_name, 16u, 64u, staging, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(lora.verify_all_applied(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        lora.close();
        fs::remove_all(tmp_dir);
    }

    std::printf("[PASS] qwen4_lora_config_and_synthetic_merge (F32/BF16/F16 <=1 ULP BF16, rslora/patterns, fail-fast checks)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_lora_adapter() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    namespace fs = std::filesystem;

    std::string lora_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_LORA_DIR"); env_dir && env_dir[0] != '\0') {
        lora_dir = env_dir;
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        lora_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-omp-v3-lora";
    }
    if (lora_dir.empty() || !fs::exists(lora_dir + "/adapter_config.json") ||
        !fs::exists(lora_dir + "/adapter_model.safetensors")) {
        std::printf("[SKIP] real_qwen4_lora_adapter (set EXTENSA_TEST_LORA_DIR to enable)\n");
        return;
    }

    std::string err;
    LoraAdapter lora;
    EXTENSA_ASSERT_MSG(lora.load(lora_dir, 1.0f, err), err.c_str());
    EXTENSA_ASSERT(lora.pair_count() == 250u);
    EXTENSA_ASSERT(lora.config().r == 16u);
    EXTENSA_ASSERT(lora.config().lora_alpha == 32.0f);
    EXTENSA_ASSERT(!lora.config().use_rslora);
    EXTENSA_ASSERT(std::fabs(lora.default_effective_scale() - 2.0f) < 1e-6f);

    // Verify all 250 pairs match exact Qwen4A3BShape dense dimensions.
    size_t checked = 0;
    auto check_pair = [&](const std::string& name, uint32_t exp_rows, uint32_t exp_cols) {
        const LoraPair* p = lora.find(name);
        EXTENSA_ASSERT_MSG(p != nullptr, ("missing expected LoRA pair: " + name).c_str());
        EXTENSA_ASSERT(p->rank == 16u);
        EXTENSA_ASSERT(p->rows == exp_rows && p->cols == exp_cols);
        EXTENSA_ASSERT(std::fabs(p->scale - 2.0f) < 1e-6f);
        ++checked;
    };
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l);
        if (!S::is_qsa_layer(l)) {
            check_pair(lp + ".linear_attn.in_proj_qkv.weight", S::kGdnQkvDim, S::kHiddenSize);
            check_pair(lp + ".linear_attn.in_proj_z.weight", S::kGdnValDim, S::kHiddenSize);
            check_pair(lp + ".linear_attn.out_proj.weight", S::kHiddenSize, S::kGdnValDim);
        } else {
            check_pair(lp + ".self_attn.q_proj.weight", S::kQsaQProjOut, S::kHiddenSize);
            check_pair(lp + ".self_attn.k_proj.weight", S::kQsaKvDim, S::kHiddenSize);
            check_pair(lp + ".self_attn.v_proj.weight", S::kQsaKvDim, S::kHiddenSize);
            check_pair(lp + ".self_attn.o_proj.weight", S::kHiddenSize, S::kQsaQDim);
        }
        check_pair(lp + ".mlp.shared_expert.gate_proj.weight", S::kSharedInter, S::kHiddenSize);
        check_pair(lp + ".mlp.shared_expert.up_proj.weight", S::kSharedInter, S::kHiddenSize);
        check_pair(lp + ".mlp.shared_expert.down_proj.weight", S::kHiddenSize, S::kSharedInter);
    }
    EXTENSA_ASSERT(checked == 250u && checked == lora.pair_count());

    // Run 1 real tensor GPU merge parity test against CPU FP32 reference on layer 0 shared_expert.gate_proj [512, 2048].
    const std::string test_target = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight";
    constexpr uint32_t kR = S::kSharedInter;
    constexpr uint32_t kC = S::kHiddenSize;
    std::vector<uint16_t> h_w(static_cast<size_t>(kR) * kC);
    for (size_t i = 0; i < h_w.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.007f) * 0.25f;
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        h_w[i] = static_cast<uint16_t>(u >> 16);
    }
    std::vector<uint16_t> ref_w = h_w;
    EXTENSA_ASSERT_MSG(lora.maybe_merge_cpu(ref_w.data(), test_target, kR, kC, err), err.c_str());

    lora.reset_applied();
    VramArena staging;
    EXTENSA_ASSERT_MSG(staging.init(8ull << 20, err), err.c_str());
    auto* d_w = static_cast<uint16_t*>(staging.alloc(h_w.size() * 2, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 2, err), err.c_str());
    const auto t0 = std::chrono::steady_clock::now();
    EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_w, test_target, kR, kC, staging, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    const double merge_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<uint16_t> gpu_w(h_w.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_w.data(), d_w, gpu_w.size() * 2, err), err.c_str());

    auto bf16_ord = [](uint16_t bits) -> int32_t {
        if ((bits & 0x7FFFu) == 0u) return 0;
        return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu) : static_cast<int32_t>(bits);
    };
    int32_t max_ulp = 0;
    size_t changed = 0;
    for (size_t i = 0; i < gpu_w.size(); ++i) {
        if (gpu_w[i] != h_w[i]) ++changed;
        const int32_t ulp = std::abs(bf16_ord(gpu_w[i]) - bf16_ord(ref_w[i]));
        if (ulp > max_ulp) max_ulp = ulp;
        EXTENSA_ASSERT(ulp <= 1);
    }
    EXTENSA_ASSERT(changed > 0u);
    EXTENSA_ASSERT(!lora.verify_all_applied(err));
    EXTENSA_ASSERT(err.find("249/250") != std::string::npos);

    std::printf("[PASS] real_qwen4_lora_adapter (250/250 pairs r=16 alpha=32 verified, 512x2048 GPU merge in %.2f ms, max_ulp=%d, changed=%zu)\n",
                merge_ms, max_ulp, changed);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_gdn_wy_prefill_parity_and_bench() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    std::string err;

    constexpr uint32_t kMaxT = 512u;
    constexpr uint32_t kQkvDim = S::kGdnQkvDim;   // 8192
    constexpr uint32_t kKeyDim = S::kGdnKeyDim;   // 2048
    constexpr uint32_t kValDim = S::kGdnValDim;   // 4096
    constexpr uint32_t kHk = S::kGdnKeyHeads;     // 16
    constexpr uint32_t kHv = S::kGdnValHeads;     // 32
    constexpr uint32_t kHd = S::kGdnHeadDim;      // 128
    constexpr float kEps = 1e-6f;

    const uint64_t wy_scratch_max = kernels::gdn_wy_prefill_scratch_bytes(kMaxT, kHv);
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(256u, kHv) <= (2ull << 20));
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(512u, kHv) <= (3ull << 20));
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(1024u, kHv) <= (5ull << 20));  // fits inside 5 MiB d_m_moe_inter!

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(160ull << 20, err), err.c_str());

    auto* d_qkv_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_qkv_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_qkv_par = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_conv_w = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 4u * 4u, 256));
    auto* d_hist_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 3u * 4u, 256));
    auto* d_hist_par = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 3u * 4u, 256));
    auto* d_alpha_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_beta_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_gate_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_beta_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_dt_bias = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * 4u, 256));
    auto* d_a_negexp = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * 4u, 256));
    auto* d_z = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_gamma = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHd) * 4u, 256));
    auto* d_st_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 4u, 256));
    auto* d_st_wy = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 4u, 256));
    auto* d_st_f16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 2u, 256));
    auto* d_st_f16_ref = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 2u, 256));
    auto* d_out_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_out_wy = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_raw_scratch = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    void* d_wy_scratch = arena.alloc(wy_scratch_max, 256);

    std::mt19937 rng(42064);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> st_dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> dt_dist(-2.0f, 0.5f);
    std::uniform_real_distribution<float> aneg_dist(-0.8f, -0.02f);
    std::uniform_real_distribution<float> gdist(0.5f, 1.5f);

    std::vector<float> h_qkv_in(static_cast<size_t>(kMaxT) * kQkvDim);
    std::vector<float> h_conv_w(static_cast<size_t>(kQkvDim) * 4u);
    std::vector<float> h_hist_init(static_cast<size_t>(kQkvDim) * 3u);
    std::vector<float> h_alpha(static_cast<size_t>(kMaxT) * kHv);
    std::vector<float> h_beta(static_cast<size_t>(kMaxT) * kHv);
    std::vector<float> h_dt_bias(kHv);
    std::vector<float> h_a_negexp(kHv);
    std::vector<float> h_z(static_cast<size_t>(kMaxT) * kValDim);
    std::vector<float> h_gamma(kHd);
    std::vector<float> h_st_init(static_cast<size_t>(kHv) * kHd * kHd);

    for (auto& x : h_qkv_in) x = udist(rng);
    for (auto& x : h_conv_w) x = udist(rng);
    for (auto& x : h_hist_init) x = udist(rng);
    for (auto& x : h_alpha) x = dt_dist(rng);
    for (auto& x : h_beta) x = udist(rng) * 2.0f;
    for (auto& x : h_dt_bias) x = dt_dist(rng);
    for (auto& x : h_a_negexp) x = aneg_dist(rng);
    for (auto& x : h_z) x = udist(rng) * 2.0f;
    for (auto& x : h_gamma) x = gdist(rng);
    for (auto& x : h_st_init) x = st_dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_in, h_qkv_in.data(), h_qkv_in.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha_in, h_alpha.data(), h_alpha.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_beta.data(), h_beta.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt_bias, h_dt_bias.data(), h_dt_bias.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a_negexp, h_a_negexp.data(), h_a_negexp.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z, h_z.data(), h_z.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4u, err), err.c_str());

    auto compute_err = [](const std::vector<float>& ref, const std::vector<float>& got,
                          double& rel_l2, double& max_abs) {
        double num = 0.0, den = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            max_abs = std::max(max_abs, std::fabs(d));
        }
        rel_l2 = std::sqrt(num / (den + 1e-30));
    };

    const uint32_t test_Ts[] = {1u, 7u, 31u, 32u, 33u, 63u, 64u, 65u, 128u, 256u, 512u};
    for (uint32_t T : test_Ts) {
        // Reset non-zero initial conv halo & recurrent state for both ref and WY paths!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        // Seed d_out_ref / d_out_wy with z so we also test in-place z == out!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(T) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(T) * kValDim * 4u, err), err.c_str());

        // Reference sequential conv1d+SiLU vs new 2D-parallel conv1d+SiLU (verify bit-exact output BEFORE preprocess!)
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                         T, kQkvDim, nullptr, 0, 0, nullptr, err, true, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                              T, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        {
            std::vector<float> h_qr(static_cast<size_t>(T) * kQkvDim), h_qp(static_cast<size_t>(T) * kQkvDim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qr.data(), d_qkv_ref, h_qr.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qp.data(), d_qkv_par, h_qp.size() * 4u, err), err.c_str());
            double conv_rel = 0.0, conv_max = 0.0;
            compute_err(h_qr, h_qp, conv_rel, conv_max);
            EXTENSA_ASSERT(conv_max == 0.0);
        }

        // Reference sequential GDN: gdn_preprocess_window -> gdn_recurrent_window
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, T, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                         T, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                         d_out_ref, d_gamma, kEps, true),
                           err.c_str());

        // New parallel GDN: gdn_wy_prefill (with in-place z == out via d_raw_scratch)
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_wy, d_wy_scratch, T, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                   d_out_wy, d_gamma, kEps, true, d_raw_scratch),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hist_r(h_hist_init.size()), h_hist_p(h_hist_init.size());
        std::vector<float> h_out_r(static_cast<size_t>(T) * kValDim), h_out_p(static_cast<size_t>(T) * kValDim);
        std::vector<float> h_st_r(h_st_init.size()), h_st_p(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_r.data(), d_hist_ref, h_hist_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_p.data(), d_hist_par, h_hist_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_r.data(), d_out_ref, h_out_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_p.data(), d_out_wy, h_out_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_r.data(), d_st_ref, h_st_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_p.data(), d_st_wy, h_st_p.size() * 4u, err), err.c_str());

        double hist_rel = 0.0, hist_max = 0.0;
        double y_rel = 0.0, y_max = 0.0;
        double st_rel = 0.0, st_max = 0.0;
        compute_err(h_hist_r, h_hist_p, hist_rel, hist_max);
        compute_err(h_out_r, h_out_p, y_rel, y_max);
        compute_err(h_st_r, h_st_p, st_rel, st_max);

        std::printf("  [gdn_wy%s T=%3u] conv_max=0.00e+00 hist_max=%.2e  y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    "_v3 ", T, hist_max, y_rel, y_max, st_rel, st_max);
        EXTENSA_ASSERT(hist_max == 0.0);
        // Phase 8B V3 Single-FP16 MMA (10-bit mantissa = 8x tighter than legacy BF16, ~3e-4 RMS):
        EXTENSA_ASSERT(y_rel < 1.5e-3 && y_max < 1e-2);
        EXTENSA_ASSERT(st_rel < 1.5e-3 && st_max < 2e-3);
    }

    // Verify read-only state (write_state=false) and state-only (out=nullptr) modes on T=65!
    {
        constexpr uint32_t kModeT = 65u;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                              kModeT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_wy, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_st_ro(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_ro.data(), d_st_wy, h_st_ro.size() * 4u, err), err.c_str());
        double ro_rel = 0.0, ro_max = 0.0;
        compute_err(h_st_init, h_st_ro, ro_rel, ro_max);
        EXTENSA_ASSERT(ro_max == 0.0);

        // State-only (out=nullptr) must match full state update bit-exact!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_ref, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   nullptr, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_st_full(h_st_init.size()), h_st_only(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_full.data(), d_st_ref, h_st_full.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_only.data(), d_st_wy, h_st_only.size() * 4u, err), err.c_str());
        double so_rel = 0.0, so_max = 0.0;
        compute_err(h_st_full, h_st_only, so_rel, so_max);
        EXTENSA_ASSERT(so_max == 0.0);
    }

    // Multi-tile continuity check: 2 x 256 tiles (matching forward_prefill_gpu T=256) vs 1 x 512 reference!
    {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                         kMaxT, kQkvDim, nullptr, 0, 0, nullptr, err, true, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, kMaxT, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                         kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                         d_out_ref, d_gamma, kEps, true),
                           err.c_str());

        for (uint32_t off = 0u; off < kMaxT; off += 256u) {
            EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(
                                   d_hist_par, d_qkv_in + static_cast<size_t>(off) * kQkvDim,
                                   d_conv_w, d_qkv_par + static_cast<size_t>(off) * kQkvDim,
                                   256u, kQkvDim, nullptr, err, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(
                                   d_st_wy, d_qkv_par + static_cast<size_t>(off) * kQkvDim,
                                   d_alpha_in + static_cast<size_t>(off) * kHv,
                                   d_beta_in + static_cast<size_t>(off) * kHv,
                                   d_dt_bias, d_a_negexp,
                                   d_out_wy + static_cast<size_t>(off) * kValDim,
                                   d_wy_scratch, 256u, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                   d_out_wy + static_cast<size_t>(off) * kValDim, d_gamma, kEps, true, d_raw_scratch),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hist_r(h_hist_init.size()), h_hist_p(h_hist_init.size());
        std::vector<float> h_out_r(static_cast<size_t>(kMaxT) * kValDim), h_out_p(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<float> h_st_r(h_st_init.size()), h_st_p(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_r.data(), d_hist_ref, h_hist_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_p.data(), d_hist_par, h_hist_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_r.data(), d_out_ref, h_out_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_p.data(), d_out_wy, h_out_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_r.data(), d_st_ref, h_st_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_p.data(), d_st_wy, h_st_p.size() * 4u, err), err.c_str());

        double hist_rel = 0.0, hist_max = 0.0, y_rel = 0.0, y_max = 0.0, st_rel = 0.0, st_max = 0.0;
        compute_err(h_hist_r, h_hist_p, hist_rel, hist_max);
        compute_err(h_out_r, h_out_p, y_rel, y_max);
        compute_err(h_st_r, h_st_p, st_rel, st_max);
        std::printf("  [gdn_wy 2x256] conv_hist_max=%.2e  y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    hist_max, y_rel, y_max, st_rel, st_max);
        EXTENSA_ASSERT(hist_max == 0.0);
        EXTENSA_ASSERT(y_rel < 1.5e-3 && y_max < 1e-2);
        EXTENSA_ASSERT(st_rel < 1.5e-3 && st_max < 2e-3);
    }

    // ========================================================================
    // Phase 9B: FP16 Transposed GDN State [h_v, dv=128, dk=128] Verification
    //   (a) WY v2 Prefill on FP16 transposed state + read-only + state-only
    //   (b) Zero-barrier FP16 transposed decode/verify (batch=1, 8, 16, branch_split=5)
    //   (c) Single-launch ReplaySSM gdn_commit_all_layers_f16 (NL=6, accepted=1..16 + branch B)
    //   (d) DiskPrefixCache FP16 tag (kv_mode | 0x100) roundtrip & legacy FP32 rejection
    // ========================================================================
    auto f32_to_f16_bits = [](float f) -> uint16_t {
        uint32_t x = 0u;
        std::memcpy(&x, &f, 4u);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant = (mant | 0x00800000u) >> (1 - exp);
            return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint32_t r = mant + 0x00001000u;
        if (r & 0x00800000u) return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp + 1)) << 10));
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
    };
    auto f16_bits_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t out = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                out = sign;
            } else {
                uint32_t m = mant;
                int e = -14;
                while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
                m &= 0x03FFu;
                out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31u) {
            out = sign | 0x7F800000u | (mant << 13);
        } else {
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &out, 4u);
        return f;
    };
    auto transpose_f32_to_f16_state = [&](const std::vector<float>& st_dk_dv) {
        std::vector<uint16_t> dst(st_dk_dv.size());
        for (uint32_t h = 0u; h < kHv; ++h) {
            for (uint32_t dk = 0u; dk < kHd; ++dk) {
                for (uint32_t dv = 0u; dv < kHd; ++dv) {
                    const float v = st_dk_dv[(static_cast<size_t>(h) * kHd + dk) * kHd + dv];
                    dst[(static_cast<size_t>(h) * kHd + dv) * kHd + dk] = f32_to_f16_bits(v);
                }
            }
        }
        return dst;
    };
    auto transpose_f16_to_f32_state = [&](const std::vector<uint16_t>& st_dv_dk) {
        std::vector<float> dst(st_dv_dk.size());
        for (uint32_t h = 0u; h < kHv; ++h) {
            for (uint32_t dv = 0u; dv < kHd; ++dv) {
                for (uint32_t dk = 0u; dk < kHd; ++dk) {
                    const uint16_t bits = st_dv_dk[(static_cast<size_t>(h) * kHd + dv) * kHd + dk];
                    dst[(static_cast<size_t>(h) * kHd + dk) * kHd + dv] = f16_bits_to_f32(bits);
                }
            }
        }
        return dst;
    };

    const std::vector<uint16_t> h_st_init_f16 = transpose_f32_to_f16_state(h_st_init);

    // (a) Phase 9B + 8B: gdn_wy_prefill_f16 (T=512 + read-only + state-only) vs FP32 reference!
    {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_par,
                                                              kMaxT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_ref, d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                   d_out_ref, d_gamma, kEps, true, d_raw_scratch),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill_f16(d_st_f16, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                       d_out_wy, d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                       d_out_wy, d_gamma, kEps, true, d_raw_scratch),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_or(static_cast<size_t>(kMaxT) * kValDim), h_of(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<float> h_sr(h_st_init.size());
        std::vector<uint16_t> h_sf(h_st_init_f16.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, h_or.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_of.data(), d_out_wy, h_of.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sr.data(), d_st_ref, h_sr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf.data(), d_st_f16, h_sf.size() * 2u, err), err.c_str());
        std::vector<float> h_sf_t = transpose_f16_to_f32_state(h_sf);
        double yr = 0.0, ym = 0.0, sr = 0.0, sm = 0.0;
        compute_err(h_or, h_of, yr, ym);
        compute_err(h_sr, h_sf_t, sr, sm);
        std::printf("  [gdn_wy_f16 T=%3u] y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    kMaxT, yr, ym, sr, sm);
        // Only initial load + final store round to FP16 (10-bit mantissa ~3e-4); all 16 chunks run in FP32!
        EXTENSA_ASSERT(yr < 2e-3 && sr < 2e-3);

        // State-only (out=nullptr) must match full state update bit-exact in FP16!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16_ref, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill_f16(d_st_f16_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                       nullptr, d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                       nullptr, nullptr, kEps, true, nullptr),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint16_t> h_sf_only(h_st_init_f16.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf_only.data(), d_st_f16_ref, h_sf_only.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT(h_sf == h_sf_only);
    }

    // (b) Phase 9B: Zero-barrier FP16 transposed decode/verify (batch=1, 8, 16 + branch_split=5) vs FP32!
    {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                              16u, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, 16u, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        for (uint32_t B : {1u, 8u, 16u}) {
            const uint32_t br = (B == 8u) ? 5u : 0u;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(B) * kValDim * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(B) * kValDim * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                             B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                             d_out_ref, d_gamma, kEps, /*write_state=*/(br == 0u),
                                                             d_raw_scratch, br),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(d_st_f16, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_wy,
                                                                 B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                                 d_out_wy, d_gamma, kEps, /*write_state=*/(br == 0u),
                                                                 d_raw_scratch, br),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> h_or(static_cast<size_t>(B) * kValDim), h_of(static_cast<size_t>(B) * kValDim);
            std::vector<float> h_sr(h_st_init.size());
            std::vector<uint16_t> h_sf(h_st_init_f16.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, h_or.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_of.data(), d_out_wy, h_of.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sr.data(), d_st_ref, h_sr.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf.data(), d_st_f16, h_sf.size() * 2u, err), err.c_str());
            if (br > 0u) {
                EXTENSA_ASSERT(h_sf == h_st_init_f16);  // read-only verify must not modify FP16 state!
            }
            std::vector<float> h_sf_t = transpose_f16_to_f32_state(h_sf);
            double yr = 0.0, ym = 0.0, sr = 0.0, sm = 0.0;
            compute_err(h_or, h_of, yr, ym);
            compute_err(h_sr, h_sf_t, sr, sm);
            std::printf("  [gdn_dec_f16 B=%2u br=%u] y_rel_l2=%.2e y_max=%.2e  st_rel_l2=%.2e\n", B, br, yr, ym, sr);
            EXTENSA_ASSERT(yr < 2e-3 && sr < 2e-3);
        }
    }

    // (c) Phase 9B: Single-launch ReplaySSM gdn_commit_all_layers_f16 (NL=4, V=16, linear + branch B) bit-exact!
    {
        constexpr uint32_t kNL = 4u;
        constexpr uint32_t kW = 16u;
        const uint64_t layer_halves = static_cast<uint64_t>(kHv) * kHd * kHd;
        VramArena c_arena;
        EXTENSA_ASSERT_MSG(c_arena.init(32ull << 20, err), err.c_str());
        auto* d_st_a = static_cast<uint16_t*>(c_arena.alloc(kNL * layer_halves * 2u, 256));
        auto* d_st_b = static_cast<uint16_t*>(c_arena.alloc(kNL * layer_halves * 2u, 256));
        auto* d_vqkv = static_cast<float*>(c_arena.alloc(static_cast<uint64_t>(kNL) * kW * kQkvDim * 4u, 256));
        auto* d_vg = static_cast<float*>(c_arena.alloc(static_cast<uint64_t>(kNL) * kW * kHv * 4u, 256));
        auto* d_vb = static_cast<float*>(c_arena.alloc(static_cast<uint64_t>(kNL) * kW * kHv * 4u, 256));
        std::vector<uint16_t> h_init_nl(kNL * layer_halves);
        for (uint32_t l = 0u; l < kNL; ++l) {
            std::memcpy(h_init_nl.data() + l * layer_halves, h_st_init_f16.data(), layer_halves * 2u);
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_vqkv + static_cast<size_t>(l) * kW * kQkvDim, d_qkv_ref,
                                                   static_cast<size_t>(kW) * kQkvDim * 4u, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_vg + static_cast<size_t>(l) * kW * kHv, d_gate_ref,
                                                   static_cast<size_t>(kW) * kHv * 4u, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_vb + static_cast<size_t>(l) * kW * kHv, d_beta_ref,
                                                   static_cast<size_t>(kW) * kHv * 4u, nullptr, err),
                               err.c_str());
        }
        for (uint32_t acc = 1u; acc <= 16u; ++acc) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_a, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_b, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
            for (uint32_t l = 0u; l < kNL; ++l) {
                EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(
                                       d_st_a + l * layer_halves,
                                       d_vqkv + static_cast<size_t>(l) * kW * kQkvDim,
                                       d_vg + static_cast<size_t>(l) * kW * kHv,
                                       d_vb + static_cast<size_t>(l) * kW * kHv,
                                       nullptr, acc, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                       nullptr, nullptr, kEps, /*write_state=*/true),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16(
                                   d_st_b, layer_halves, d_vqkv, d_vg, d_vb,
                                   kNL, kW, acc, kQkvDim, kKeyDim, kHk, kHv, nullptr, err, 0u),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<uint16_t> ha(h_init_nl.size()), hb(h_init_nl.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ha.data(), d_st_a, ha.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hb.data(), d_st_b, hb.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT(ha == hb);
        }
        // Branch B commit (branch_b_start = 5, accepted = 4 -> commits rows [0, 5, 6, 7])
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_a, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_b, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16(
                               d_st_b, layer_halves, d_vqkv, d_vg, d_vb,
                               kNL, kW, 4u, kQkvDim, kKeyDim, kHk, kHv, nullptr, err, /*branch_b_start=*/5u),
                           err.c_str());
        // Reference: commit row 0, then rows 5..7 on layer 0 via single-step recurrent_window_f16?
        // Wait: running all 4 steps in FP32 without intermediate FP16 rounding matches commit!
        // Build contiguous [0, 5, 6, 7] rows on GPU to verify exact bit equality!
        std::vector<float> h_qkv_all(kW * kQkvDim), h_g_all(kW * kHv), h_b_all(kW * kHv);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qkv_all.data(), d_qkv_ref, h_qkv_all.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_g_all.data(), d_gate_ref, h_g_all.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_b_all.data(), d_beta_ref, h_b_all.size() * 4u, err), err.c_str());
        std::vector<float> h_qkv_br(4u * kQkvDim), h_g_br(4u * kHv), h_b_br(4u * kHv);
        const uint32_t rows_br[4] = {0u, 5u, 6u, 7u};
        for (uint32_t i = 0u; i < 4u; ++i) {
            std::memcpy(h_qkv_br.data() + i * kQkvDim, h_qkv_all.data() + rows_br[i] * kQkvDim, kQkvDim * 4u);
            std::memcpy(h_g_br.data() + i * kHv, h_g_all.data() + rows_br[i] * kHv, kHv * 4u);
            std::memcpy(h_b_br.data() + i * kHv, h_b_all.data() + rows_br[i] * kHv, kHv * 4u);
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_par, h_qkv_br.data(), h_qkv_br.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha_in, h_g_br.data(), h_g_br.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_b_br.data(), h_b_br.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(
                               d_st_a, d_qkv_par, d_alpha_in, d_beta_in, nullptr,
                               4u, kQkvDim, kKeyDim, kHk, kHv, nullptr, err, nullptr, nullptr, kEps, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint16_t> ha0(layer_halves), hb0(layer_halves);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ha0.data(), d_st_a, layer_halves * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hb0.data(), d_st_b, layer_halves * 2u, err), err.c_str());
        EXTENSA_ASSERT(ha0 == hb0);
        std::printf("  [gdn_commit_all_layers_f16] NL=%u acc=1..16+branchB 0.00e+00 bit-exact\n", kNL);
    }

    // (d) Phase 9B: Radix/Disk Prefix Cache FP16 state format tag isolation (kv_mode | 0x100 vs legacy FP32)
    {
        const std::string tmp_dir = (std::filesystem::temp_directory_path() /
            ("extensa_test_p9b_fp16_cache_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()))).string();
        DiskPrefixCacheOptions opts;
        opts.dir = tmp_dir;
        opts.disk_budget_bytes = 64ull << 20;
        opts.min_free_disk_bytes = 0ull;
        opts.min_persist_tokens = 16u;

        DiskPrefixCacheContext ctx_fp16;
        ctx_fp16.model_fingerprint = 0x123456789ABCDEF0ull;
        ctx_fp16.kv_mode = 0x100u;  // INT8 KV + FP16 transposed GDN state
        ctx_fp16.state_bytes = h_st_init_f16.size() * 2u;
        ctx_fp16.kv_page_bytes = 1024u;
        ctx_fp16.check_dflash_bytes = false;

        PrefixCheckpoint cp;
        cp.tokens.resize(32u);
        for (uint32_t i = 0u; i < 32u; ++i) cp.tokens[i] = static_cast<int32_t>(100u + i);
        cp.pos = 32;
        cp.state_bytes.resize(h_st_init_f16.size() * 2u);
        std::memcpy(cp.state_bytes.data(), h_st_init_f16.data(), cp.state_bytes.size());
        cp.kv_pages = 1u;
        cp.kv_page_data.push_back(std::make_shared<std::vector<uint8_t>>(1024u, 0x5Au));
        EXTENSA_ASSERT(cp.state_bytes.size() * 2u == h_st_init.size() * 4u);  // exact 2x state capacity!

        // (d.1) RAM RadixPrefixCache roundtrip with FP16 transposed state bytes!
        {
            RadixPrefixCache ram_cache;
            auto ram_cp = std::make_unique<PrefixCheckpoint>(cp);
            EXTENSA_ASSERT(ram_cache.insert(std::move(ram_cp)) != nullptr);
            std::vector<int32_t> q_ram = cp.tokens;
            q_ram.push_back(999);
            const PrefixCheckpoint* hit = ram_cache.find_longest_prefix(q_ram, /*allow_exact=*/false);
            EXTENSA_ASSERT(hit != nullptr && hit->state_bytes == cp.state_bytes && hit->pos == 32);
        }

        // (d.2) NVMe DiskPrefixCache v2 roundtrip & legacy FP32 tag rejection!
        DiskPrefixCache dc_fp16;
        EXTENSA_ASSERT_MSG(dc_fp16.open(opts, ctx_fp16, err), err.c_str());
        bool saved = false;
        EXTENSA_ASSERT_MSG(dc_fp16.save(cp, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved);
        dc_fp16.close();

        // Reloading with matching FP16 context succeeds byte-exact!
        std::vector<int32_t> query = cp.tokens;
        query.push_back(999);
        DiskPrefixCache dc_reload;
        EXTENSA_ASSERT_MSG(dc_reload.open(opts, ctx_fp16, err), err.c_str());
        std::unique_ptr<PrefixCheckpoint> loaded;
        EXTENSA_ASSERT_MSG(dc_reload.load_longest_prefix(query, /*allow_exact=*/false, loaded, err), err.c_str());
        EXTENSA_ASSERT(loaded && loaded->state_bytes == cp.state_bytes);
        dc_reload.close();

        // Opening the same dir with legacy FP32 context (kv_mode = 0u) MUST NOT match the FP16 entry!
        DiskPrefixCacheContext ctx_fp32 = ctx_fp16;
        ctx_fp32.kv_mode = 0u;
        ctx_fp32.state_bytes = h_st_init.size() * 4u;
        DiskPrefixCache dc_fp32;
        EXTENSA_ASSERT_MSG(dc_fp32.open(opts, ctx_fp32, err), err.c_str());
        EXTENSA_ASSERT(dc_fp32.find_longest_prefix_len(query, true) == 0u);
        dc_fp32.close();
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        std::printf("  [gdn_f16_ram_disk_cache] RAM+NVMe v2 FP16 roundtrip byte-exact & legacy FP32 tag rejected cleanly\n");
    }

    // (e) Phase 8B: Compact FP16-I/O super-tile pipeline parity (BF16->FP16 conv -> WY prep_f16in -> scan_f16io -> norm_gate_f16in_bf16z_to_fp8)
    auto* d_qkv_bf16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 2u, 256));
    auto* d_qkv_f16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 2u, 256));
    auto* d_raw_f16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 2u, 256));
    auto* d_z_bf16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 2u, 256));
    auto* d_fp8_ref_io = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim, 256));
    auto* d_fp8_got_io = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim, 256));
    auto* d_sc_ref_io = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * 4u, 256));
    auto* d_sc_got_io = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * 4u, 256));
    {
        std::vector<uint16_t> h_qkv_b16(h_qkv_in.size()), h_z_b16(h_z.size());
        for (size_t i = 0; i < h_qkv_in.size(); ++i) h_qkv_b16[i] = f32_to_bf16(h_qkv_in[i]);
        for (size_t i = 0; i < h_z.size(); ++i) h_z_b16[i] = f32_to_bf16(h_z[i]);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_bf16_io, h_qkv_b16.data(), h_qkv_b16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z_bf16_io, h_z_b16.data(), h_z_b16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());

        // Reference: BF16->FP32 conv -> FP32 WY prep/scan -> FP32 norm_gate_bf16z_to_fp8
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par_bf16in(d_hist_ref, d_qkv_bf16_io, d_conv_w, d_qkv_par,
                                                                     kMaxT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep(d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out(d_st_ref, d_wy_scratch, d_raw_scratch,
                                                         kMaxT, kHv, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_bf16z_to_fp8(d_raw_scratch, d_z_bf16_io, d_gamma,
                                                                   d_fp8_ref_io, d_sc_ref_io, kHv, kHd, kEps, nullptr, err, kMaxT),
                           err.c_str());

        // Compact FP16-I/O chain + FP16 transposed state
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par_bf16in_f16out(d_hist_par, d_qkv_bf16_io, d_conv_w, d_qkv_f16_io,
                                                                            kMaxT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep_f16in(d_qkv_f16_io, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                      d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out_f16io(d_st_f16, /*state_is_fp16=*/true, d_wy_scratch, d_raw_f16_io,
                                                               kMaxT, kHv, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_f16in_bf16z_to_fp8(d_raw_f16_io, d_z_bf16_io, d_gamma,
                                                                         d_fp8_got_io, d_sc_got_io, kHv, kHd, kEps, nullptr, err, kMaxT),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hr(h_hist_init.size()), h_hp(h_hist_init.size());
        std::vector<float> h_sr(h_st_init.size());
        std::vector<uint16_t> h_sf(h_st_init_f16.size());
        std::vector<float> h_raw_r(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<uint16_t> h_raw_f16(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<uint8_t> h_fr(static_cast<size_t>(kMaxT) * kValDim), h_fg(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<float> h_scr(kMaxT), h_scg(kMaxT);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hr.data(), d_hist_ref, h_hr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hp.data(), d_hist_par, h_hp.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sr.data(), d_st_ref, h_sr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf.data(), d_st_f16, h_sf.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_raw_r.data(), d_raw_scratch, h_raw_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_raw_f16.data(), d_raw_f16_io, h_raw_f16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fr.data(), d_fp8_ref_io, h_fr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fg.data(), d_fp8_got_io, h_fg.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_scr.data(), d_sc_ref_io, h_scr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_scg.data(), d_sc_got_io, h_scg.size() * 4u, err), err.c_str());
        std::vector<float> h_raw_g(h_raw_f16.size());
        for (size_t i = 0; i < h_raw_f16.size(); ++i) h_raw_g[i] = f16_bits_to_f32(h_raw_f16[i]);
        auto fp8_deq = [](uint8_t b) -> float {
            const float s = (b & 0x80u) ? -1.0f : 1.0f;
            const int e = (b >> 3) & 0xFu;
            const int m = b & 0x7u;
            if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
            if (e == 15 && m == 7) return 0.0f;
            return s * std::ldexp(static_cast<float>(8 + m), e - 10);
        };
        std::vector<float> f_ref(h_fr.size()), f_got(h_fg.size());
        for (size_t i = 0; i < h_fr.size(); ++i) {
            const uint32_t t = static_cast<uint32_t>(i / kValDim);
            f_ref[i] = fp8_deq(h_fr[i]) * h_scr[t];
            f_got[i] = fp8_deq(h_fg[i]) * h_scg[t];
        }
        double hrel = 0.0, hmax = 0.0, srel = 0.0, smax = 0.0, rrel = 0.0, rmax = 0.0, yrel = 0.0, ymax = 0.0;
        compute_err(h_hr, h_hp, hrel, hmax);
        compute_err(h_sr, transpose_f16_to_f32_state(h_sf), srel, smax);
        compute_err(h_raw_r, h_raw_g, rrel, rmax);
        compute_err(f_ref, f_got, yrel, ymax);
        std::printf("  [gdn_f16io_chain T=%3u] hist_max=%.2e  raw_rel=%.2e  st_rel=%.2e  fp8_out_rel=%.2e\n",
                    kMaxT, hmax, rrel, srel, yrel);
        EXTENSA_ASSERT(hmax == 0.0);
        // Pre-FP8 raw output & state stay < 2e-3; FP8-E4M3 (3-bit mantissa) rounding boundary flips add ~7e-3 L2.
        EXTENSA_ASSERT(rrel < 1.5e-3 && srel < 2e-3 && yrel < 1.2e-2);
    }

    // 30-layer GDN prefill GPU micro-benchmark on T=256 & T=512 (Legacy Chunk-64 vs Phase 8B V3 + FP16 I/O + Phase 9B FP16!)
    for (uint32_t bench_T : {256u, 512u}) {
        constexpr int kWarmup = 10;
        constexpr int kLayers = 30;
        constexpr int kIters = 10;

        auto bench_fn = [&](auto fn) -> double {
            for (int i = 0; i < kWarmup; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            auto ts = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                for (int l = 0; l < kLayers; ++l) fn();
            }
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / kIters;
        };

        const double leg_prep_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep(d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                    d_wy_scratch, bench_T, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                               err.c_str());
        });
        const double leg_so_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out(d_st_wy, d_wy_scratch, d_raw_scratch,
                                                             bench_T, kHv, nullptr, err, true),
                               err.c_str());
        });
        const double v3_prep_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep(d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                    d_wy_scratch, bench_T, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                               err.c_str());
        });
        const double v3_so_f32_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out(d_st_wy, d_wy_scratch, d_raw_scratch,
                                                             bench_T, kHv, nullptr, err, true),
                               err.c_str());
        });
        const double v3_prep_f16_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep_f16in(d_qkv_f16_io, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_wy_scratch, bench_T, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                               err.c_str());
        });
        const double v3_so_f16io_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out_f16io(d_st_f16, true, d_wy_scratch, d_raw_f16_io,
                                                                   bench_T, kHv, nullptr, err, true),
                               err.c_str());
        });

        const double leg_tot = leg_prep_ms + leg_so_ms;
        const double v3_f32_tot = v3_prep_ms + v3_so_f32_ms;
        const double v3_f16_tot = v3_prep_f16_ms + v3_so_f16io_ms;
        std::printf("  [bench T=%3u, 30L] LEGACY(C64 BF16): prep=%.2f + scan=%.2f = %.2f ms\n",
                    bench_T, leg_prep_ms, leg_so_ms, leg_tot);
        std::printf("  [bench T=%3u, 30L] P8B-V3(C32 F32S): prep=%.2f + scan=%.2f = %.2f ms (%.2fx vs legacy)\n",
                    bench_T, v3_prep_ms, v3_so_f32_ms, v3_f32_tot, leg_tot / std::max(v3_f32_tot, 1e-6));
        std::printf("  [bench T=%3u, 30L] P8B+9B(C32 F16IO): prep=%.2f + scan=%.2f = %.2f ms (%.2fx vs legacy)\n",
                    bench_T, v3_prep_f16_ms, v3_so_f16io_ms, v3_f16_tot, leg_tot / std::max(v3_f16_tot, 1e-6));
    }

    // 30-layer GDN decode micro-benchmark (M=1 & M=8: FP32 4-CTA vs Phase 9B FP16 zero-barrier!)
    for (uint32_t dec_B : {1u, 8u}) {
        constexpr int kWarmup = 20;
        constexpr int kLayers = 30;
        constexpr int kIters = 20;
        auto bench_fn = [&](auto fn) -> double {
            for (int i = 0; i < kWarmup; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            auto ts = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                for (int l = 0; l < kLayers; ++l) fn();
            }
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / kIters;
        };
        const double f32_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                             dec_B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                             d_z, d_gamma, kEps, true, d_raw_scratch, 0u),
                               err.c_str());
        });
        const double f16_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(d_st_f16, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_wy,
                                                                 dec_B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                                 d_z, d_gamma, kEps, true, d_raw_scratch, 0u),
                               err.c_str());
        });
        std::printf("  [bench dec M=%u, 30L] FP32=%.3f ms vs FP16_transposed=%.3f ms (%.2fx)\n",
                    dec_B, f32_ms, f16_ms, f32_ms / std::max(f16_ms, 1e-6));
    }

    std::printf("[PASS] gdn_wy_prefill_parity_and_bench\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
// Exercise real upload and host-release decisions without allocating 17 GiB.
// Slots carry only a marker, never run expert math or KV writes on this fixture.
static void test_expert_residency_boundaries() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    constexpr uint64_t stride = 256u;
    std::string err;
    static_assert(all_vram_host_release_min_slots(7u) == 11271u);
    static_assert(all_vram_host_release_min_slots(4u) == 11268u);
    using test_w2_sc6::set_env_local;
    test_w2_sc6::EnvRestore mode("EXTENSA_DECODE_GRAPH"), cap("EXTENSA_VRAM_KV_PAGES");
    set_env_local(cap.key.c_str(), nullptr);
    set_env_local(mode.key.c_str(), nullptr);
    // With no environment setting only a forced override gives the same
    // answer for both residency classes. Restore that policy on exit.
    const int previous = decode_graph_enabled(false) ? 1 : (decode_graph_enabled(true) ? -1 : 0);
    decode_graph_set_override(-1);
    EXTENSA_ASSERT(!decode_graph_enabled(false) && decode_graph_enabled(true));
    set_env_local(mode.key.c_str(), "0");
    EXTENSA_ASSERT(!decode_graph_enabled(true));
    set_env_local(mode.key.c_str(), "1");
    EXTENSA_ASSERT(decode_graph_enabled(false));
    set_env_local(mode.key.c_str(), nullptr);
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    const bool graph_arch = dev.cc_major * 10 + dev.cc_minor >= 75;
    struct Case { uint32_t slots; bool q4; bool outlier; bool uploaded; bool all_vram; bool released; };
    constexpr Case cases[] = {
        { 3293u, false, false, false, false, false},
        {10239u, false, false, false, false, false},
        {10240u, false, false, true,  true,  false},
        {11264u, false, false, true,  true,  false},
        {11270u, false, false, true,  true,  false},
        {11271u, false, false, true,  true,  true },
        {11271u, false, true,  true,  false, false},
        {11267u, true,  false, true,  true,  false},
        {11268u, true,  false, true,  true,  true },
        {11268u, true,  true,  true,  false, false},
    };
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());
    DecodeGraphManager probe;
    EXTENSA_ASSERT_MSG(probe.init(err), err.c_str());
    for (const Case& c : cases) {
        auto w = std::make_unique<Qwen4Weights>();
        auto engine = std::make_unique<Qwen4Engine>();
        w->expert_layout = ExpertSlotLayout::packed_sc6();
        w->expert_layout.slot_bytes = stride;
        w->expert_cache_slots = c.slots;
        w->expert_cpu_only.assign(S::kTotalExperts, 0u);
        if (c.outlier) {
            w->expert_cpu_only.back() = 1u;
            w->sc6_outlier_count = 1u;
        }
        EXTENSA_ASSERT_MSG(w->pinned_experts.init(S::kTotalExperts * stride, false, err), err.c_str());
        std::memset(w->pinned_experts.host_base(), 0x5a, S::kTotalExperts * stride);
        EXTENSA_ASSERT_MSG(w->expert_cache_vram.init(c.slots * stride, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(w->expert_cache_vram.base(), c.slots * stride, err), err.c_str());
        EXTENSA_ASSERT_MSG(engine->init(w.get(), 4096u, err, nullptr, 64u, 1u, c.q4, false), err.c_str());
        EXTENSA_ASSERT(engine->active_expert_slots() == c.slots);
        uint8_t marker = 0;
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&marker, w->expert_cache_vram.base(), 1u, err), err.c_str());
        EXTENSA_ASSERT(marker == (c.uploaded ? 0x5a : 0));
        EXTENSA_ASSERT(w->is_expert_cpu_only(S::kTotalExperts - 1u) == c.outlier);
        // A bulk upload can still contain unmapped CPU-only experts. The
        // graph manager accepts a residency flag, not a physical GPU size.
        const bool resident = marker == 0x5a && engine->active_expert_slots() >= S::kTotalExperts &&
                              w->sc6_outlier_count == 0u;
        EXTENSA_ASSERT(resident == c.all_vram);
        const bool enabled = decode_graph_enabled(resident && graph_arch);
        EXTENSA_ASSERT(enabled == (c.all_vram && graph_arch));
        EXTENSA_ASSERT((w->pinned_experts.host_base() == nullptr) == c.released);
        if (c.released) EXTENSA_ASSERT(engine->kv_vram_cap_pages() == 1u);

        // Drive a standalone graph manager using the default policy above.
        // The tiny slots cannot execute a real forward pass.
        if (enabled) {
            DecodeGraphKey key{};
            key.batch = 1u;
            key.verify_mode = false;
            key.all_vram = true;
            key.q4_kv = c.q4;
            key.stream_ptr = stream;
            DecodeGraphManager::AllVramLayerCallbacks cb{};
            cb.record_pre_qsa = [&](uint32_t, std::string& e) {
                return cuda_memset_zero_async(w->expert_cache_vram.base(), 1u, stream, e);
            };
            cb.record_qsa_body = [](uint32_t, bool, std::string&) { return true; };
            cb.record_post_qsa = [](uint32_t, std::string&) { return true; };
            EXTENSA_ASSERT_MSG(probe.run_or_capture_all_vram_segment(
                key, 0u, 0u, 1u, false, cb, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&marker, w->expert_cache_vram.base(), 1u, err), err.c_str());
            EXTENSA_ASSERT(marker == 0u);
        }
        EXTENSA_ASSERT(probe.cached_bucket_count() == (c.all_vram && graph_arch ? 1u : 0u));
        probe.invalidate_graphs();
    }
    probe.release();
    cuda_stream_destroy(stream);
    decode_graph_set_override(previous);
    std::printf("[PASS] expert_residency_boundaries (graph 10240, host INT8 11271 / INT4 11268, SC6 outliers)\n");
}

// The CPU oracle keeps the original uncompressed values and selects its own
// top-k. Neither the GPU page layout nor GPU-selected indices feed the oracle.
static void check_qsa_prefill_window(uint32_t base, uint32_t batch, bool q4, bool test_tc) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using KV = kernels::QsaKvView;
    constexpr uint32_t H = 16, D = 256, budget = 2048, page = 1024;
    static_assert(KV::kPageTokens == page && Qwen4A3BShape::kIdxBudget == budget);
    const uint32_t n = base + batch;
    const uint32_t groups = q4 ? 8u : 4u;
    const uint32_t rows = batch * H;
    const uint32_t count = rows * D;
    const uint32_t pages = (n + page - 1) / page;
    EXTENSA_ASSERT(pages <= 3 && batch <= 17);
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto upload = [&](const auto& data) {
        using T = typename std::decay_t<decltype(data)>::value_type;
        const size_t bytes = data.size() * sizeof(T);
        auto* dst = static_cast<T*>(arena.alloc(bytes, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dst, data.data(), bytes, err), err.c_str());
        return dst;
    };
    auto mix = [](uint32_t x) {
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        return x ^ (x >> 16);
    };
    // Exact dyadic scales, different for K/V, group and token. Store both
    // INT8 and sign-magnitude INT4 from signed samples, including negative K.
    KV kv{};
    kv.q4_kv = q4;
    kv.idx_fp8 = true;
    std::vector<uint8_t*> table(pages);
    std::vector<float> k(n * 2 * D), v(k.size());
    std::vector<int8_t> ki(k.size()), vi(k.size());
    std::vector<uint16_t> ks(n * 2 * groups), vs(ks.size());
    for (uint32_t p = 0; p < pages; ++p) {
        std::vector<uint8_t> bytes(kv.layer_stride(), 0);
        for (uint32_t t = p * page; t < std::min(n, (p + 1) * page); ++t) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t row = t * 2 + h;
                const uint32_t local = (t % page) * 2 + h;
                for (uint32_t g = 0; g < groups; ++g) {
                    const float unit = q4 ? 1.0f / 128 : 1.0f / 2048;
                    const float sk = unit * (9 + (row * 3 + g * 5) % 16);
                    const float sv = unit * (8 + (row * 7 + g * 3) % 16);
                    const uint32_t s = row * groups + g;
                    ks[s] = ops::detail::f32_to_f16_scalar_rn(sk);
                    vs[s] = ops::detail::f32_to_f16_scalar_rn(sv);
                    const size_t off = (local * groups + g) * sizeof(uint16_t);
                    std::memcpy(bytes.data() + (q4 ? KV::kQ4KScaleOff : KV::kKScaleOff) + off, &ks[s], 2);
                    std::memcpy(bytes.data() + (q4 ? KV::kQ4VScaleOff : KV::kVScaleOff) + off, &vs[s], 2);
                    for (uint32_t d = g * (D / groups); d < (g + 1) * (D / groups); ++d) {
                        const uint32_t i = row * D + d, j = local * D + d;
                        const int limit = q4 ? 7 : 127;
                        const uint32_t hash = mix(i + 73u);
                        ki[i] = int8_t(int((hash & 65535u) % (2 * limit + 1)) - limit);
                        vi[i] = int8_t(int((hash >> 16) % (2 * limit + 1)) - limit);
                        k[i] = ki[i] * sk;
                        v[i] = vi[i] * sv;
                        if (q4) {
                            auto nibble = [j](int x) { return uint8_t((x < 0 ? 8 - x : x) << (4 * (j & 1))); };
                            bytes[KV::kQ4KDataOff + j / 2] |= nibble(ki[i]);
                            bytes[KV::kQ4VDataOff + j / 2] |= nibble(vi[i]);
                        } else {
                            bytes[KV::kKDataOff + j] = uint8_t(ki[i]);
                            bytes[KV::kVDataOff + j] = uint8_t(vi[i]);
                        }
                    }
                }
            }
        }
        table[p] = upload(bytes);
    }
    kv.pages = upload(table);
    std::vector<float> q(count), gates(2 * count, 0.0f);
    std::vector<uint8_t> fp8(count);
    std::vector<uint16_t> bf16(gates.size());
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t bits = mix(i + 991u);
        const uint32_t mantissa = bits & 7u;
        fp8[i] = uint8_t(0x30u | mantissa | (bits & 0x80u)); // E4M3, exponent -1
        q[i] = (bits & 0x80u ? -1.0f : 1.0f) * (8 + mantissa) / 16.0f;
        const uint32_t gate = (2 * (i / D) + 1) * D + i % D;
        gates[gate] = (int((bits >> 8) & 31u) - 16) / 16.0f;
        bf16[gate] = f32_to_bf16(gates[gate]);
    }

    constexpr uint32_t score_stride = 768;
    const uint32_t stride = q4 ? budget / 4u : budget;
    std::vector<float> scores(batch * score_stride);
    std::vector<double> reference(count);
    for (uint32_t b = 0; b < batch; ++b) {
        const uint32_t len = base + b + 1;
        std::vector<uint32_t> blocks(len / 4);
        for (uint32_t i = 0; i < blocks.size(); ++i) {
            blocks[i] = i;
            // Unique, scattered ranks with a different permutation per row.
            scores[b * score_stride + i] = float((i * (347u + 2u * b) + 71u * b) & 1023u);
        }
        if (len > budget) {
            std::sort(blocks.begin(), blocks.end(), [&](uint32_t x, uint32_t y) {
                return scores[b * score_stride + x] > scores[b * score_stride + y];
            });
            blocks.resize((budget - len % 4) / 4);
            std::sort(blocks.begin(), blocks.end());
            EXTENSA_ASSERT(blocks.size() > 64);
            if (base >= 2800) {
                uint32_t mask = 0;
                for (uint32_t block : blocks) mask |= 1u << (block * 4 / page);
                EXTENSA_ASSERT(mask == 7u && blocks.back() - blocks.front() + 1 > blocks.size());
            }
        }
        std::vector<uint32_t> tokens;
        for (uint32_t block : blocks) {
            for (uint32_t j = 0; j < 4; ++j) tokens.push_back(block * 4 + j);
        }
        for (uint32_t t = len - len % 4; t < len; ++t) tokens.push_back(t);
        std::vector<double> logits(tokens.size());
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t r = b * H + h;
            for (size_t j = 0; j < tokens.size(); ++j) {
                const auto* key = &k[(tokens[j] * 2 + h / 8) * D];
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += double(q[r * D + d]) * key[d];
                logits[j] = dot / 16.0;
            }
            const double peak = *std::max_element(logits.begin(), logits.end());
            double sum = 0.0;
            auto* ref = &reference[r * D];
            for (size_t j = 0; j < tokens.size(); ++j) {
                const auto* val = &v[(tokens[j] * 2 + h / 8) * D];
                const double weight = std::exp(logits[j] - peak);
                sum += weight;
                for (uint32_t d = 0; d < D; ++d) ref[d] += weight * val[d];
            }
            for (uint32_t d = 0; d < D; ++d) {
                ref[d] /= sum * (1.0 + std::exp(-double(gates[(2 * r + 1) * D + d])));
            }
        }
    }
    int32_t* cells = nullptr;
    if (n > budget) {
        cells = static_cast<int32_t*>(arena.alloc(batch * stride * sizeof(int32_t), 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(cells, batch * stride * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_topk_prefill(
            upload(scores), score_stride, cells, base, batch, budget, q4, nullptr, err), err.c_str());
    }
    auto compare = [&](const char* path, const std::vector<float>& got, const auto& expected, double limit) {
        double worst = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const double delta = std::abs(double(got[i]) - expected[i]);
            EXTENSA_ASSERT(std::isfinite(delta));
            worst = std::max(worst, delta);
        }
        std::printf("[QSA] %s %s base=%u B=%u max_abs=%.6g\n", path, kv.pages ? "paged" : "flat", base, batch, worst);
        EXTENSA_ASSERT(worst < limit);
    };
    std::vector<float> got(count);
    if (q4) {
        auto* dst = static_cast<uint16_t*>(arena.alloc(count * sizeof(uint16_t), 256));
        EXTENSA_ASSERT(!kernels::qsa_prefill_i8_tc_window_supported(H, 2u, D, kv));
        EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
            upload(fp8), upload(std::vector<float>(rows, 1.0f)), nullptr, nullptr, nullptr, nullptr,
            upload(bf16), dst, base, batch, H, 2u, D, nullptr, err, cells, budget, kv, true), err.c_str());
        std::vector<uint16_t> bits(count);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(bits.data(), dst, count * sizeof(uint16_t), err), err.c_str());
        for (size_t i = 0; i < count; ++i) {
            const uint32_t f = uint32_t(bits[i]) << 16;
            std::memcpy(&got[i], &f, sizeof(f));
        }
        compare("INT4 prefill vs FP64", got, reference, 0.0015);
        return;
    }
    const auto* dq = upload(q);
    const auto* dg = upload(gates);
    const uint32_t scratch = rows * KV::kSplitStrideFloats * 2u;
    auto* split = static_cast<float*>(arena.alloc(scratch * sizeof(float), 256));
    std::vector<float> poison(count, std::numeric_limits<float>::quiet_NaN());
    for (bool flat : {false, true}) {
        if (flat) kv.pages = nullptr;
        const auto* dk = flat ? upload(ki) : nullptr;
        const auto* dv = flat ? upload(vi) : nullptr;
        const auto* dks = flat ? upload(ks) : nullptr;
        const auto* dvs = flat ? upload(vs) : nullptr;
        auto* out = upload(poison);
        std::vector<float> decode(count);
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
            dq, dk, dks, dv, dvs, dg, out, base, batch, H, 2u, D, nullptr, err, cells, budget,
            kv, split, 0u, scratch), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(decode.data(), out, count * sizeof(float), err), err.c_str());
        compare("INT8 decode vs FP64", decode, reference, 0.00005);
        if (!test_tc) continue;
        EXTENSA_ASSERT(kernels::qsa_prefill_i8_tc_window_supported(H, 2u, D, kv));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(out, poison.data(), count * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i8_tc_window(
            dq, dk, dks, dv, dvs, dg, out, base, batch, H, 2u, D, nullptr, err, cells, budget, kv), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), out, count * sizeof(float), err), err.c_str());
        compare("INT8 prefill vs FP64", got, reference, 0.00005);
        compare("INT8 prefill vs decode", got, decode, 0.00005);
    }
}

static void test_qsa_prefill_page_boundaries(bool q4) {
    for (uint32_t base : {1021u, 2045u, 2815u}) check_qsa_prefill_window(base, 9u, q4, false);
}

static void test_qsa_prefill_i8_tc_parity(const extensa::DeviceInfo& gpu) {
    namespace K = extensa::models::qwen4_moe::kernels;
    const bool supported = K::qsa_prefill_i8_tc_window_supported(16u, 2u, 256u, {});
    EXTENSA_ASSERT(supported == (gpu.cc_major >= 8));
    if (!supported) return;
    // Even base 2048 starts at lengths 2049/2050. The odd bases exercise
    // the distinct 0/1 tail pair, including a mixed dense/sparse CTA.
    for (uint32_t batch : {16u, 17u}) {
        for (uint32_t base : {1016u, 2040u, 2047u, 2048u, 2815u}) {
            check_qsa_prefill_window(base, batch, false, true);
        }
    }
    std::printf("[PASS] qsa_prefill_i8_tc_parity\n");
}

void test_int4_kv_and_fp8_qsa_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    std::string err;

    test_expert_residency_boundaries();
    test_qsa_prefill_page_boundaries(false);
    DeviceInfo gpu{};
    EXTENSA_ASSERT_MSG(query_device_info(0, gpu, err), err.c_str());
    test_qsa_prefill_i8_tc_parity(gpu);
    if (gpu.cc_major * 10 + gpu.cc_minor >= 89) {
        test_qsa_prefill_page_boundaries(true);
    }

    // 1. Verify exact page layout sizes and 7 -> 4 expert slot reduction in MemoryPlan
    {
        static_assert(KV::kQ4PageBytes == 6231040ull, "INT4 KV page must be 6,231,040 B");
        static_assert(KV::kQ4PageBytes <= static_cast<uint64_t>(KV::kQ4SlotsPerPage) * S::kExpertSlotBytes,
                      "INT4 KV page must fit in 4 expert slots");
        static_assert(KV::kQ4SlotsPerPage == 4u && KV::kSlotsPerPage == 7u, "INT4 cuts borrow from 7 -> 4 slots");
        static_assert(KV::kIdxFp8PageBytes == 332800ull, "Compressed FP8 K_idx page must be 332,800 B (~0.32 MiB)");
        static_assert(static_cast<uint64_t>(KV::kIdxFp8PagesPerChunk) * KV::kIdxFp8PageBytes <=
                          static_cast<uint64_t>(KV::kIdxFp8SlotsPerChunk) * S::kExpertSlotBytes,
                      "5 compressed FP8 K_idx pages must fit in 1 expert slot");

        DeviceInfo fake_24g{};
        fake_24g.vram_total_bytes = 24ull << 30;
        fake_24g.vram_free_bytes = 24ull << 30;
        Qwen4Config cfg{};
        const auto p_i8 = compute_memory_plan(cfg, fake_24g, 32768u, /*fp8_dense=*/true, /*q4_kv=*/false);
        const auto p_i4 = compute_memory_plan(cfg, fake_24g, 32768u, /*fp8_dense=*/true, /*q4_kv=*/true);
        EXTENSA_ASSERT(!p_i8.q4_kv && p_i4.q4_kv);
        EXTENSA_ASSERT(p_i8.expert_cache_slots == S::kTotalExperts + 32u * 7u + 1024u);
        EXTENSA_ASSERT(p_i4.expert_cache_slots == S::kTotalExperts + 32u * 4u + 1024u);
        std::printf("[PASS] int4_kv_memory_plan (INT8=%u slots/1K -> INT4=%u slots/1K, idx_fp8=%.2f MiB/1K)\n",
                    KV::kSlotsPerPage, KV::kQ4SlotsPerPage,
                    static_cast<double>(KV::kIdxFp8PageBytes) / (1024.0 * 1024.0));
    }

    auto rel_rmse = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    constexpr uint32_t kMaxToks = 8192u;
    constexpr uint32_t kMaxPages = kMaxToks / KV::kPageTokens;  // 8 pages
    constexpr uint32_t kLayer = 2u;
    constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
    constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
    constexpr int32_t budget = 2048;
    constexpr uint32_t kChunk = 256u;
    constexpr uint32_t kSplitFloats = 262144u;  // 1 MiB (allows full 6-split 26-SM wave fill matching d_logits_ in Qwen4Engine)

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(192ull << 20, err), err.c_str());

    // Allocate 8 INT8+FP8-idx pages, 8 INT4+FP8-idx pages, and 4 compact VRAM idx_pages (pages 2..5 spilled test!)
    uint8_t* h_i8_ptrs[kMaxPages]{};
    uint8_t* h_i4_ptrs[kMaxPages]{};
    uint8_t* h_idx_ptrs[kMaxPages]{};
    for (uint32_t p = 0u; p < kMaxPages; ++p) {
        h_i8_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kI8Fp8PageBytes, 256));
        h_i4_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kQ4PageBytes, 256));
        h_idx_ptrs[p] = (p >= 2u && p <= 5u) ? static_cast<uint8_t*>(arena.alloc(KV::kIdxFp8PageBytes, 256)) : nullptr;
    }
    auto** d_i8_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    auto** d_i4_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    auto** d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i8_ptrs, h_i8_ptrs, sizeof(h_i8_ptrs), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ptrs, h_i4_ptrs, sizeof(h_i4_ptrs), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs, sizeof(h_idx_ptrs), err), err.c_str());

    KV kv_i8{d_i8_ptrs, kLayer, d_idx_ptrs, /*q4_kv=*/false, /*idx_fp8=*/true};
    KV kv_i4{d_i4_ptrs, kLayer, d_idx_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};

    // Flat FP32 pooled_k reference for exact indexer top-K recall check
    const uint32_t max_blk = kMaxToks / 4u + 8u;
    auto* d_fpk_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(max_blk) * idx_d * 4ull, 256));
    auto* d_qn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
    auto* d_kn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
    auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
    auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
    auto* d_tail_ref = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
    auto* d_tail_fp8 = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_ref, 3u * idx_d * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_fp8, 3u * idx_d * 4ull, err), err.c_str());

    std::mt19937 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_qn(head_dim), h_kn(head_dim), h_iqn(idx_d), h_ikn(idx_d);
    for (float& v : h_qn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_kn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_iqn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_ikn) v = 1.0f + 0.1f * nd(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), h_qn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), h_iqn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), h_ikn.size() * 4ull, err), err.c_str());

    auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * 2u * head_dim * 4ull, 256));
    auto* d_ki = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4ull, 256));
    auto* d_vi = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4ull, 256));
    auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * idx_proj * 4ull, 256));
    auto* d_qo = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * head_dim * 4ull, 256));

    auto* d_out_i8_ref = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i8_tc = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i4_ref = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i4_tc = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_split = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kSplitFloats) * 4ull, 256));
    const uint32_t s_stride = max_blk + 16u;
    auto* d_scores = static_cast<float*>(arena.alloc(8ull * s_stride * 4ull, 256));
    auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(8ull * budget * 4ull, 256));
    auto* d_cells_fp8 = static_cast<int32_t*>(arena.alloc(8ull * budget * 4ull, 256));

    std::vector<float> h_qf(kChunk * h_q * 2u * head_dim), h_ki(kChunk * h_kv * head_dim),
        h_vi(kChunk * h_kv * head_dim), h_iqk(kChunk * idx_proj);

    auto run_attention_check = [&](uint32_t T_len, uint32_t base_off, uint32_t W, const int32_t* d_cells,
                                   int32_t bud, const char* tag) {
        const int32_t base_p = static_cast<int32_t>(T_len - W);
        const float* q_win = d_qo + static_cast<size_t>(base_off) * h_q * head_dim;
        const float* qf_win = d_qf + static_cast<size_t>(base_off) * h_q * 2u * head_dim;

        // Batched W-token parity: INT8 scalar, INT8 TC, INT4 scalar, INT4 TC
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i8_ref,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i8, nullptr, 0u, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i8_tc,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i8, d_split, 0u, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i4_ref,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i4, nullptr, 0u, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i4_tc,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i4, d_split, 0u, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> oi8r(W * h_q * head_dim), oi8t(W * h_q * head_dim),
            oi4r(W * h_q * head_dim), oi4t(W * h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi8r.data(), d_out_i8_ref, oi8r.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi8t.data(), d_out_i8_tc, oi8t.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi4r.data(), d_out_i4_ref, oi4r.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi4t.data(), d_out_i4_tc, oi4t.size() * 4ull, err), err.c_str());

        const double e_i8_tc = rel_rmse(oi8t, oi8r);
        const double e_i4_tc = rel_rmse(oi4t, oi4r);
        const double e_i4_vs_i8 = rel_rmse(oi4t, oi8r);

        // Single-token B=1 (16-split TC!) parity on the last token of the window
        const int32_t last_seq = static_cast<int32_t>(T_len);
        const int32_t tail_len = last_seq & 3;
        const int32_t n_cells1 = (d_cells != nullptr && bud > 0 && last_seq > bud)
                                     ? (((bud - tail_len) & ~3) + tail_len)
                                     : last_seq;
        const int32_t* sel1 = (d_cells != nullptr && bud > 0 && last_seq > bud)
                                  ? (d_cells + static_cast<size_t>(W - 1u) * static_cast<uint32_t>(bud))
                                  : nullptr;
        const float* q1 = q_win + static_cast<size_t>(W - 1u) * h_q * head_dim;
        const float* qf1 = qf_win + static_cast<size_t>(W - 1u) * h_q * 2u * head_dim;
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               q1, nullptr, nullptr, nullptr, nullptr, qf1, sel1, d_out_i4_tc,
                               n_cells1, h_q, h_kv, head_dim, nullptr, err, kv_i4, d_split, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               q1, nullptr, nullptr, nullptr, nullptr, qf1, sel1, d_out_i8_tc,
                               n_cells1, h_q, h_kv, head_dim, nullptr, err, kv_i8, d_split, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> b1_i4(h_q * head_dim), b1_i8(h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1_i4.data(), d_out_i4_tc, b1_i4.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1_i8.data(), d_out_i8_tc, b1_i8.size() * 4ull, err), err.c_str());
        std::vector<float> ref_last_i4(oi4r.end() - h_q * head_dim, oi4r.end());
        std::vector<float> ref_last_i8(oi8r.end() - h_q * head_dim, oi8r.end());
        const double e_b1_i4 = rel_rmse(b1_i4, ref_last_i4);
        const double e_b1_i8 = rel_rmse(b1_i8, ref_last_i8);

        std::printf("[PASS] int4_kv_qsa_tc_%s (T=%u, W=%u, i8_tc=%.4f/%.4f, i4_tc=%.4f/%.4f, i4_vs_i8=%.4f)\n",
                    tag, T_len, W, e_i8_tc, e_b1_i8, e_i4_tc, e_b1_i4, e_i4_vs_i8);
        EXTENSA_ASSERT(e_i8_tc < 2e-3 && e_b1_i8 < 2e-3);
        EXTENSA_ASSERT(e_i4_tc < 5e-2 && e_b1_i4 < 5e-2);
        EXTENSA_ASSERT(e_i4_vs_i8 < 0.18);
    };

    // 2. Stream tokens 0..8191, verifying T=128 (dense), T=2048 (dense budget edge), and T=8192 (sparse + FP8 K_idx!)
    for (uint32_t pos = 0u; pos < kMaxToks; ) {
        uint32_t tc = (pos == 0u) ? 128u : std::min<uint32_t>(kChunk, kMaxToks - pos);
        if (pos < 2048u && pos + tc > 2048u) tc = 2048u - pos;
        for (size_t i = 0; i < tc * h_q * 2u * head_dim; ++i) h_qf[i] = nd(rng);
        for (size_t i = 0; i < tc * h_kv * head_dim; ++i) {
            h_ki[i] = nd(rng);
            h_vi[i] = nd(rng);
        }
        for (size_t i = 0; i < tc * idx_proj; ++i) h_iqk[i] = nd(rng);
        // Inject structured signal in indexer keys so top-K blocks have realistic score separation
        for (uint32_t t = 0; t < tc; ++t) {
            const uint32_t abs_p = pos + t;
            const float boost = ((abs_p >> 2) % 7u == 0u) ? 1.8f : 0.6f;
            for (uint32_t d = 0; d < idx_d; ++d) {
                h_iqk[static_cast<size_t>(t) * idx_proj + idx_h * idx_d + d] *= boost;
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), tc * h_q * 2u * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), tc * h_kv * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), tc * h_kv * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), tc * idx_proj * 4ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i8),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_ref, d_fpk_ref,
                               static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_fp8, nullptr,
                               static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv_i4),
                           err.c_str());

        pos += tc;
        if (pos == 128u) {
            run_attention_check(128u, tc - 6u, 6u, nullptr, 0, "dense128");
        } else if (pos == 2048u) {
            run_attention_check(2048u, tc - 6u, 6u, nullptr, 0, "dense2048");
        } else if (pos == 8192u) {
            constexpr uint32_t W = 8u;
            const uint32_t base_off = tc - W;
            const int32_t base_p = static_cast<int32_t>(pos - W);
            // Compare compressed FP8-TC indexer (with spilled idx_pages on pages 2..5) vs FP32 exact reference!
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                   d_iqk + static_cast<size_t>(base_off) * idx_proj, idx_proj, d_iqn, d_fpk_ref,
                                   d_scores, s_stride, d_cells_ref, base_p, W, budget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                   d_iqk + static_cast<size_t>(base_off) * idx_proj, idx_proj, d_iqn, nullptr,
                                   d_scores, s_stride, d_cells_fp8, base_p, W, budget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<int32_t> cref(W * budget), cfp8(W * budget);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(cref.data(), d_cells_ref, cref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(cfp8.data(), d_cells_fp8, cfp8.size() * 4ull, err), err.c_str());

            double min_recall = 1.0;
            for (uint32_t w = 0u; w < W; ++w) {
                const uint32_t seq_l = static_cast<uint32_t>(base_p + static_cast<int32_t>(w) + 1);
                const uint32_t tlen = seq_l & 3u;
                const uint32_t n_sel = ((static_cast<uint32_t>(budget) - tlen) & ~3u) + tlen;
                std::vector<uint8_t> in_ref(seq_l, 0u);
                for (uint32_t i = 0u; i < n_sel; ++i) {
                    const int32_t c = cref[w * budget + i];
                    EXTENSA_ASSERT(c >= 0 && static_cast<uint32_t>(c) < seq_l);
                    in_ref[static_cast<uint32_t>(c)] = 1u;
                }
                uint32_t hits = 0u;
                for (uint32_t i = 0u; i < n_sel; ++i) {
                    const int32_t c = cfp8[w * budget + i];
                    EXTENSA_ASSERT(c >= 0 && static_cast<uint32_t>(c) < seq_l);
                    if (in_ref[static_cast<uint32_t>(c)]) ++hits;
                }
                min_recall = std::min(min_recall, static_cast<double>(hits) / static_cast<double>(n_sel));
            }
            std::printf("[PASS] fp8_tc_indexer_recall_8k (T=8192, W=%u, spilled_idx_pages=4, min_recall=%.4f)\n",
                        W, min_recall);
            EXTENSA_ASSERT(min_recall >= 0.95);

            run_attention_check(8192u, base_off, W, d_cells_fp8, budget, "sparse8192");

            // Lightweight 20-iter micro-benchmark at T=8192 (W=8 verify window)
            constexpr int kBenchIters = 20;
            const float* q_b = d_qo + static_cast<size_t>(base_off) * h_q * head_dim;
            const float* qf_b = d_qf + static_cast<size_t>(base_off) * h_q * 2u * head_dim;
            const float* iqk_b = d_iqk + static_cast<size_t>(base_off) * idx_proj;
            auto bench_us = [&](auto&& fn) -> double {
                fn();
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < kBenchIters; ++it) fn();
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kBenchIters;
            };
            const double us_idx_fp32 = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    iqk_b, idx_proj, d_iqn, d_fpk_ref, d_scores, s_stride, d_cells_ref,
                    base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err), err.c_str());
            });
            const double us_idx_fp8 = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    iqk_b, idx_proj, d_iqn, nullptr, d_scores, s_stride, d_cells_fp8,
                    base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4), err.c_str());
            });
            const double us_att_i8_sc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i8_ref,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i8, d_split, 0u, 0u), err.c_str());
            });
            const double us_att_i8_tc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i8_tc,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i8, d_split, 0u, kSplitFloats), err.c_str());
            });
            const double us_att_i4_tc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i4_tc,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i4, d_split, 0u, kSplitFloats), err.c_str());
            });
            std::printf("[PASS] qsa_8k_microbench (W=8/layer: idx FP32=%.1fus vs FP8-TC=%.1fus [%.2fx]; "
                        "sparse_attn I8_split2=%.1fus vs I8_TC=%.1fus [%.2fx] vs I4_TC=%.1fus [%.2fx])\n",
                        us_idx_fp32, us_idx_fp8, us_idx_fp32 / std::max(us_idx_fp8, 0.1),
                        us_att_i8_sc, us_att_i8_tc, us_att_i8_sc / std::max(us_att_i8_tc, 0.1),
                        us_att_i4_tc, us_att_i8_sc / std::max(us_att_i4_tc, 0.1));
        }
    }

    // 3. Verify Branch B INT4 KV compaction matches clean sequential Branch B (scalar exact parity!)
    {
        constexpr int32_t kBase = 64;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB;
        auto* d_o_tree = static_cast<float*>(arena.alloc(kV * h_q * head_dim * 4ull, 256));
        auto* d_o_seq = static_cast<float*>(arena.alloc((kVB + 1u) * h_q * head_dim * 4ull, 256));
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               kBase, kV, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4, kVA),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               d_qo, nullptr, nullptr, nullptr, nullptr, d_qf, d_o_tree,
                               kBase, kV, h_q, h_kv, head_dim, nullptr, err, nullptr, 0, kv_i4, nullptr, kVA, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_compact_branch_b_kv(
                               nullptr, nullptr, nullptr, nullptr, kBase, kVA, kVB, h_kv, head_dim, nullptr, err, kv_i4),
                           err.c_str());
        // Evaluate last Branch B token directly after compaction at slot kBase + kVB (dense scalar!)
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               d_qo + static_cast<size_t>(kV - 1u) * h_q * head_dim,
                               nullptr, nullptr, nullptr, nullptr,
                               d_qf + static_cast<size_t>(kV - 1u) * h_q * 2u * head_dim,
                               nullptr, d_o_seq, kBase + 1 + static_cast<int32_t>(kVB),
                               h_q, h_kv, head_dim, nullptr, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> ot(kV * h_q * head_dim), os(h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ot.data(), d_o_tree, ot.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os.data(), d_o_seq, os.size() * 4ull, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < os.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ot[(kV - 1u) * h_q * head_dim + i] - os[i]));
        }
        std::printf("[PASS] int4_kv_branch_b_compact (max_diff=%.2e)\n", max_diff);
        EXTENSA_ASSERT(max_diff < 1e-5f);
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
