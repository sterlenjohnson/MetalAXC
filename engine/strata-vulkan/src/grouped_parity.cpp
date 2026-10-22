// grouped_parity.cpp - Vulkan port of UnbiasedStrata's native_grouped_parity (down kernel focus).

#include "vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace svk;

static size_t type_size(int t) {
    switch (t) {
        case 21: return 110;
        case 22: return 82;
        case 23: return 136;
        default: return 0;
    }
}

static std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t bs = type_size(t);
    const int64_t blocks_per_row = n / 256;
    const size_t rb = (size_t) blocks_per_row * bs;
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const int e = ex(rng);
        uint16_t h = (uint16_t)((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
        std::memcpy(&w[o], &h, 2);
    }
    return w;
}

struct Setup {
    int gu, dt;
    int64_t H, FF;
    int T, K, cap, n_blobs;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<float> x;
    std::vector<uint32_t> xq_ds;
    std::vector<int8_t>   xq_qs;
    std::vector<int> ent_tok;
    std::vector<int> ent_dst;
    std::vector<int> grp_sizes;
    std::vector<int> grp_start;

    Setup(int gu_, int dt_, int64_t H_, int64_t FF_, int tokens, int kpt, int blobs_n, std::mt19937& rng)
        : gu(gu_), dt(dt_), H(H_), FF(FF_), T(tokens), K(kpt), cap(tokens*kpt), n_blobs(blobs_n) {
        blobs.resize(n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            auto blob = random_rows(gu, 2 * FF, H, rng);
            auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            blobs[b] = blob;
        }
        x.resize((size_t)T * H);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);

        // quantize x to q8_1 on CPU
        xq_ds.assign((size_t)T * (H/32), 0);
        xq_qs.assign((size_t)T * H, 0);
        auto to_f16 = [](float v)->uint16_t {
            uint32_t b; memcpy(&b, &v, 4);
            uint32_t sign = (b >> 16) & 0x8000;
            int exp = (int)((b >> 23) & 0xff) - 127 + 15;
            uint32_t man = b & 0x7fffff;
            if (exp <= 0) return (uint16_t)sign;
            if (exp >= 31) return (uint16_t)(sign | 0x7c00);
            uint32_t m = man >> 13;
            uint32_t rem = man & 0x1fff;
            if (rem > 0x1000 || (rem == 0x1000 && (m & 1))) { m++; if (m == 0x400) { m = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7c00); } }
            return (uint16_t)(sign | (exp << 10) | m);
        };
        for (int t = 0; t < T; ++t) {
            for (int64_t blk = 0; blk < H/32; ++blk) {
                float amax = 0, sum = 0;
                for (int l = 0; l < 32; ++l) {
                    float v = x[(size_t)t*H + blk*32 + l];
                    amax = std::max(amax, std::fabs(v));
                    sum += v;
                }
                float d = amax / 127.0f;
                if (d > 65504.0f) d = 65504.0f;
                for (int l = 0; l < 32; ++l) {
                    float v = x[(size_t)t*H + blk*32 + l];
                    int q = 0;
                    if (amax != 0.0f) {
                        float qq = std::round(v / d);
                        if (qq > 127) qq = 127; if (qq < -127) qq = -127;
                        q = (int)qq;
                    }
                    xq_qs[(size_t)t*H + blk*32 + l] = (int8_t)q;
                }
                uint16_t dh = to_f16(d);
                uint16_t sh = to_f16(sum);
                xq_ds[(size_t)t*(H/32) + blk] = (uint32_t)dh | ((uint32_t)sh << 16);
            }
        }

        std::uniform_int_distribution<int> tk(0, T-1);
        ent_tok.resize(cap);
        for (int e = 0; e < cap; ++e) ent_tok[e] = tk(rng);
        ent_dst.resize(cap);
        for (int i = 0; i < cap; ++i) ent_dst[i] = i;
        std::shuffle(ent_dst.begin(), ent_dst.end(), rng);

        // plan: 3 groups
        grp_sizes = {1, 2, 4};
        std::vector<int> sz;
        int used = 0;
        for (int m : grp_sizes) {
            m = std::min(m, cap - used);
            if (m <= 0) break;
            sz.push_back(m);
            used += m;
        }
        grp_sizes = sz;
        grp_start.resize(grp_sizes.size() + 1);
        grp_start[0] = 0;
        for (size_t i = 0; i < grp_sizes.size(); ++i) grp_start[i+1] = grp_start[i] + grp_sizes[i];
    }
};

int main() {
    Ctx ctx(true);
    const std::string shader_dir = "build";
    auto make = [&](const std::string& spv, uint32_t push, uint32_t binds) {
        return ctx.make_pipeline(spv, shader_dir + "/" + spv, push, binds, true);
    };

    Pipeline gu22 = make("grouped_gu_type22.spv", 20, 6);
    Pipeline gu21 = make("grouped_gu_type21.spv", 20, 6);
    Pipeline down21_v1 = make("grouped_down_type21_entries1.spv", 32, 6);
    Pipeline down21_new = make("grouped_down_type21_entries4.spv", 32, 6);
    Pipeline down23_v1 = make("grouped_down_type23_entries1.spv", 32, 6);
    Pipeline down23_new = make("grouped_down_type23_entries4.spv", 32, 6);
    Pipeline swiglu = make("swiglu_q8_1.spv", 12, 4);

    std::mt19937 rng(316);

    int total_fail = 0;
    int total_written = 0;
    auto run_pair = [&](int gu, int dt, int64_t H, int64_t FF, int base, const std::vector<int>& sizes) {
        Setup S(gu, dt, H, FF, 6, 4, 9, rng);
        // replan groups
        std::vector<int> sz;
        int usedp = base;
        for (int m : sizes) {
            m = std::min(m, (int)S.cap - usedp);
            if (m <= 0) break;
            sz.push_back(m);
            usedp += m;
        }
        S.grp_sizes = sz;
        S.grp_start.assign(sz.size()+1, 0);
        if (!sz.empty()) {
            S.grp_start[0] = base;
            for (size_t i = 0; i < sz.size(); ++i) S.grp_start[i+1] = S.grp_start[i] + sz[i];
        } else {
            S.grp_start = {base};
        }

        // per-expert gu and down buffers
        size_t gu_row = type_size(gu) * (H / 256);
        size_t down_row = type_size(dt) * (FF / 256);
        size_t gu_bytes = (size_t)(2 * FF) * gu_row;
        size_t down_bytes = (size_t)H * down_row;
        std::vector<VkBuffer> gu_bufs(S.n_blobs), down_bufs(S.n_blobs);
        for (int b = 0; b < S.n_blobs; ++b) {
            gu_bufs[b] = ctx.make_device_buffer(S.blobs[b].data(), gu_bytes);
            down_bufs[b] = ctx.make_device_buffer(S.blobs[b].data() + gu_bytes, down_bytes);
        }

        // upload x
        VkBuffer xdsbuf = ctx.make_host_buffer(S.xq_ds.data(), S.xq_ds.size()*sizeof(uint32_t));
        VkBuffer xqsbuf = ctx.make_host_buffer(S.xq_qs.data(), S.xq_qs.size()*sizeof(int8_t));
        VkBuffer dstbuf = ctx.make_host_buffer(S.ent_dst.data(), S.ent_dst.size()*sizeof(int));

        size_t gsz = (size_t)S.cap * FF * sizeof(float);
        VkBuffer gatebuf = ctx.make_buffer((VkDeviceSize)gsz, true);
        VkBuffer upbuf = ctx.make_buffer((VkDeviceSize)gsz, true);
        VkBuffer hqds = ctx.make_buffer((VkDeviceSize)S.cap*(FF/32)*sizeof(uint32_t), true);
        VkBuffer hqqs = ctx.make_buffer((VkDeviceSize)S.cap*FF*sizeof(int8_t), true);
        VkBuffer outbuf = ctx.make_buffer((VkDeviceSize)S.cap * H * sizeof(float), false);

        Pipeline* guPipe = (gu == 22) ? &gu22 : &gu21;

        int used_entries = S.grp_start.empty() ? 0 : S.grp_start.back();
        // map entry -> group
        std::vector<int> entry_group(S.cap, -1);
        for (size_t g = 0; g < S.grp_sizes.size(); ++g) {
            for (int e = S.grp_start[g]; e < S.grp_start[g+1]; ++e) entry_group[e] = (int)g;
        }
        // gate/up pass: per entry
        for (int e = base; e < used_entries; ++e) {
            int g = entry_group[e];
            int expert = g % S.n_blobs;
            ctx.write_buffers(*guPipe, {{gu_bufs[expert], gu_bytes}, {gu_bufs[expert], gu_bytes},
                {xdsbuf, (VkDeviceSize)S.T*(H/32)*sizeof(uint32_t)},
                {xqsbuf, (VkDeviceSize)S.T*H*sizeof(int8_t)},
                {gatebuf, (VkDeviceSize)gsz}, {upbuf, (VkDeviceSize)gsz}});
            struct { uint32_t n_in, n_ff, token, entry, n_blocks_in; } pc = {
                (uint32_t)H, (uint32_t)FF, (uint32_t)S.ent_tok[e], (uint32_t)e, (uint32_t)(H/32) };
            VkCommandBuffer cmd = ctx.begin_one_shot();
            ctx.bind(cmd, *guPipe);
            ctx.push(cmd, *guPipe, &pc, sizeof(pc));
            vkCmdDispatch(cmd, 2*(uint32_t)FF, 1, 1);
            ctx.end_one_shot(cmd);
        }

        // swiglu pass
        {
            struct { uint32_t n_ff, n_entries, base_entry; } pc = { (uint32_t)FF, (uint32_t)(used_entries - base), (uint32_t)base };
            ctx.write_buffers(swiglu, {{gatebuf, (VkDeviceSize)gsz}, {upbuf, (VkDeviceSize)gsz},
                {hqqs, (VkDeviceSize)S.cap*FF*sizeof(int8_t)}, {hqds, (VkDeviceSize)S.cap*(FF/32)*sizeof(uint32_t)}});
            VkCommandBuffer cmd = ctx.begin_one_shot();
            ctx.bind(cmd, swiglu);
            ctx.push(cmd, swiglu, &pc, sizeof(pc));
            vkCmdDispatch(cmd, (uint32_t)S.cap * ((uint32_t)FF / 32u), 1, 1);
            ctx.end_one_shot(cmd);
        }

        Pipeline* dv1 = (dt == 21) ? &down21_v1 : &down23_v1;
        Pipeline* dnew = (dt == 21) ? &down21_new : &down23_new;

        uint32_t nb = (uint32_t)(FF / 256);
        uint32_t hb = (uint32_t)(FF / 32);
        uint32_t d_row_blocks = (uint32_t)(FF / 256);

        // init outbuf to NaN (0xFF)
        memset(ctx.map(outbuf), 0xFF, (size_t)S.cap * H * sizeof(float));
        ctx.unmap(outbuf);
        // v1: per entry, grouped by expert
        std::vector<int> entry_group2(S.cap, -1);
        for (size_t g = 0; g < S.grp_sizes.size(); ++g)
            for (int e = S.grp_start[g]; e < S.grp_start[g+1]; ++e) entry_group2[e] = (int)g;
        for (int e = base; e < used_entries; ++e) {
            int g = entry_group2[e];
            int expert = g % S.n_blobs;
            ctx.write_buffers(*dv1, {{down_bufs[expert], down_bytes}, {down_bufs[expert], down_bytes},
                {hqds, (VkDeviceSize)S.cap*(FF/32)*sizeof(uint32_t)},
                {hqqs, (VkDeviceSize)S.cap*FF*sizeof(int8_t)},
                {dstbuf, (VkDeviceSize)S.cap*sizeof(int)},
                {outbuf, (VkDeviceSize)S.cap*H*sizeof(float)}});
            struct { uint32_t n_ff, n_embd, n_entries, base_entry, down_base_block, d_row_blocks, nb, hb; } pc = {
                (uint32_t)FF, (uint32_t)H, 1, (uint32_t)e, 0, d_row_blocks, nb, hb };
            VkCommandBuffer cmd = ctx.begin_one_shot();
            ctx.bind(cmd, *dv1);
            ctx.push(cmd, *dv1, &pc, sizeof(pc));
            vkCmdDispatch(cmd, (uint32_t)H, 1, 1);
            ctx.end_one_shot(cmd);
        }

        std::vector<float> out_v1(S.cap * H);
        {
            auto rb = ctx.read_back(outbuf, (VkDeviceSize)S.cap * H * sizeof(float));
            memcpy(out_v1.data(), rb.data(), rb.size());
        }

        // clear outbuf (new pass overwrites entries it handles; ensure all entries handled)
        // new: batches of up to 4, per group (same expert)
        for (size_t g = 0; g < S.grp_sizes.size(); ++g) {
            int expert = (int)g % S.n_blobs;
            int e0 = S.grp_start[g], e1 = S.grp_start[g+1];
            for (int e = e0; e < e1; e += 4) {
                int n = std::min(4, e1 - e);
                ctx.write_buffers(*dnew, {{down_bufs[expert], down_bytes}, {down_bufs[expert], down_bytes},
                    {hqds, (VkDeviceSize)S.cap*(FF/32)*sizeof(uint32_t)},
                    {hqqs, (VkDeviceSize)S.cap*FF*sizeof(int8_t)},
                    {dstbuf, (VkDeviceSize)S.cap*sizeof(int)},
                    {outbuf, (VkDeviceSize)S.cap*H*sizeof(float)}});
                struct { uint32_t n_ff, n_embd, n_entries, base_entry, down_base_block, d_row_blocks, nb, hb; } pc = {
                    (uint32_t)FF, (uint32_t)H, (uint32_t)n, (uint32_t)e, 0, d_row_blocks, nb, hb };
                VkCommandBuffer cmd = ctx.begin_one_shot();
                ctx.bind(cmd, *dnew);
                ctx.push(cmd, *dnew, &pc, sizeof(pc));
                vkCmdDispatch(cmd, (uint32_t)H, 1, 1);
                ctx.end_one_shot(cmd);
            }
        }

        std::vector<float> out_new(S.cap * H);
        {
            auto rb = ctx.read_back(outbuf, (VkDeviceSize)S.cap * H * sizeof(float));
            memcpy(out_new.data(), rb.data(), rb.size());
        }

        size_t diff = 0, written = 0;
        for (size_t i = 0; i < out_v1.size(); ++i) {
            uint32_t a, b;
            memcpy(&a, &out_v1[i], 4);
            memcpy(&b, &out_new[i], 4);
            if (a != b) diff++;
        }
        for (float v : out_v1) {
            uint32_t u; memcpy(&u, &v, 4);
            if (u != 0xFFFFFFFFu) written++;
        }
        std::printf("IQ%d/IQ%d %5lld x %4lld base %d ngrp %zu: v1 vs new %zu/%zu differ, %zu written  %s%s\n",
                    gu, dt, (long long)H, (long long)FF, base, S.grp_sizes.size(), diff, out_v1.size(), written,
                    diff == 0 ? "bitwise equal" : "FAIL",
                    written == 0 ? " (nothing written)" : "");
        if (written > 0) { total_written += (int)written; if (diff > 0) total_fail++; }
    };

    std::vector<std::pair<int,int>> pairs = {{22,21},{21,23}};
    std::vector<std::vector<int>> plans = { {1,2,4}, {0,1,2,3,5,8,24}, {}, {8,4}, {32,1} };
    // cap is 24; clamp happens inside
    for (auto& pr : pairs) {
        for (auto& pl : plans) {
            // skip plans that exceed cap after base 7
            for (int base : {0, 7}) {
                // empty plan only once
                if (pl.empty() && base != 0) continue;
                run_pair(pr.first, pr.second, 2048, 512, base, pl);
            }
        }
    }

    std::printf("grouped_parity: %d failures, %d floats written\n", total_fail, total_written);
    return total_fail ? 1 : 0;
}
