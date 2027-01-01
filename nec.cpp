/*
Copyright © 2027 Daniel Berzinskas

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), 
to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, 
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, 
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, 
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/
// nec.cpp - NEC (Nilla's Efficient Codec): low-bitrate audio codec with lossless mode.
//
// Build:  g++ -O3 -std=c++17 -pthread -o nec nec.cpp
//         Visual Studio: configuration Release | x64 (C++17). A Debug build is 10-30x slower because of
//         checked containers and no optimisation; it is not representative of the codec's speed.
//         -DLBC_NO_GUI builds the command-line codec without the web GUI (no sockets, no threads needed).
// Usage:  nec enc in.wav out.lbc [-b bps] [-sr 32000|40000] [-n 512|1024|2048|4096] [-bw hz] [-ts pct] [-mono]
//         nec dec in.lbc out.wav [-r]        (-r: resample back to the original rate)
//         nec eval in.wav [out.wav] [-b bps] (encode+decode, prints rate / SNR / speed)
//         nec gen out.wav [seconds]          (synthetic music-like test signal)
//         nec gui [-p port] [-nobrowser]     local web GUI (A/B player, spectrograms), see below
//         nec selftest
//         nec                                  Qt window (when built with Qt 6 Widgets; same as "nec gui")
//         nec html [-p port] [-nobrowser]      browser interface, this computer only
//         nec web [-p port]                    browser interface for everyone who can reach this computer (default port 8080)
//   -pitch / -nopitch: pitch pre/post-filter: moves quantisation noise under the
//        harmonics of voiced sound at no measurable SNR cost. Useful for any strongly harmonic material.
//   -ts: transient sensitivity in % (default 100). Higher = more short blocks (less pre-echo / smearing,
//        but coarser frequency resolution during those frames); lower = the opposite. Encoder-only.
//
// Design
//  * MDCT with a power-complementary "Vorbis" window and three block sizes per frame:
//    1 x N (long), N/256 x 256 and N/128 x 128. Overlap slope = the smaller neighbouring block, so any
//    sequence of block types reconstructs perfectly. The detector looks at energy jumps on a 128-sample
//    grid and also switches the neighbouring frame when an attack sits in the window overlap zone
//    (otherwise its long window smears the attack).
//  * Mid-range detail: inside a short/mid frame each band may be "merged": its coefficients are
//    transformed across the frame's blocks (orthonormal DCT-IV), trading time resolution for frequency
//    resolution, so sustained notes under a drum hit stay compact instead of needing pulses in every
//    block. One flag per band, chosen by the encoder; the rest of the codec structure is unchanged.
//  * Treble temporal envelope (TES): in long frames the noise-filled bands above 4 kHz are synthesised
//    separately and shaped in time, one gain per 128 samples, sent only when the treble level departs
//    from what the decoder would produce anyway. Gains are relative to that smooth level model (no
//    per-frame renormalisation) and interpolated across frame boundaries, so decays do not flutter.
//    Below 12 kbps/channel treble-only events (hi-hats) are left to TES and do not switch blocks.
//  * Per-band energy envelope (1.5 dB or 3 dB steps), predicted from the previous block (frequency-
//    mapped, so it also works across block-size changes), coded with context-adaptive range-coder models.
//  * Bit allocation is derived *from the decoded envelope + remaining bit budget* with integer-only
//    math -> zero allocation side info, identical on both sides. Bands above ~5 kHz are noise-only at
//    low rates; the region where bands are narrow enough to take pulses (and the HF de-emphasis)
//    widens as the bitrate rises, so more real treble is coded at higher rates.
//  * Shape: PVQ (pyramid vector quantiser) with exact enumeration coding and a CELT-style spreading
//    rotation. Band energy is always preserved.
//  * Bands without pulses are noise-filled at the transmitted energy; above the pulse bandwidth only a
//    coarse envelope is sent (cheap BWE).
//  * Pitch pre/post-filter (optional): a cross-faded comb filter, exactly
//    invertible) that shapes the quantisation noise to follow the harmonics of voiced speech.
//  * GUI (`nec gui`): the exe serves one embedded page on 127.0.0.1 (host/origin-checked) and opens your
//    browser. The browser decodes any audio file, plays original/decoded A/B sample-synchronously and draws
//    spectrograms of the original, the decoded signal and the error; the exe runs the codec.
//  * Stereo: per-frame L/R vs M/S switch.
//  * One continuous range-coder stream (no per-frame padding) with a closed-loop bit reservoir: the
//    stream hits the target bitrate to within a few bytes.
#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(LBC_NO_GUI) && !defined(LBC_NO_QT) && defined(__has_include)
#if __has_include(<QtWidgets/QApplication>)
#define LBC_QT 1
#define QT_NO_KEYWORDS
#include <QtCore/QRegularExpression>
#include <QtGui/QTextDocumentFragment>
#include <QtWidgets/QCheckBox>
#include <QtWidgets/QScrollArea>
#include <QtCore/QProcess>
#include <QtCore/QTemporaryDir>
#include <QtCore/QFileInfo>
#include <QtWidgets/QApplication>
#include <QtWidgets/QComboBox>
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QFormLayout>
#include <QtWidgets/QHBoxLayout>
#include <QtWidgets/QLabel>
#include <QtWidgets/QLineEdit>
#include <QtWidgets/QPlainTextEdit>
#include <QtWidgets/QProgressBar>
#include <QtWidgets/QPushButton>
#include <QtWidgets/QSpinBox>
#include <QtWidgets/QWidget>
#endif
#endif
#include <functional>
#include <random>
#include <future>
#include <thread>
#include <algorithm>
#include <array>
#include <cctype>
#include <atomic>
#include <deque>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <limits>
#include <string>
#include <vector>
#include <stdexcept>
#include <memory>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifndef LBC_NO_GUI
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#endif


using std::vector;
typedef uint64_t u64;
typedef uint32_t u32;
typedef int64_t i64;


// ---- lossless mode: the NEC lossless core (16-bit stereo), integer arithmetic only
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
namespace nec_lossless {
    using std::vector;
    static uint32_t le(const uint8_t* p, int n) { uint32_t v = 0; for (int i = 0; i < n; i++) v |= uint32_t(p[i]) << (8 * i); return v; }
    static void put(vector<uint8_t>& v, uint32_t x, int n) { for (int i = 0; i < n; i++) v.push_back((uint8_t)(x >> (8 * i))); }
    // Binary arithmetic coder
    struct Coder {
        bool dec; uint32_t lo = 0, hi = 0xffffffff, x = 0; vector<uint8_t> buf; size_t pos = 0;
        Coder(bool d, vector<uint8_t> in = {}) :dec(d), buf(std::move(in)) { if (dec) for (int i = 0; i < 4; i++) x = (x << 8) | next(); }
        uint8_t next() { return pos < buf.size() ? buf[pos++] : 0; }
        int bit(int b, uint16_t& p, int rate = 5) {
            uint32_t mid = lo + uint32_t((uint64_t(hi - lo) * p) >> 16);
            if (dec) b = x <= mid;
            if (b) { hi = mid; p += (65535 - p) >> rate; }
            else { lo = mid + 1; p -= p >> rate; }
            while (!((lo ^ hi) & 0xff000000)) {
                if (dec) x = (x << 8) | next(); else buf.push_back(hi >> 24);
                lo <<= 8; hi = (hi << 8) | 255;
            }
            return b;
        }
        void coded(int& b, uint32_t p) {                          // fixed 16-bit probability of a 1
            uint32_t mid = lo + uint32_t((uint64_t(hi - lo) * p) >> 16);
            if (dec) b = x <= mid;
            if (b) hi = mid; else lo = mid + 1;
            while (!((lo ^ hi) & 0xff000000)) {
                if (dec) x = (x << 8) | next(); else buf.push_back(hi >> 24);
                lo <<= 8; hi = (hi << 8) | 255;
            }
        }
        void flush() { for (int i = 0; i < 4; i++) buf.push_back(lo >> (24 - 8 * i)); }
    };
    static uint32_t crc32(uint32_t c, const uint8_t* p, size_t n) {
        c = ~c; while (n--) { c ^= *p++; for (int i = 0; i < 8; i++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1))); } return ~c;
    }
    typedef int64_t i64;
#if defined(__SIZEOF_INT128__) && !defined(__wasm__)
    typedef __int128 W;
    static inline W mul(i64 a, i64 b) { return (W)a * b; }
    static inline W add(W a, W b) { return a + b; }
    static inline W sub(W a, W b) { return a - b; }
    static inline i64 hi64(W a) { return (i64)(a >> 64); }
    static inline uint64_t lo64(W a) { return (uint64_t)a; }
#else
    struct W { uint64_t lo; i64 hi; };
#if defined(__wasm__)
    // wasm has no 64x64->128 multiply and the library call is slow: build it from four 32-bit products
    static inline W mul(i64 a, i64 b) {
        uint64_t al = (uint32_t)a, bl = (uint32_t)b; i64 ah = a >> 32, bh = b >> 32;
        uint64_t ll = al * bl; i64 m1 = ah * (i64)bl + (i64)(ll >> 32), m2 = (i64)al * bh + (uint32_t)m1;
        W r; r.lo = (uint64_t)m2 << 32 | (uint32_t)ll; r.hi = ah * bh + (m1 >> 32) + (m2 >> 32); return r;
    }
#else
    static inline W mul(i64 a, i64 b) { W r; r.lo = (uint64_t)_mul128(a, b, &r.hi); return r; }
#endif
    static inline W add(W a, W b) { W r; r.lo = a.lo + b.lo; r.hi = a.hi + b.hi + (r.lo < a.lo); return r; }
    static inline W sub(W a, W b) { W r; r.lo = a.lo - b.lo; r.hi = a.hi - b.hi - (a.lo < b.lo); return r; }
    static inline i64 hi64(W a) { return a.hi; }
    static inline uint64_t lo64(W a) { return a.lo; }
#endif
    // sum of a[k]*b[k]; two accumulators so the carries do not form one long dependency chain
    static inline W dot(const i64* a, const i64* b, int n) {
        W x = mul(0, 0), y = x; int k = 0;
        for (; k + 1 < n; k += 2) { x = add(x, mul(a[k], b[k])); y = add(y, mul(a[k + 1], b[k + 1])); }
        if (k < n) x = add(x, mul(a[k], b[k]));
        return add(x, y);
    }
    static inline int sgn(W a) { return hi64(a) < 0 ? -1 : (hi64(a) || lo64(a)) ? 1 : 0; }
    static inline double dbl(W a) { return hi64(a) == ((i64)lo64(a) >> 63) ? (double)(i64)lo64(a) : (double)hi64(a) * 18446744073709551616.0 + (double)lo64(a); }
    // s/d rounded toward zero (d > 0): floating-point estimate, then exact correction
    static inline i64 idiv(W s, i64 d, double inv) {
        double e = dbl(s) * inv;
        if (e<1e15 && e>-1e15) {   // the remainder is small, so 64-bit wrapping arithmetic gives it exactly
            i64 q = (i64)e, r = (i64)(lo64(s) - (uint64_t)q * (uint64_t)d);
            while (r >= d) { q++; r -= d; }
            while (r <= -d) { q--; r += d; }
            if (r < 0 && hi64(s) >= 0) q--; else if (r > 0 && hi64(s) < 0) q++;
            return q;
        }
        i64 q = (i64)e; W r = sub(s, mul(q, d));
        while (sgn(sub(r, mul(1, d))) >= 0 || sgn(add(r, mul(1, d))) <= 0) {
            i64 c = (i64)(dbl(r) * inv); if (!c) c = sgn(r); q += c; r = sub(r, mul(c, d));
        }
        if (sgn(s) > 0 && sgn(r) < 0) q--; else if (sgn(s) < 0 && sgn(r) > 0) q++;
        return q;
    }
    static i64 clip(i64 v, i64 m) { return v<-m ? -m : v>m ? m : v; }
#if defined(_MSC_VER) && !defined(__clang__)
    static inline int clz(uint64_t v) { unsigned long i; _BitScanReverse64(&i, v); return 63 - (int)i; }
#else
    static inline int clz(uint64_t v) { return __builtin_clzll(v); }
#endif
    // log2 in 1/16 steps
    static int ilog(uint64_t v) { int m = 63 - clz(v | 1); return m * 16 + int(((v << (63 - m)) >> 59) & 15); }
    // Logistic mixing of bit probabilities, in integers
    static int squash(int d) {                                   // logit (Q8) to 16-bit probability
        static const int t[33] = { 1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,2047,2549,2994,3348,
            3607,3785,3901,3975,4022,4050,4068,4079,4085,4089,4092,4093,4094 };
        d = std::max(-2047, std::min(2047, d)); int f = d & 127, i = (d >> 7) + 16;
        return (t[i] * (128 - f) + t[i + 1] * f) >> 3;
    }
    struct Stretch {
        int16_t t[4096];
        Stretch() { int j = 0; for (int d = -2047; d <= 2047; d++) { int v = squash(d) >> 4; while (j <= v && j < 4096) t[j++] = d; } while (j < 4096) t[j++] = 2047; }
        int operator()(int p) const { return t[p >> 4]; }
    };
    static const Stretch stretch;
    // Three probability estimates, each from a different context, blended by a small learned mixer
    struct Bit {
        int code(Coder& c, int b, uint16_t& a, uint16_t& d, uint16_t& e, int* w) {
            uint16_t* m[3] = { &a,&d,&e }; int st[4]; i64 dot = 0;
            for (int i = 0; i < 3; i++) st[i] = stretch(*m[i]);
            st[3] = 256;
            for (int i = 0; i < 4; i++) dot += i64(w[i]) * st[i];
            int p = std::max(32, std::min(65503, squash((int)clip(dot >> 16, 2047))));
            c.coded(b, p);
            int err = (b << 16) - p;
            for (int i = 0; i < 4; i++) w[i] = (int)clip(w[i] + ((i64(st[i]) * err) >> 15), 1 << 19);
            for (int i = 0; i < 3; i++) { if (b) *m[i] += (65535 - *m[i]) >> (i == 1 ? 5 : 7); else *m[i] -= *m[i] >> (i == 1 ? 5 : 7); }
            return b;
        }
    };
    // Adaptive Golomb-style coder: unary and top bits use the mixed probabilities
    struct Residual {
        i64 m1 = 16 << 8, m2 = 16 << 8, m3 = 16 << 8;
        uint16_t q[3][40][24], top[3][40][4]; int wq[40][24][4], wt[40][4][4]; Bit bit; bool bad = false;
        Residual() {
            for (auto& x : q) for (auto& a : x) for (auto& p : a) p = 32768;
            for (auto& x : top) for (auto& a : x) for (auto& p : a) p = 32768;
            for (auto& a : wq) for (auto& b : a) { b[0] = b[1] = b[2] = 21845; b[3] = 0; }
            for (auto& a : wt) for (auto& b : a) { b[0] = b[1] = b[2] = 21845; b[3] = 0; }
        }
        static int bucket(i64 m) { return std::max(0, std::min(39, (ilog(m + 256) - 128) / 8)); }
        int code(Coder& c, int e, i64 other) {                     // other: scale of the other channel
            uint32_t u = e >= 0 ? 2u * e : 2u * (-e) - 1;
            i64 s = (6 * m2 + 4 * m1) / 10;
            int k = std::max(0, (ilog(s * 7 / 10 + 256) - 128) / 16);
            int x0 = bucket(s), x1 = bucket(m3), x2 = bucket(other);
            uint32_t h = u >> k; int n = 0;
            for (;;) {
                int j = std::min(n, 23);
                if (bit.code(c, !c.dec && h == (uint32_t)n, q[0][x0][j], q[1][x1][j], q[2][x2][j], wq[x0][j])) break;
                if (++n > 200000) { bad = true; return 0; }
            }
            uint32_t low = 0; int node = 1;
            for (int i = k - 1; i >= 0; i--) {
                uint16_t half = 32768; int depth = k - 1 - i, b = c.dec ? 0 : (u >> i) & 1;
                if (depth < 2) { b = bit.code(c, b, top[0][x0][node], top[1][x1][node], top[2][x2][node], wt[x0][node]); node = node * 2 + b; }
                else b = c.bit(b, half, 15);
                low = (low << 1) | b;
            }
            u = (uint32_t(n) << k) | low;
            i64 v = i64(u) << 8;
            m1 += (v - m1) >> 4; m2 += (v - m2) >> 6; m3 += (v - m3) >> 2;
            return (u & 1) ? -int((u + 1) / 2) : int(u / 2);
        }
    };
    // floor(sqrt(v)); the floating-point guess is corrected to the exact integer answer
    static i64 isqrt(W v) {
        i64 g = (i64)std::sqrt(dbl(v));
        while (g > 0 && sgn(sub(mul(g, g), v)) > 0) g--;
        while (sgn(sub(mul(g + 1, g + 1), v)) <= 0) g++;
        return g;
    }
    // Windowed least squares in fixed point, re-solved every 16 samples
    template<int N, int SH = 8> struct Ols {
        i64 R[N][N] = {}, r[N] = {}, w[N] = {}; int count = 0;            // w is Q16
        i64 predict(const int* x) { i64 s = 0; for (int i = 0; i < N; i++) s += w[i] * x[i]; return s >> 12; } // Q4
        void update(const int* x, int y) {
            for (int i = 0; i < N; i++) {
                for (int j = 0; j <= i; j++) R[i][j] += i64(x[i]) * x[j] - (R[i][j] >> SH);
                r[i] += i64(x[i]) * y - (r[i] >> SH);
            }
            if (++count % 16) return;
            i64 L[N][N], z[N], t[N]; double inv[N];               // Q16
            const i64 one = i64(1) << 32;
            for (int i = 0; i < N; i++) {
                for (int j = 0; j <= i; j++) {
                    W v = mul(R[i][j] + (i == j ? 100 : 0), one);
                    v = sub(v, dot(L[i], L[j], j));
                    if (i == j) { if (sgn(sub(v, mul(1, one))) <= 0) return; L[i][i] = isqrt(v); inv[i] = 1.0 / (double)L[i][i]; }
                    else L[i][j] = idiv(v, L[j][j], inv[j]);
                }
            }
            for (int i = 0; i < N; i++) { W v = sub(mul(r[i], one), dot(L[i], z, i)); z[i] = idiv(v, L[i][i], inv[i]); }
            for (int i = N - 1; i >= 0; i--) { W v = mul(z[i], 65536); for (int k = i + 1; k < N; k++) v = sub(v, mul(L[k][i], t[k])); t[i] = clip(idiv(v, L[i][i], inv[i]), 1 << 24); }
            for (int i = 0; i < N; i++) w[i] = t[i];
        }
    };
    // Normalised LMS; signals are Q4, weights Q32
    template<int N> struct Nlms {
        i64 w[N] = {}; int ws[N] = {}; int h[2 * N] = {}; int p = 0; i64 mu, power = 0;
        Nlms(i64 m) :mu(m) {}
        int predict() { i64 s = 0; for (int i = 0; i < N; i++) s += (i64)ws[i] * h[p + i]; return (int)clip(s >> 16, 1 << 22); }
        void update(int target, int pred) {
            target = (int)clip(target, 1 << 21);
            i64 g = (mu * (target - pred)) * 256 / (power + 2560);
            for (int i = 0; i < N; i++) { w[i] = clip(w[i] + ((g * h[p + i]) >> 8), i64(1) << 38); ws[i] = (int)(w[i] >> 16); }
            p = p ? p - 1 : N - 1;
            power += i64(target) * target - i64(h[p]) * h[p];
            h[p] = h[p + N] = target;
        }
    };
    struct Channel {
        Ols<32> ols;
        Nlms<256> a{ 34359740 }; Nlms<32> b{ 21474836 }; Nlms<16> c{ 549755808 };
        i64 mix[12][3]; Residual res;
        Ols<16, 5> fast; Ols<16, 11> slow; Nlms<16> d{ 549755808 }; i64 md = 0;
        i64 gw[3] = { 0,0,0 }, cw[16][3] = {};
        Channel() { for (auto& m : mix) m[0] = m[1] = m[2] = 65536; }
    };
    typedef void (*Progress)(int);
    static inline bool loop(Coder& coder, Channel* ch, int16_t* pcm, size_t frames, bool dec, Progress progress) {
        struct { int16_t* s; } w = { pcm };
        for (size_t n = 0; n < frames; n++) {
            if (progress && !(n & 8191)) progress((int)(n * 100 / frames));
            for (int k = 0; k < 2; k++) {
                Channel& s = ch[k];
                auto at = [&](long i, int c) { return i < 0 ? 0 : int(w.s[2 * i + c]); };
                int x[32]; for (int i = 0; i < 16; i++) { x[i] = at((long)n - 1 - i, k); x[16 + i] = at((long)n - (k ? 0 : 1) - i, !k); }
                i64 p0 = clip(s.ols.predict(x), 1 << 20);                  // Q4
                int in[3] = { s.a.predict(),s.b.predict(),s.c.predict() };
                int lvl = std::max(0, std::min(12 - 1, (ilog(s.res.m1 + 256) - 128) / 24));
                i64* mw = s.mix[lvl];
                i64 p = p0; for (int i = 0; i < 3; i++) p += (mw[i] * in[i]) >> 16;
                int pd = s.d.predict(); p += (s.md * pd) >> 16;
                // short predictors with different memory lengths, blended with the main one
                int sx[16]; for (int i = 0; i < 8; i++) { sx[i] = x[i]; sx[8 + i] = x[16 + i]; }
                i64 d3[3] = { 0,0,0 };
                d3[0] = clip(s.fast.predict(sx) - p, 1 << 18); d3[1] = clip(s.slow.predict(sx) - p, 1 << 18); d3[2] = clip(p0 - p, 1 << 18);
                int cx = std::max(0, std::min(15, (ilog(s.res.m1 + 256) - 128) / 16));
                i64 sum = 0; for (int i = 0; i < 3; i++) sum += (s.gw[i] + s.cw[cx][i]) * d3[i];
                i64 pb = p + (sum >> 17);
                int guess = (int)clip((pb + 8) >> 4, 32767);
                int e = s.res.code(coder, dec ? 0 : at(n, k) - guess, ch[!k].res.m1);
                if (s.res.bad) return false;
                if (dec) { i64 v = i64(guess) + e; if (v < -32768 || v>32767) return false; w.s[2 * n + k] = (int16_t)v; }
                int y = at(n, k), r0 = int(y * 16 - p0);
                i64 err = y * 16 - p, norm = 2560; for (int i = 0; i < 3; i++) norm += i64(in[i]) * in[i];
                norm += i64(pd) * pd;
                for (int i = 0; i < 3; i++) mw[i] = clip(mw[i] + err * in[i] * 524 / norm, 1 << 20);
                s.md = clip(s.md + err * pd * 524 / norm, 1 << 20);
                i64 e2 = y * 16 - pb, n2 = 25600; for (int i = 0; i < 3; i++) n2 += d3[i] * d3[i];
                for (int i = 0; i < 3; i++) { i64 g = e2 * d3[i] * 524 / n2; s.gw[i] = clip(s.gw[i] + g, 1 << 19); s.cw[cx][i] = clip(s.cw[cx][i] + g, 1 << 19); }
                s.fast.update(sx, y); s.slow.update(sx, y);
                s.ols.update(x, y);
                s.a.update(r0, in[0]);
                s.b.update(r0 - in[0], in[1]);
                s.c.update(r0 - in[0] - in[1], in[2]);
                s.d.update(r0 - in[0] - in[1] - in[2], pd);
            }
        }
        return true;
    }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __attribute__((target("avx2"), flatten)) static bool loopAvx2(Coder& c, Channel* ch, int16_t* p, size_t f, bool d, Progress g) { return loop(c, ch, p, f, d, g); }
    __attribute__((target("avx512f,avx512dq,avx512vl,avx512bw"), flatten)) static bool loop512(Coder& c, Channel* ch, int16_t* p, size_t f, bool d, Progress g) { return loop(c, ch, p, f, d, g); }
    static bool run(Coder& c, Channel* ch, int16_t* p, size_t f, bool d, Progress g) {
        if (__builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw")) return loop512(c, ch, p, f, d, g);
        if (__builtin_cpu_supports("avx2")) return loopAvx2(c, ch, p, f, d, g);
        return loop(c, ch, p, f, d, g);
    }
#else
    static bool run(Coder& c, Channel* ch, int16_t* p, size_t f, bool d, Progress g) { return loop(c, ch, p, f, d, g); }
#endif
    static uint32_t checksum(uint32_t rate, const vector<int16_t>& s) {
        vector<uint8_t> b; put(b, rate, 4); put(b, uint32_t(s.size() / 2), 4);
        for (int16_t v : s) put(b, (uint16_t)v, 2);
        return crc32(0, b.data(), b.size());
    }
    // pcm: interleaved 16-bit stereo. The NECL stream is the NEC lossless mode stored in an .lbc file.
    static vector<uint8_t> encode(vector<int16_t> pcm, uint32_t rate, Progress progress = nullptr) {
        size_t frames = pcm.size() / 2; uint32_t crc = checksum(rate, pcm);
        Coder coder(false); vector<Channel> ch(2);
        run(coder, ch.data(), pcm.data(), frames, false, progress); coder.flush();
        vector<uint8_t> out = { 'N', 'E', 'C', 'L' }; put(out, rate, 4); put(out, (uint32_t)frames, 4); put(out, crc, 4);
        out.insert(out.end(), coder.buf.begin(), coder.buf.end());
        return out;
    }
    static bool decode(const vector<uint8_t>& d, vector<int16_t>& pcm, uint32_t& rate, Progress progress = nullptr) {
        if (d.size() < 16 || memcmp(d.data(), "NECL", 4)) return false;
        rate = le(&d[4], 4); uint32_t frames = le(&d[8], 4);
        if (frames > 0x3ffffff0) return false;
        pcm.assign((size_t)frames * 2, 0);
        Coder coder(true, vector<uint8_t>(d.begin() + 16, d.end())); vector<Channel> ch(2);
        return run(coder, ch.data(), pcm.data(), frames, true, progress) && checksum(rate, pcm) == le(&d[12], 4);
    }
}  // namespace nec_lossless

namespace {

    const double kPi = 3.14159265358979323846;
    // mid-range detail (band merging in short frames): a band is merged when the number of significant
    // coefficients (above kMergeTheta x the band's mean energy) drops by more than kMergeMargin
    const double kMergeTheta = 0.1, kMergeMargin = 0.05;

    // count leading zeros of a non-zero 64-bit value (portable: GCC/Clang builtin or MSVC intrinsic)
    static inline int clz64(uint64_t v) {
#ifdef _MSC_VER
        unsigned long i;
        _BitScanReverse64(&i, v);
        return 63 - (int)i;
#else
        return __builtin_clzll(v);
#endif
    }

    // floor(8*log2(v)) computed with integers only (bit-exact on every platform)
    int log2q3(u64 v) {
        if (v <= 1) return 0;
        int l = 63 - clz64(v);
        u64 m = (l >= 30) ? (v >> (l - 30)) : (v << (30 - l));  // [2^30, 2^31)
        int frac = 0;
        for (int i = 0; i < 3; i++) {
            m = (m * m) >> 30;
            frac <<= 1;
            if (m >= (1ull << 31)) { frac |= 1; m >>= 1; }
        }
        return l * 8 + frac;
    }

    // ============================================================ range coder
    struct RangeEnc {
        vector<uint8_t> buf;
        u64 low = 0;
        u32 range = 0xFFFFFFFFu;
        uint8_t cache = 0;
        u64 cacheSize = 1;
        u32 nshift = 0;
        void shiftLow() {
            if ((u32)low < 0xFF000000u || (low >> 32) != 0) {
                uint8_t carry = (uint8_t)(low >> 32), tmp = cache;
                do { buf.push_back((uint8_t)(tmp + carry)); tmp = 0xFF; } while (--cacheSize);
                cache = (uint8_t)(low >> 24);
            }
            cacheSize++;
            low = (low & 0x00FFFFFFull) << 8;
        }
        void enc(u32 cum, u32 freq, u32 tot) {
            u32 r = range / tot;
            low += (u64)r * cum;
            range = (cum + freq == tot) ? range - r * cum : r * freq;
            while (range < (1u << 24)) { range <<= 8; shiftLow(); nshift++; }
        }
        void finish() { for (int i = 0; i < 5; i++) shiftLow(); }
        i64 tellQ3() const { return (i64)nshift * 64 + 256 - log2q3(range); }
    };

    struct RangeDec {
        const uint8_t* p = nullptr, * e = nullptr;
        u32 code = 0, range = 0xFFFFFFFFu, nshift = 0;
        uint8_t nx() { return p < e ? *p++ : 0; }
        void init(const uint8_t* b, size_t n) {
            p = b; e = b + n; code = 0;
            for (int i = 0; i < 5; i++) code = (code << 8) | nx();
        }
        u32 target(u32 tot) {
            u32 r = range / tot, v = code / r;
            return v >= tot ? tot - 1 : v;
        }
        void consume(u32 cum, u32 freq, u32 tot) {
            u32 r = range / tot;
            code -= r * cum;
            range = (cum + freq == tot) ? range - r * cum : r * freq;
            while (range < (1u << 24)) { code = (code << 8) | nx(); range <<= 8; nshift++; }
        }
        i64 tellQ3() const { return (i64)nshift * 64 + 256 - log2q3(range); }
    };

#ifndef LBC_BMODE
#define LBC_BMODE 1      // 1: two-speed 16-bit bit models (new), 0: the original 12-bit single-rate model
#endif
#ifndef LBC_BL1
#define LBC_BL1 16       // fast estimator adaptation limit (1/n)
#endif
#ifndef LBC_BL2
#define LBC_BL2 128      // slow estimator adaptation limit (1/n)
#endif
#ifndef LBC_PMIN
#define LBC_PMIN 16      // smallest probability, in 1/16384
#endif
#ifndef LBC_AINC
#define LBC_AINC 64      // count-model increment (was 24)
#endif
#ifndef LBC_ALIM
#define LBC_ALIM 32768   // count-model total before halving (was 8192)
#endif
#ifdef LBC_SIDE_STATS
    double gSideBits = 0;
#endif
#ifdef LBC_PSTATS
    double gPUni = 0, gPCtx = 0;
#endif
    struct BitModel { uint16_t p0 = 2048; uint16_t a = 32768, b = 32768; uint8_t n = 0; };

    // ---- context mixing: several small adaptive probabilities are combined by a tiny logistic mixer whose weights
    // adapt as well. Integer only, so encoder and decoder agree on every compiler and CPU.
    struct Cnt { uint16_t a = 32768, b = 32768; uint8_t n = 0; };  // P(1), a fast and a slow estimate
    static inline int cntP(const Cnt& c) { return (c.a + c.b) >> 1; }
    static inline void cntUp(Cnt& c, int bit) {
        const int d1 = std::min(c.n + 2, 16), d2 = std::min(c.n + 2, 128), tg = bit ? 65535 : 0;
        if (c.n < 255) c.n++;
        c.a = (uint16_t)(c.a + (tg - c.a) / d1); c.b = (uint16_t)(c.b + (tg - c.b) / d2);
    }
    static inline int cmSquash(int x) {  // logit in Q8 (+-12) -> probability in Q16
        static const uint16_t t[49] = { 1,1,1,2,3,5,8,13,22,36,60,98,162,267,439,720,1179,1921,3108,4971,7812,11955,17625,24743,32768,40793,47911,53581,57724,60565,62428,63615,64357,64816,65097,65269,65374,65438,65476,65500,65514,65523,65528,65531,65533,65534,65535,65535,65535 };
        x = std::min(3071, std::max(-3071, x)) + 3072;
        const int i = x >> 7, w = x & 127;
        return (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7;
    }
    struct CmStretch {  // probability (Q16 >> 4) -> logit in Q8, the inverse of cmSquash
        int16_t t[4096];
        CmStretch() {
            int x = -1768;
            for (int i = 0; i < 4096; i++) { while (x < 1768 && cmSquash(x) < i * 16 + 8) x++; t[i] = (int16_t)x; }
        }
    };
    static inline int cmStretch(int p16) { static const CmStretch s; return s.t[p16 >> 4]; }
    // probability of a 1 (Q16) from N counters and NW weight sets; s/dot keep what the update needs
    template <int N, int NW>
    static inline int cmPredict(const Cnt* const* c, const int32_t* const* w, int* s, int* dot) {
        for (int i = 0; i < N; i++) s[i] = cmStretch(cntP(*c[i]));
        s[N] = 128;  // bias
        int sum = 0;
        for (int q = 0; q < NW; q++) {
            int64_t x = 0;
            for (int i = 0; i <= N; i++) x += (int64_t)w[q][i] * s[i];
            dot[q] = (int)std::min<int64_t>(3071, std::max<int64_t>(-3071, x >> 16));
            sum += dot[q];
        }
        return cmSquash(sum / NW);
    }

    template <int A>
    struct AModel {
        uint16_t f[A];
        u32 tot = 0;
        AModel() {
            for (int i = 0; i < A; i++) {
                double d = i - A / 2;
                f[i] = (uint16_t)(2 + (int)(160.0 * std::exp(-0.5 * d * d / 4.0)));
                tot += f[i];
            }
        }
        void upd(int s) {
            f[s] += LBC_AINC; tot += LBC_AINC;
            if (tot > LBC_ALIM) { tot = 0; for (int i = 0; i < A; i++) { f[i] = (f[i] + 1) >> 1; tot += f[i]; } }
        }
    };

    // One object drives both directions so encoder and decoder share a single code path.
    struct RC {
        bool encoding = false;
        RangeEnc e;
        RangeDec d;
        i64 tellQ3() const { return encoding ? e.tellQ3() : d.tellQ3(); }
        void put(u32 cum, u32 freq, u32 tot) { e.enc(cum, freq, tot); }
        u32 target(u32 tot) { return d.target(tot); }
        void take(u32 cum, u32 freq, u32 tot) { d.consume(cum, freq, tot); }

        // one bit coded with a mixed prediction; lr is the weight learning rate in units of 2^-17
        template <int N, int NW>
        int mbit(Cnt* const* c, int32_t* const* w, int lr, int b) {
            int s[N + 1], dot[NW];
            const int p1 = cmPredict<N, NW>(c, w, s, dot);
            const u32 P = (u32)std::min(std::max((65536 - p1) >> 2, 16), 16384 - 16);
            if (encoding) { if (b) put(P, 16384 - P, 16384); else put(0, P, 16384); }
            else { b = target(16384) >= P; if (b) take(P, 16384 - P, 16384); else take(0, P, 16384); }
            for (int q = 0; q < NW; q++) {
                const int err = (b << 16) - cmSquash(dot[q]);
                for (int i = 0; i <= N; i++) w[q][i] = std::min(1 << 20, std::max(-(1 << 20), w[q][i] + ((err * s[i] * lr) >> 17)));
            }
            for (int i = 0; i < N; i++) cntUp(*c[i], b);
            return b;
        }
        int bit(BitModel& m, int b) {
#if LBC_BMODE
            const u32 p = ((u32)m.a + m.b) >> 1;  // 16-bit P(0): mean of a fast and a slow estimate
            const u32 P = std::min<u32>(std::max<u32>(p >> 2, LBC_PMIN), 16384 - LBC_PMIN);
            if (encoding) {
                if (b) put(P, 16384 - P, 16384); else put(0, P, 16384);
            }
            else {
                u32 t = target(16384);
                b = t >= P;
                if (b) take(P, 16384 - P, 16384); else take(0, P, 16384);
            }
#ifdef LBC_SIDE_STATS
            gSideBits += -std::log2((b ? 16384 - P : P) / 16384.0);
#endif
            const int d1 = std::min<int>(m.n + 2, LBC_BL1), d2 = std::min<int>(m.n + 2, LBC_BL2), tg = b ? 0 : 65535;
            if (m.n < 255) m.n++;
            m.a = (uint16_t)((int)m.a + (tg - (int)m.a) / d1);
            m.b = (uint16_t)((int)m.b + (tg - (int)m.b) / d2);
            return b;
#else
            if (encoding) {
                if (b) put(m.p0, 4096 - m.p0, 4096); else put(0, m.p0, 4096);
            }
            else {
                u32 t = target(4096);
                b = t >= m.p0;
                if (b) take(m.p0, 4096 - m.p0, 4096); else take(0, m.p0, 4096);
            }
#ifdef LBC_SIDE_STATS
            gSideBits += -std::log2((b ? 4096 - m.p0 : m.p0) / 4096.0);
#endif
            if (b) m.p0 -= m.p0 >> 5; else m.p0 += (4096 - m.p0) >> 5;
            m.p0 = std::min<uint16_t>(std::max<uint16_t>(m.p0, 32), 4064);
            return b;
#endif
        }
        template <int A> int sym(AModel<A>& m, int s) {
            if (encoding) {
                u32 cum = 0;
                for (int i = 0; i < s; i++) cum += m.f[i];
                put(cum, m.f[s], m.tot);
            }
            else {
                u32 t = target(m.tot), cum = 0;
                s = 0;
                while (cum + m.f[s] <= t) { cum += m.f[s]; s++; }
                take(cum, m.f[s], m.tot);
            }
#ifdef LBC_SIDE_STATS
            gSideBits += std::log2((double)m.tot / m.f[s]);
#endif
            m.upd(s);
            return s;
        }
        // uniform value in [0, ft), ft <= 2^62
        u64 uni(u64 v, u64 ft) {
            if (ft <= 65536) {
                if (encoding) put((u32)v, 1, (u32)ft);
                else { v = target((u32)ft); take((u32)v, 1, (u32)ft); }
                return v;
            }
            int bits = 64 - clz64(ft - 1), lb = bits - 16;
            u64 hi = uni(v >> lb, ((ft - 1) >> lb) + 1);
            u64 res = 0;
            int rem = lb;
            while (rem > 0) {
                int n = std::min(16, rem);
                rem -= n;
                u32 chunk = (u32)((v >> rem) & ((1u << n) - 1));
                if (encoding) put(chunk, 1, 1u << n);
                else { chunk = target(1u << n); take(chunk, 1, 1u << n); }
                res = (res << n) | chunk;
            }
            return (hi << lb) | res;
        }
    };

    static inline int frameLen(int code) { return code == 13 ? 768 : 1 << code; }
    static inline int frameCode(int n) { if (n == 768) return 13; int c = 0; while ((1 << c) < n) c++; return c; }
    // ============================================================ MDCT (orthonormal)
    // The lossless mode adds a residual to the decoded HQ core, so every build must get the same core samples: no
    // fused or reordered float operations from here on, and no library sin / cos / pow (they differ between platforms).
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
    static double detSinQ(double x, int quadrant) {  // sin(x + quadrant * pi / 2)
        const double k = std::floor(x * 0.63661977236758134308 + 0.5);
        const double r = (x - k * 1.57079632679489655800e+00) - k * 6.12323399573676603587e-17, r2 = r * r;
        const int q = (int)(((long long)k + quadrant) & 3);
        double v = 1, t = 1;
        if (q & 1) for (int i = 1; i <= 9; i++) { t *= -r2 / ((2.0 * i - 1) * (2 * i)); v += t; }
        else { v = t = r; for (int i = 1; i <= 9; i++) { t *= -r2 / ((2.0 * i) * (2 * i + 1)); v += t; } }
        return (q & 2) ? -v : v;
    }
    static inline double detSin(double x) { return detSinQ(x, 0); }
    static inline double detCos(double x) { return detSinQ(x, 1); }
    static double detPow10(double x) {
        const double y = x * 3.32192809488736234787, n = std::floor(y + 0.5), f = (y - n) * 0.69314718055994530942;
        double v = 1, t = 1;
        for (int i = 1; i <= 14; i++) { t *= f / i; v += t; }
        return std::ldexp(v, (int)n);
    }
    struct MDCT {
        int N = 0, M = 0, L = 0;
        float scale = 1;
        vector<float> c, s, fc, fs, zr, zi, u, tc, ts, tr, ti;
        vector<uint16_t> rev;
        void init(int n) {
            N = n; M = n / 2; scale = std::sqrt(2.0f / n);
            c.resize(M); s.resize(M); L = (M % 3 == 0) ? M / 3 : M; fc.resize(L / 2 + 1); fs.resize(L / 2 + 1); tc.resize(M); ts.resize(M); tr.resize(M); ti.resize(M);
            for (int k = 0; k < M; k++) { double a = 2 * kPi * k / M; tc[k] = (float)detCos(a); ts[k] = (float)detSin(a); }
            for (int i = 0; i < M; i++) { double a = kPi * (i + 0.125) / N; c[i] = (float)detCos(a); s[i] = (float)detSin(a); }
            for (int k = 0; k <= L / 2; k++) { double a = 2 * kPi * k / L; fc[k] = (float)detCos(a); fs[k] = (float)detSin(a); }
            int lg = 0; while ((1 << lg) < L) lg++;
            rev.resize(L);
            for (int i = 0; i < L; i++) { int r = 0; for (int b = 0; b < lg; b++) if (i & (1 << b)) r |= 1 << (lg - 1 - b); rev[i] = (uint16_t)r; }
            zr.resize(M); zi.resize(M); u.resize(N);
        }
        void fft2(float* re, float* im) {  // radix-2, length L (power of two)
            for (int i = 0; i < L; i++) { int j = rev[i]; if (j > i) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); } }
            for (int len = 2; len <= L; len <<= 1) {
                int half = len >> 1, step = L / len;
                for (int i = 0; i < L; i += len)
                    for (int j = 0; j < half; j++) {
                        float wr = fc[j * step], wi = -fs[j * step];
                        float ar = re[i + j + half], ai = im[i + j + half];
                        float tr_ = ar * wr - ai * wi, ti_ = ar * wi + ai * wr;
                        re[i + j + half] = re[i + j] - tr_; im[i + j + half] = im[i + j] - ti_;
                        re[i + j] += tr_; im[i + j] += ti_;
                    }
            }
        }
        void fft(float* re, float* im) {  // length M = L or 3L
            if (L == M) { fft2(re, im); return; }
            for (int r = 0; r < 3; r++) for (int j = 0; j < L; j++) { tr[r * L + j] = re[3 * j + r]; ti[r * L + j] = im[3 * j + r]; }
            for (int r = 0; r < 3; r++) fft2(tr.data() + r * L, ti.data() + r * L);
            const float c3 = -0.5f, s3 = 0.8660254037844386f;
            for (int k = 0; k < L; k++) {
                const float a0r = tr[k], a0i = ti[k];
                const float w1r = tc[k], w1i = -ts[k], w2r = tc[2 * k], w2i = -ts[2 * k];
                const float b1r = tr[L + k] * w1r - ti[L + k] * w1i, b1i = tr[L + k] * w1i + ti[L + k] * w1r;
                const float b2r = tr[2 * L + k] * w2r - ti[2 * L + k] * w2i, b2i = tr[2 * L + k] * w2i + ti[2 * L + k] * w2r;
                const float sr = b1r + b2r, si = b1i + b2i, dr = b1r - b2r, di = b1i - b2i;
                re[k] = a0r + sr; im[k] = a0i + si;
                re[k + L] = a0r + c3 * sr + s3 * di; im[k + L] = a0i + c3 * si - s3 * dr;
                re[k + 2 * L] = a0r + c3 * sr - s3 * di; im[k + 2 * L] = a0i + c3 * si + s3 * dr;
            }
        }
        // in-place orthonormal DCT-IV via an N/2-point complex FFT
        void dct4(float* d) {
            for (int n = 0; n < M; n++) {
                float re = d[2 * n], im = d[N - 1 - 2 * n];
                zr[n] = re * c[n] + im * s[n];
                zi[n] = im * c[n] - re * s[n];
            }
            fft(zr.data(), zi.data());
            for (int k = 0; k < M; k++) {
                float yr = zr[k] * c[k] + zi[k] * s[k];
                float yi = zi[k] * c[k] - zr[k] * s[k];
                d[2 * k] = yr * scale;
                d[N - 1 - 2 * k] = -yi * scale;
            }
        }
        // x: 2N windowed samples -> out: N coefficients
        void forward(const float* x, float* out) {
            int h = N / 2;
            for (int n = 0; n < h; n++) u[n] = -x[3 * h - 1 - n] - x[3 * h + n];
            for (int n = h; n < N; n++) u[n] = x[n - h] - x[3 * h - 1 - n];
            dct4(u.data());
            std::memcpy(out, u.data(), N * sizeof(float));
        }
        // X: N coefficients -> y: 2N aliased samples (window afterwards)
        void inverse(const float* X, float* y) {
            std::memcpy(u.data(), X, N * sizeof(float));
            dct4(u.data());
            int h = N / 2;
            for (int i = 0; i < h; i++) {
                y[i] = u[h + i];
                y[h + i] = -u[N - 1 - i];
                y[N + i] = -u[h - 1 - i];
                y[3 * h + i] = -u[i];
            }
        }
    };

    // ============================================================ PVQ
    const int PVQ_MAXN = 32, PVQ_MAXK = 64;
    const u64 PVQ_LIM = 1ull << 62;
    u64 gV[PVQ_MAXN + 1][PVQ_MAXK + 1];
    int gCost[PVQ_MAXN + 1][PVQ_MAXK + 1];  // ~8*log2(V), conservative
    int gKmax[PVQ_MAXN + 1];

    void pvqInit() {
        static bool done = false;
        if (done) return;
        done = true;
        for (int n = 0; n <= PVQ_MAXN; n++)
            for (int k = 0; k <= PVQ_MAXK; k++) {
                u64 v;
                if (n == 0) v = (k == 0);
                else if (k == 0) v = 1;
                else { v = gV[n - 1][k] + gV[n][k - 1] + gV[n - 1][k - 1]; if (v > PVQ_LIM) v = PVQ_LIM + 1; }
                gV[n][k] = v;
            }
        for (int n = 0; n <= PVQ_MAXN; n++) {
            gKmax[n] = 0;
            for (int k = 0; k <= PVQ_MAXK; k++) {
                if (gV[n][k] <= PVQ_LIM) { gKmax[n] = k; gCost[n][k] = (k == 0) ? 0 : log2q3(gV[n][k]) + 1; }
                else gCost[n][k] = 1 << 28;
            }
        }
    }
    // largest K whose index fits in `bitsQ3` (1/8 bit units)
    int pvqKFit(int n, int bitsQ3) {
        if (n > PVQ_MAXN || n < 1) return 0;
        int lo = 0, hi = gKmax[n];
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (gCost[n][mid] <= bitsQ3) lo = mid; else hi = mid - 1; }
        return lo;
    }
    void pvqSearch(const float* x, int n, int k, int* y) {
        float ax[PVQ_MAXN];
        float sum = 0;
        for (int i = 0; i < n; i++) { ax[i] = std::fabs(x[i]); sum += ax[i]; y[i] = 0; }
        int left = k;
        float xy = 0, yy = 0;
        if (k > 1 && sum > 1e-12f) {
            float sc = (k - 1) / sum;
            for (int i = 0; i < n; i++) { y[i] = (int)(ax[i] * sc); left -= y[i]; xy += ax[i] * y[i]; yy += (float)y[i] * y[i]; }
        }
        while (left > 0) {
            int best = 0; float bs = -1;
            for (int i = 0; i < n; i++) {
                float nxy = xy + ax[i], nyy = yy + 2 * y[i] + 1, sc = nxy * nxy / nyy;
                if (sc > bs) { bs = sc; best = i; }
            }
            xy += ax[best]; yy += 2 * y[best] + 1; y[best]++; left--;
        }
        for (int i = 0; i < n; i++) if (x[i] < 0) y[i] = -y[i];
    }
    // CELT's pulse search (op_pvq_search_c, float build): project with (K + 0.8), then add pulses one at a time.
    void pvqSearchCelt(const float* x, int n, int k, int* y) {
        float X[PVQ_MAXN], y2[PVQ_MAXN];
        for (int i = 0; i < n; i++) { X[i] = std::fabs(x[i]); y[i] = 0; y2[i] = 0; }
        float xy = 0, yy = 0;
        int left = k;
        if (k > (n >> 1)) {
            float sum = 0;
            for (int i = 0; i < n; i++) sum += X[i];
            if (!(sum > 1e-15f && sum < 64)) { X[0] = 1; for (int i = 1; i < n; i++) X[i] = 0; sum = 1; }
            const float rcp = (k + 0.8f) * (1.0f / sum);
            for (int i = 0; i < n; i++) {
                y[i] = (int)std::floor(rcp * X[i]); y2[i] = (float)y[i];
                yy += y2[i] * y2[i]; xy += X[i] * y2[i]; y2[i] *= 2; left -= y[i];
            }
        }
        if (left > n + 3) { const float t = (float)left; yy += t * t; yy += t * y2[0]; y[0] += left; left = 0; }
        for (int p = 0; p < left; p++) {
            yy += 1;
            int best = 0;
            float bnum = (xy + X[0]) * (xy + X[0]), bden = yy + y2[0];
            for (int i = 1; i < n; i++) {
                const float num = (xy + X[i]) * (xy + X[i]), den = yy + y2[i];
                if (bden * num > den * bnum) { best = i; bnum = num; bden = den; }
            }
            xy += X[best]; yy += y2[best]; y2[best] += 2; y[best]++;
        }
        for (int i = 0; i < n; i++) if (x[i] < 0) y[i] = -y[i];
    }
    void rot1(float* x, int n, int stride, float c, float s) {
        for (int i = 0; i < n - stride; i++) { float a = x[i], b = x[i + stride]; x[i + stride] = c * b - s * a; x[i] = c * a + s * b; }
        for (int i = n - 2 * stride - 1; i >= 0; i--) { float a = x[i], b = x[i + stride]; x[i + stride] = c * b - s * a; x[i] = c * a + s * b; }
    }
    // spreading rotation (dir=+1 encoder, -1 decoder); no-op for dense pulses
    void spreadRot(float* x, int n, int k, int dir) {
        if (2 * k >= n) return;
        float gain = (float)n / (n + 7.0f * k), theta = 0.5f * gain * gain;
        float c = std::cos(0.5f * (float)kPi * theta), s = std::sin(0.5f * (float)kPi * theta);
        int stride2 = 0;
        if (n >= 8) { stride2 = 1; while ((stride2 * stride2 + stride2) + 0 < n) stride2++; stride2 = std::max(1, stride2 - 1); }
        if (dir > 0) { if (stride2 > 1) rot1(x, n, stride2, s, c); rot1(x, n, 1, c, s); }
        else { rot1(x, n, 1, c, -s); if (stride2 > 1) rot1(x, n, stride2, s, -c); }
    }

    // ============================================================ params / layout
    struct Params {
        int bits = 16;  // sample size of the decoded WAV (24 for lossless 24-bit streams)
        int hq = 0;  // set by decodeStream for HQ streams
        int sr = 32000, nch = 2, log2N = 10, bitrate = 16000, eres = 0, bwHz = 0, origSr = 0, bweFc = 4000;  // bweFc: MDCT + BWE crossover in Hz (encoder only; stored in the stream)
        int pitchMaxHz = 500; // encoder only: highest pitch (Hz) the pitch pre/post-filter may pick; lags are coded relative to the 500 Hz minimum, so this does not change the stream format
        int psSide = 0;       // amount of the invented (uncorrelated) side signal parametric stereo adds above 2 kHz: 0 full, 1 70 %, 2 45 %, 3 25 %, 4 none, 5 mono above 2 kHz (4 and 5 need the parametric stereo mode; in-core PS treats them as 3) (NECP parameter header byte 1 bits 3-5; in-core PS: header byte 33 bits 5-6)
        int resBits = 0;      // parametric stereo residual: share of the bitrate x1, x1.5, x2 (at most half; encoder only)
        int psDec2 = 0;       // how parametric stereo makes the invented side: 0 all-pass cascade (diffuse), 1 short all-passes, 2 phase shift only (NECP header byte 1 bits 6-7)
        int resBlk = 0;       // block length of the parametric stereo residual coder: 0 short (log2N 9), 1 very short (8), 2 long (11); encoder only, the residual stream carries it
        int sideEdge = 0;     // parametric stereo: the residual (side) codes up to 6.5 / 8 / 10 / 13 / 16 kHz (1..5) with mid floor coverage to there; 0 = the edge of the residual level, no floor. Encoder only
        int transDet = 0;     // which transient detector picks short blocks: 0 LBC, 1 Opus CELT's (encoder only)
        int tfOpus = 0;       // CELT-style per-band time / frequency resolution: the L1-norm choice smoothed across bands for short blocks, plus Haar time splits of long blocks (header byte 40)
        int psIpd = 0;        // parametric stereo phase difference: 0 sent up to 2 kHz, 1 up to 6 kHz (NECP parameter byte 0 bit 5 clear = 6 kHz), 2 not sent
        int stPs = 0;         // music mode: 1 = parametric stereo (mono downmix + IID/ICC/IPD parameters, encoder only)
        int bweOpts = 0;      // MDCT + BWE option bits (encoder only; see the -cv comment)
        int tilt = 0;        // allocator HF de-emphasis: 0 = auto (from the bitrate), else 16 - brightness in 1/16 steps per kHz (1..31, header flags bits 3..7); 16 = flat, smaller = brighter
        int pulse100 = 0;     // pulse-coded bandwidth limit in 100 Hz units (0 = auto from the bitrate; header byte 26)
        int minDenTo = 0;     // minimum pulse density applies up to: 0 everywhere, 1..4 = 4 / 5 / 6 / 8 kHz; bands above may take any pulse count (header byte 30)
        int hfSteady = 0;     // steady high bands: 0 off, 1..4 = lift quiet bands above 4 kHz 25..100 % of the way to the mean level in allocation (header byte 29)
        int rdoq = 0;         // encoder only, pulse search: -1 CELT's, 0 nearest codeword, > 0 rate-distortion refined (lambda in %)
        int tns = 0;          // temporal noise shaping on long frames (header byte 27 bit 2)
        int tnsThr = 14;      // encoder only: minimum prediction gain, in tenths (14 = 1.4)
        int floorQ3 = 0;      // allocator floor: minimum bits per coefficient (1/8 bit) for every codable band near the loudest (header byte 31)
        int hfDetail = 0;     // noise-only treble above the pulse bandwidth: 0 wide bands (128 bins) and a coarse level step; 1/2/3 = fine level step (same as below the cutoff) with 128/64/32-bin bands (header byte 36 bits 6-7)
        int envAdapt = 2;     // band-adaptive envelope step (header byte 39 bits 6-7; fixed)
        int mfShare = 0;      // how much of the frame the mid floor may take: 0 = 3/4, 1 = 1/2, 2 = 1/3, 3 = 1/4 (header byte 6 bits 5-6). A smaller share lowers the floor evenly and leaves more bits for the loud bass and low mids
        int mfCover = 0;      // mid floor coverage: shrink the floor (to 1/4 bit at least) so every mid band up to the edge keeps real pulses (header byte 39 bit 4)
        int minDen = 0;       // pulse bands (width >= 16) never get a sparse handful of pulses whose positions jump from frame to frame: fewer than width/7 (1), /6 (2), /4 (3) pulses are rounded to none or up to that minimum (header byte 38 bits 6-7)
        int midFloorHi = 0;   // upper edge of the mid-frequency floor: 0 5, 1 8, 2 10, 3 12, 4 14, 5 16, 6 18, 7 20 kHz (header byte 39 bits 2-3, third bit in byte 33 bit 7)
        int envQ4 = -1;       // envelope precision in quarter steps of the level step (encoder only): -1 auto, 0 = 1.5 dB, 4 = 3 dB, 8 = 6 dB; in between, 1-3 / 5-7 use the coarser step in 1/4 .. 3/4 of the bands
        int envMix = 0;       // that quarter part (stream header byte 6 bits 3-4; eres in bits 0-2)
        int mask = 0;         // masking model in the allocator: 0 off, 1 mild, 2 medium, 3 strong (header byte 6 bit 7 and byte 27 bit 4)
        int presence = 0;     // allocation weight of the 2-6 kHz presence bands: 0 off, 1 / 2 / 3 = x += 2 / 4 / 8 steps (1.5 dB each; header byte 37 bits 6-7)
        int bandPrio = 0;     // allocation priority mids > bass > presence > treble, strength 0 off .. 3 strong (header byte 39)
        int midFloor = 0;     // minimum bits per coefficient in 1/8 bit (0 off, up to 48 = 6 bits) in the 300 Hz - 5 kHz bands (header byte 38)
        int vbrMode = 1;      // 0 off (frames stay within 1/8 of the average), 1 constrained (reservoir, as before), 2 VBR (header byte 27 bits 5-6: 0 constrained, 1 off, 2 VBR)
        int vbrInt = 5;       // VBR intensity 1..10 (encoder only)
        int vbrTb = 2;        // VBR transient boost 0..3: short-block frames get 1/1.25/1.5/2x the budget (encoder only)
        int psBias = 0;       // side channel allocation offset index (header byte 28 bits 5-7): 0 none, 1-3 channel 2 treated as 4.5/9/15 dB quieter, 4-7 as 3/6/9/12 dB louder
        int qboost = 0;       // quiet-band boost 0 off .. 3 strong (header byte 36 bits 4-5)
        int stereo = 0;       // encoder only: 0 auto M/S per frame, 1 always L/R, 2 always M/S
        int slope16 = 24;     // allocation slope in 1/16 (header byte 37; fixed)
        int capQ3 = 0;        // allocator soft cap: bits per coefficient (1/8 bit) above which extra bits count a quarter (header byte 35)
        int fold = 0;         // noise-filled bands fold in decoded low spectrum: 0 off, 1 adaptive, 2 strong (header byte 36)
        int floorFrac16 = 3;  // floor may use this many sixteenths of the frame budget (header byte 33)
        int floorHz100 = 60;  // floor applies to bands centred at or above this frequency, in 100 Hz (header byte 34)
        int pnMix = 0;        // PVQ bands: 0 off, 1 / 2 = noise fills the energy the pulses are expected to miss (full / half) (header byte 32)
        int mergeLowHz = 0;  // encoder only: in switched frames every pulse band centred below this frequency is merged back to long resolution (low frequencies need the frequency resolution; the time resolution of short blocks is of no use there)
        int mergeFlat = 0;   // encoder only: bands of a switched frame without a time-localised attack (block energies within a factor of 4 / 8 / 16 for 1 / 2 / 3) are always merged back to long resolution, however noise-like they are
        int tfBand = 0;      // encoder only: 1 = every band of a switched frame picks its own block size (merge group 2/4/8..), 0 = merge all blocks or none
        int pitch = 0;        // pitch pre/post-filter (speech / strongly harmonic material); stored in the header
        int sbr = 0;          // bandwidth extension: 0 off, 1 whitened copy-up at fixed mix 0.75, 2 per-band signalled mix, 3 = 2 with harmonic transposition (header byte 32 bits 4-5)
        int sbrSrc = 1;       // patch source start: 0..3 -> 1/2/3/4 kHz (header byte 32 bits 6-7)
        int transSens = 100;  // encoder only: transient detector sensitivity in % (higher = switches more often; 0 = never switch)
    };
    int autoBw(const Params& p) {
        double pc = (double)p.bitrate / p.nch;  // pulse-coded bandwidth grows with rate; above it: envelope + noise (BWE)
        int bw = (int)(3500 + 0.9 * pc);
        bw = std::max(5500, bw);
        return std::min(bw, (int)(p.sr * 0.485));
    }
    // default SBR crossover: the core bandwidth grows with the rate, everything above is patched
    int autoSbrCut(const Params& p) {
        double pc = (double)p.bitrate / p.nch;
        return std::min((int)(p.sr * 0.485), std::max(4500, (int)(4000 + 0.5 * pc)));
    }
    // HF de-emphasis in the allocator, per kHz (1/16 units); relaxes as rate rises so more real treble gets pulses
    int tiltQ16(const Params& p) {
        if (p.tilt > 0) return p.tilt - 16;  // may be negative: favours the treble
        double pc = (double)p.bitrate / p.nch, t = 0.5 - 0.3 * std::min(1.0, std::max(0.0, (pc - 6000) / 10000.0));
        return (int)(t * 16 + 0.5);
    }

    const int SLOTS = 128, QMIN = -60, QMAX = 72, MAXB = 144;  // bands per block: never more than N/minWidth <= 128

    struct Layout {
        int n = 0, nb = 0;
        vector<int> start, off, tilt, cslot, slo, shi;
        vector<char> hf;  // band lies above the pulse-coded bandwidth: envelope + noise only
    };
    Layout makeLayout(int n, int sr, int minW, double growth, bool shortBlk, int bwHz, int tiltQ, int pulseHz, int hfDetail = 0) {
        Layout L;
        L.n = n;
        double binHz = sr * 0.5 / n;
        int s = 0;
        L.start.push_back(0);
        while (s < n) {
            int w = std::max(minW, std::max(4, ((int)(growth * s / 4.0 + 0.5)) * 4));
            int cap = (shortBlk || s * binHz < pulseHz) ? 32 : 64;  // PVQ handles <= 32 bins/band; wider bands are noise-only
            if (s * binHz >= bwHz) { cap = (shortBlk ? 64 : 128) >> std::max(0, hfDetail - 1); cap = std::max(cap, std::max(shortBlk ? 8 : 16, ((n / 96) / 4 + 1) * 4)); }  // BWE region (noise only): few, wide bands; hfDetail 2/3 narrow them (never so narrow that the band count could pass MAXB)
            w = std::min(w, cap);
            if (s + w > n) w = n - s;
            s += w;
            L.start.push_back(s);
        }
        L.nb = (int)L.start.size() - 1;
        for (int b = 0; b < L.nb; b++) {
            int a = L.start[b], e = L.start[b + 1], w = e - a;
            L.hf.push_back(a * binHz >= bwHz);
            L.off.push_back((log2q3(w) + 2) >> 2);
            L.tilt.push_back((int)((a + w / 2) * binHz / 1000.0 * tiltQ / 16.0));
            L.cslot.push_back(std::min(SLOTS - 1, ((a + e) / 2) * SLOTS / n));
            int lo = a * SLOTS / n, hi = std::max(lo + 1, e * SLOTS / n);
            L.slo.push_back(lo); L.shi.push_back(std::min(hi, SLOTS));
        }
        return L;
    }

    // ============================================================ pitch pre/post-filter
    // Encoder: x'[n] = x[n] - g*x[n-T] (comb) flattens the harmonic structure before the MDCT. Decoder: the exact
    // inverse y[n] = y'[n] + g*y[n-T] re-imposes it, so quantisation noise is shaped to sit under the harmonics
    // (where speech masks it). Parameters (lag, gain) are per region of N samples and are cross-faded over N/4
    // samples at region boundaries; the inverse uses the identical weights, so it is exact without quantisation.
    static bool gPitchDbg = false; static int gCorePitch = 1, gCorePitchHz = 330;
    struct PitchParams { int on = 0, lag = 0, gq = 0; };  // gain = gq / 10, gq 1..7

    static PitchParams estimatePitch(const float* x, size_t start, int N, int Tmin, int nLags) {
        PitchParams pp;
        double e0 = 0;
        for (int i = 0; i < N; i++) e0 += (double)x[start + i] * x[start + i];
        if (e0 < 1e-6 * N) return pp;  // silence
        const int Tmax = std::min(Tmin + nLags - 1, (int)start);
        if (Tmax < Tmin) return pp;
        vector<double> r(Tmax + 2, 0.0);
        double eT = 0;
        for (int i = 0; i < N; i++) eT += (double)x[start + i - Tmin] * x[start + i - Tmin];
        for (int T = Tmin; T <= Tmax; T++) {
            double ac = 0;
            const float* a = x + start;
            const float* b = x + start - T;
            for (int i = 0; i < N; i++) ac += (double)a[i] * b[i];
            r[T] = ac / std::sqrt(e0 * eT + 1e-12);
            if (T < Tmax) eT += (double)x[start - T - 1] * x[start - T - 1] - (double)x[start + N - T - 1] * x[start + N - T - 1];
        }
        int Tb = Tmin;
        for (int T = Tmin; T <= Tmax; T++) if (r[T] > r[Tb]) Tb = T;
        const double rmax = r[Tb];
        for (int d = 4; d >= 2; d--) {  // prefer the fundamental over its multiples
            int T2 = (int)std::lround((double)Tb / d);
            if (T2 < Tmin) continue;
            int best = T2;
            for (int T = std::max(Tmin, T2 - 1); T <= std::min(Tmax, T2 + 1); T++) if (r[T] > r[best]) best = T;
            if (r[best] >= 0.85 * rmax) { Tb = best; break; }
        }
        const double rb = r[Tb];
        if (rb < 0.5) return pp;
        pp.on = 1; pp.lag = Tb;
        // gain ~ 0.5 x the measured periodicity: moves noise under the harmonics at no measurable SNR cost
        pp.gq = std::min(5, std::max(1, (int)std::lround(rb * 5.0)));
        return pp;
    }

    // in place; region j covers samples [j*N, (j+1)*N) of the padded signal, pp[j] are its parameters
    static void pitchFilter(vector<float>& x, const vector<PitchParams>& pp, int N, bool inverse) {
        const int ov = std::max(1, N / 4);
        vector<float> ramp(ov);
        for (int k = 0; k < ov; k++) { double sn = std::sin(kPi / 2 * (k + 0.5) / ov); ramp[k] = (float)(sn * sn); }
        vector<float> src;
        if (!inverse) src = x;
        float* y = x.data();
        const float* in = inverse ? y : src.data();
        const int F = (int)pp.size();
        for (int j = 1; j < F; j++) {
            const PitchParams& c = pp[j], & p = pp[j - 1];
            const float gc = c.on ? c.gq * 0.1f : 0.f, gp = p.on ? p.gq * 0.1f : 0.f;
            if (gc == 0 && gp == 0) continue;
            for (int k = 0; k < N; k++) {
                size_t n = (size_t)j * N + k;
                if (n >= x.size()) break;
                const float w = k < ov ? ramp[k] : 1.f;
                float fb = 0;
                if (gp > 0 && w < 1) { long m = (long)n - p.lag; if (m >= 0) fb += (1 - w) * gp * in[m]; }
                if (gc > 0) { long m = (long)n - c.lag; if (m >= 0) fb += w * gc * in[m]; }
                if (!inverse) y[n] = in[n] - fb; else y[n] += fb;
            }
        }
    }

    // progress / statistics shared with the GUI server (cheap atomics; one job at a time)
    int gNoiseMask = 63;  // decoder test switch: bit0..3 noise fill below 2k / 2-6k / 6-12k / above 12k, bit4 bands above the pulse bandwidth, bit5 the part of the side that parametric stereo invents
    std::atomic<int> gStage{ 0 }, gProgress{ 0 };  // stage: 0 idle, 1 prepare, 2 encode, 3 decode, 4 done
    struct EncStats { int frames = 0, mid = 0, shortf = 0, tes = 0, pitchOn = 0; long mergeCand = 0, mergeTaken = 0; };
    EncStats gStats;
    // bit accounting: range-coder cost (Q3 bits) attributed to named categories, encoder side only
    struct BitRow { const char* name = ""; double bits = 0; };
    enum { CAT_MAX = 16 };
    double gCat[CAT_MAX] = {}; i64 gCatLast = 0;
    int gCatKind = 0;  // 0 music
    inline void catReset(int kind) { for (double& v : gCat) v = 0; gCatKind = kind; }
    inline vector<BitRow> catRows(size_t fileBytes) {
        static const char* kM[] = { "Frame header (type, M/S, mono)", "TNS filters", "Merge / grouping flags", "Band envelope (below bandwidth limit)", "Treble temporal envelope",
            "Parametric stereo (PS) correlation", "Rate-control level", "Pulses (spectral detail)", "eSBR tonal mix index", "eSBR high-band envelope", 0, 0, "Stream header", "Sinusoidal layer" };
        static const char* kC[] = { "LPC (spectral envelope)", "Pulse counts", "Pitch gain", "Pitch lag", "Pulse positions and signs", "Noise level",
            "Pulse / noise gains", 0, 0, 0, 0, 0, "Stream header" };
        const char** nm = gCatKind ? kC : kM;
        vector<BitRow> v; double sum = 0;
        for (int k = 0; k < CAT_MAX; k++) if (nm[k] && k < 14 && gCat[k] > 0) { BitRow b; b.name = nm[k]; b.bits = gCat[k]; v.push_back(b); sum += gCat[k]; }
        const double rest = (double)fileBytes * 8.0 - sum;
        if (rest > 0) { BitRow b; b.name = "Entropy-coder rounding"; b.bits = rest; v.push_back(b); }
        for (size_t i = 1; i < v.size(); i++) for (size_t j = i; j > 0 && v[j].bits > v[j - 1].bits; j--) { BitRow t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
        return v;
    }
    inline std::string bitsJson(const vector<BitRow>& v) {
        std::string s = ",\"bits\":[";
        for (size_t i = 0; i < v.size(); i++) { char t[160]; snprintf(t, sizeof t, "%s[\"%s\",%.0f]", i ? "," : "", v[i].name, v[i].bits); s += t; }
        return s + "]}";
    }
    inline void catBegin(const RC& rc) { if (rc.encoding) gCatLast = rc.tellQ3(); }
    inline void catMark(const RC& rc, int k) { if (rc.encoding) { const i64 t = rc.tellQ3(); gCat[k] += (double)(t - gCatLast) / 8.0; gCatLast = t; } }

    // ============================================================ filters
    // zero-phase 4th-order Butterworth high/low-pass (two biquads run forward, then backward)
    static void butter4ZeroPhase(const float* x, float* y, size_t n, double fc, double fs, bool highpass) {
        double bq[2][5];
        const double Q[2] = { 0.5411961, 1.3065630 };
        for (int k = 0; k < 2; k++) {
            double w0 = 2 * kPi * fc / fs, cw = std::cos(w0), al = std::sin(w0) / (2 * Q[k]), a0 = 1 + al;
            const double sgn = highpass ? 1.0 : -1.0;
            bq[k][0] = (1 + sgn * cw) / 2 / a0; bq[k][1] = -sgn * (1 + sgn * cw) / a0; bq[k][2] = (1 + sgn * cw) / 2 / a0;
            bq[k][3] = -2 * cw / a0; bq[k][4] = (1 - al) / a0;
        }
        vector<double> t(n);
        double* tp = t.data();
        for (size_t i = 0; i < n; i++) tp[i] = x[i];
        for (int pass = 0; pass < 2; pass++)
            for (int k = 0; k < 2; k++) {
                double z1 = 0, z2 = 0;
                const double b0 = bq[k][0], b1 = bq[k][1], b2 = bq[k][2], a1 = bq[k][3], a2 = bq[k][4];
                if (pass == 0) for (size_t i = 0; i < n; i++) { double in = tp[i], out = b0 * in + z1; z1 = b1 * in - a1 * out + z2; z2 = b2 * in - a2 * out; tp[i] = out; }
                else for (size_t i = n; i-- > 0;) { double in = tp[i], out = b0 * in + z1; z1 = b1 * in - a1 * out + z2; z2 = b2 * in - a2 * out; tp[i] = out; }
            }
        for (size_t i = 0; i < n; i++) y[i] = (float)tp[i];
    }

    // ============================================================ core codec state
    class Core {
    public:
        Params P;
        int N;
        int nblk[4] = { 1, 2, 4, 8 };  // frame types: long, N/512 blocks of 512, N/256 of 256, N/128 of 128 (set in ctor)
        Layout lay[4];
        int nbCoded[4];
        MDCT mdct[4];
        std::map<u64, vector<float>> winCache;
        // Envelope: an adaptive linear predictor (integer LMS over the previous frame and the bands below) followed by
        // binary coding of the residual with 9 mixed contexts.
        static constexpr int kEnvIn = 9, kEnvNodes = 12;
        static constexpr int kEnvCtx[kEnvIn] = { 40, 64 * 48, 480, 300, 256, 625, 625, 960, 1920 };
        static constexpr int envCtxTotal() { int t = 0; for (int i = 0; i < kEnvIn; i++) t += kEnvCtx[i]; return t; }
        vector<Cnt> envC;                      // on the heap: the decoder copies the whole state for seeking
        int32_t envW[24][kEnvIn + 1];
        int32_t envLms[2][4][12] = {};
        int envAct = 256;                      // running mean |residual|, Q8
        int prevRes[2][SLOTS] = {};
        uint8_t prevKd[2][SLOTS];  // pulses per bin of the previous frame (x16) per envelope slot: bands that got few pulses use a coarser envelope step
        bool kdInit = false;
        BitModel bT1[4], bT2[4], bT3[4], bMS[2], bMono[2];
        // Mid-range detail: in short/mid frames a band can be "merged": its coefficients are transformed across
        // the frame's blocks with an orthonormal DCT-IV, turning time slots back into frequency slots. A
        // sustained tone then collapses into one or two sub-bins instead of a pulse in every block.
        long mergeCand = 0, mergeTaken = 0;  // statistics
        uint8_t mflag[MAXB] = {};       // per band, shared by both channels (encoder input / decoder output)
        BitModel bMerge[4], bMergeUp[6][6];
        BitModel bSplitAny, bSplit[3];        // Haar time splits of long-block bands
        uint8_t smode[MAXB] = {};            // split level (0..2) of each band of the current long frame             // ctx = previous band's flag, previous frame's flag at this frequency
        uint8_t prevMslot[SLOTS] = {};
        vector<float> mC[33];           // DCT-IV matrices by size (number of blocks)
        int prevPc[2][SLOTS];
        // pitch filter parameters of the current region (encoder input / decoder output) and their coding state
        int pfOn = 0, pfLag = 0, pfGq = 0, prevPfOn = 0, prevPfLag = 0, pfTmin = 16;
        BitModel bPf[2];
        // context-modelled pulse vectors: unary magnitude per bin; context = pulses left per bin still to code, the previous
        // frame's (smoothed) magnitude at the same bins, and the previous bin's magnitude
        // Pulse magnitudes: unary bits predicted by 4 mixed contexts
        vector<Cnt> pmA, pmB, pmC, pmD;
        int32_t pmW0[44][5], pmW1[64][5];
        uint8_t p2R[2][4096];  // magnitudes two long frames back
        uint8_t prevR[2][4096], curR[2][4096];  // |y| * 4 * w / k per bin of the last / current long frame (255 = unknown)
        // contexts of one bin of a pulse vector; the unary position (0..13) is added per bit
        struct PCtx { int a, b, c, d, w0, w1; };
        PCtx pulseCtx(int i, int w, int k, int rem, int prevM, int prev2M, int ch, int base) const {
            const int left = w - i;
            int pc = 5, v0 = 255, vm = 255, vm2 = 255, vp = 255, vp2 = 255, q0 = 255;
            if (base >= 0) {
                const uint8_t* pr = prevR[ch];
                const int c = base + i;
                v0 = pr[c]; q0 = p2R[ch][c];
                if (c > 0) vm = pr[c - 1];
                if (c > 1) vm2 = pr[c - 2];
                if (c + 1 < 4096) vp = pr[c + 1];
                if (c + 2 < 4096) vp2 = pr[c + 2];
            }
            const bool has = v0 != 255;
            const int l = vm == 255 ? v0 : vm, h = vp == 255 ? v0 : vp;
            if (has) {
                int sm = v0 * 2, cnt = 2;
                if (vm != 255) { sm += vm; cnt++; }
                if (vp != 255) { sm += vp; cnt++; }
                const int v = sm / cnt;
                pc = v < 1 ? 0 : v < 3 ? 1 : v < 6 ? 2 : v < 12 ? 3 : 4;
            }
            auto qv8 = [](int v) { return v == 255 ? 7 : v < 1 ? 0 : v < 3 ? 1 : v < 6 ? 2 : v < 10 ? 3 : v < 16 ? 4 : v < 24 ? 5 : 6; };
            const int nbr = has ? (v0 * 2 + l + h) / 4 : 255;
            const int wide = has ? ((vm2 == 255 ? v0 : vm2) + l + v0 + h + (vp2 == 255 ? v0 : vp2)) / 5 : 255;
            const int hist = has ? (v0 + (q0 == 255 ? v0 : q0)) / 2 : 255;
            const int e8 = rem * 8 / left;
            const int rcl = e8 < 2 ? 0 : e8 < 4 ? 1 : e8 < 8 ? 2 : e8 < 16 ? 3 : e8 < 32 ? 4 : 5;
            const int rf = e8 < 1 ? 0 : e8 < 2 ? 1 : e8 < 3 ? 2 : e8 < 4 ? 3 : e8 < 6 ? 4 : e8 < 8 ? 5 : e8 < 12 ? 6 : e8 < 16 ? 7 : e8 < 24 ? 8 : e8 < 32 ? 9 : 10;
            const int p1 = std::min(prevM, 3), p2 = std::min(prev2M, 3);
            PCtx x;
            x.a = (rcl * 6 + pc) * 3 + std::min(prevM, 2);
            x.b = (qv8(nbr) * 8 + qv8(wide)) * 88 + rf * 8;
            x.c = (std::min(rem, 31) * 32 + std::min(left, 31)) * 4;
            x.d = (qv8(hist) * 16 + p1 * 4 + p2) * 8 + (rem == k ? 1024 : 0);
            x.w0 = rf; x.w1 = p1 * 8 + qv8(nbr);
            return x;
        }
        void codePulses(RC& rc, int* y, int w, int k, bool enc, int ch, int base) {
            int rem = k, prevM = 0, prev2M = 0;
            for (int i = 0; i < w; i++) {
                if (rem == 0) { if (!enc) for (int j = i; j < w; j++) y[j] = 0; break; }
                const int left = w - i, mag = enc ? std::abs(y[i]) : 0;
                int m;
                if (left == 1) m = rem;
                else {
                    const PCtx x = pulseCtx(i, w, k, rem, prevM, prev2M, ch, base);
                    m = 0;
                    while (m < rem && m < 14) {
                        const int u3 = std::min(m, 3), u7 = std::min(m, 7);
                        Cnt* c[4] = { &pmA[(size_t)x.a * 4 + u3], &pmB[(size_t)x.b + u7], &pmC[(size_t)x.c + u3], &pmD[(size_t)x.d + u7] };
                        int32_t* wt[2] = { pmW0[u3 * 11 + x.w0], pmW1[x.w1] };
                        if (!rc.mbit<4, 2>(c, wt, 3, enc ? mag > m : 0)) break;
                        m++;
                    }
                    if (m == 14 && rem > 14) m = 14 + (int)rc.uni((u64)(enc ? mag - 14 : 0), (u64)(rem - 14 + 1));
                }
                if (m > 0) { int sg = (int)rc.uni((u64)(enc ? (y[i] < 0) : 0), 2); if (!enc) y[i] = sg ? -m : m; }
                else if (!enc) y[i] = 0;
                rem -= m; prev2M = prevM; prevM = m;
            }
            if (base >= 0) for (int i = 0; i < w; i++) curR[ch][base + i] = (uint8_t)std::min(254, std::abs(y[i]) * w * 4 / k);
        }
        static const float* costTab() {  // -log2(p / 16384) for p = 0..16384 (the wasm build would otherwise call JS Math.log2 for every bit cost)
            static float t[16385]; static bool init = false;
            if (!init) { for (int i = 1; i <= 16384; i++) t[i] = (float)-std::log2(i / 16384.0); t[0] = t[1]; init = true; }
            return t;
        }
        static double bcost(const BitModel& m, int b) {
            const u32 p = ((u32)m.a + m.b) >> 1;
            const u32 Pp = std::min<u32>(std::max<u32>(p >> 2, LBC_PMIN), 16384 - LBC_PMIN);
            return costTab()[b ? 16384 - Pp : Pp];
        }
        // read-only twin of codePulses: bits the current models would spend on this vector,
        // resumable at bin `start` from a saved state; optionally records the state before each bin (bitsAt/remAt/pmAt have w+1 entries)
        double pulseBitsFrom(const int* y, int w, int k, int ch, int base, int start, double bits, int rem, int prevM, double* bitsAt, int* remAt, int* pmAt) const {
            const float* cost = costTab();
            int prev2M = start >= 2 ? std::abs(y[start - 2]) : 0;
            for (int i = start; i < w; i++) {
                if (bitsAt) { bitsAt[i] = bits; remAt[i] = rem; pmAt[i] = prevM; }
                if (rem == 0) { if (bitsAt) for (int t = i + 1; t <= w; t++) { bitsAt[t] = bits; remAt[t] = 0; pmAt[t] = prevM; } return bits; }
                const int left = w - i, mag = std::abs(y[i]);
                int m;
                if (left == 1) m = rem;
                else {
                    const PCtx x = pulseCtx(i, w, k, rem, prevM, prev2M, ch, base);
                    m = 0;
                    while (m < rem && m < 14) {
                        const int more = mag > m, u3 = std::min(m, 3), u7 = std::min(m, 7);
                        const Cnt* c[4] = { &pmA[(size_t)x.a * 4 + u3], &pmB[(size_t)x.b + u7], &pmC[(size_t)x.c + u3], &pmD[(size_t)x.d + u7] };
                        const int32_t* wt[2] = { pmW0[u3 * 11 + x.w0], pmW1[x.w1] };
                        int sv[5], dot[2];
                        const int p1 = cmPredict<4, 2>(c, wt, sv, dot);
                        bits += cost[std::min(std::max((more ? p1 : 65536 - p1) >> 2, 16), 16384 - 16)];
                        if (!more) break;
                        m++;
                    }
                    if (m == 14 && rem > 14) { m = mag; bits += std::log2((double)(rem - 13)); }
                }
                if (m > 0) bits += 1.0;
                rem -= m; prev2M = prevM; prevM = m;
            }
            if (bitsAt) { bitsAt[w] = bits; remAt[w] = rem; pmAt[w] = prevM; }
            return bits;
        }
        // Local search around the nearest PVQ point: move one pulse to a neighbouring bin when bits + distortion-equivalent bits drop.
        void rdoRefine(const float* u, int w, int k, int* y, int ch, int base) const {
            const double lam = P.rdoq / 100.0 * 0.5 * w;
            auto flog2 = [](double x) {  // |error| < 2e-5, no libm call
                union { double d; uint64_t u; } v; v.d = x;
                const int e = (int)((v.u >> 52) & 0x7ff) - 1023; v.u = (v.u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
                const double m = v.d, t = (m - 1.0) / (m + 1.0), t2 = t * t;
                return e + 2.885390081777927 * t * (1.0 + t2 * (1.0 / 3.0 + t2 * (0.2 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0)))));
                };
            double pB[PVQ_MAXN + 1], tB[PVQ_MAXN + 1]; int pR[PVQ_MAXN + 1], tR[PVQ_MAXN + 1], pM[PVQ_MAXN + 1], tM[PVQ_MAXN + 1];
            // distortion term of the current vector, updated incrementally
            double dot = 0, ss = 0;
            for (int i = 0; i < w; i++) { dot += u[i] * y[i]; ss += (double)y[i] * y[i]; }
            auto dterm = [&](double dt, double sq) { const double c = sq > 0 ? dt / std::sqrt(sq) : 0; return lam * flog2(std::max(2.0 - 2.0 * c, 1e-4)); };
            double best = pulseBitsFrom(y, w, k, ch, base, 0, 0.0, k, 0, pB, pR, pM) + dterm(dot, ss);
            for (int pass = 0; pass < 3; pass++) {
                bool improved = false;
                for (int i = 0; i < w; i++) {
                    if (!y[i]) continue;
                    for (int dj = -2; dj <= 2; dj++) {
                        const int j = i + dj;
                        if (!dj || j < 0 || j >= w || !y[i]) continue;
                        const int si = y[i] > 0 ? 1 : -1, sj = y[j] ? (y[j] > 0 ? 1 : -1) : (u[j] >= 0 ? 1 : -1);
                        const double ndot = dot - u[i] * si + u[j] * sj, nss = ss + (double)(y[i] - si) * (y[i] - si) - (double)y[i] * y[i] + (double)(y[j] + sj) * (y[j] + sj) - (double)y[j] * y[j];
                        y[i] -= si; y[j] += sj;
                        const int s0 = std::min(i, j);
                        for (int t = 0; t <= s0; t++) { tB[t] = pB[t]; tR[t] = pR[t]; tM[t] = pM[t]; }
                        const double c = pulseBitsFrom(y, w, k, ch, base, s0, pB[s0], pR[s0], pM[s0], tB, tR, tM) + dterm(ndot, nss);
                        if (c < best - 1e-9) {
                            best = c; improved = true; dot = ndot; ss = nss;
                            for (int t = s0; t <= w; t++) { pB[t] = tB[t]; pR[t] = tR[t]; pM[t] = tM[t]; }
                        }
                        else { y[i] += si; y[j] -= sj; }
                    }
                }
                if (!improved) break;
            }
        }
        static inline int gTnsDamp = 60;  // encoder: percent of each reflection coefficient that is used (damping limits the noise gain of the synthesis filter)
        static inline int gTnsNoise = 2;  // 0: old behaviour, 1: noise-filled bands above kTesHz keep their treble temporal envelope in TNS frames instead of passing through the TNS synthesis filter, 2 (default): all noise fill in the TNS range bypasses the synthesis filter (the filter was turning noise fill into level bursts at transients)
        static inline long gTnsFr = 0, gTnsOn = 0, gTnsTog = 0;  // encoder statistics: long channel-frames, frames with TNS, on/off changes
        int tnsN[2] = {}, tnsI[2][8] = {}, prevTns[2] = {}, tnsLo = 0, tnsHi = 0;
        BitModel bTns[2][2];
        AModel<8> tnsOrd; AModel<16> tnsCf[4];
        static void tnsCoefs(const int* idx, int n, float* a) {
            double aa[10] = { 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int i = 0; i < n; i++) {
                const double k = std::sin(idx[i] / (idx[i] >= 0 ? 4.775 : 5.411)), old[10] = { aa[0], aa[1], aa[2], aa[3], aa[4], aa[5], aa[6], aa[7], aa[8], aa[9] };
                const int i1 = i + 1;
                for (int j = 1; j < i1; j++) aa[j] = old[j] + k * old[i1 - j];
                aa[i1] = k;
            }
            for (int i = 0; i <= n; i++) a[i] = (float)aa[i];
        }
        // encoder: fit and apply the analysis filter in place on x (a long frame's spectrum); sets tnsN/tnsI when it is worth it
        void tnsAnalyze(float* x, int c) {
            tnsN[c] = 0;
            const int lo = tnsLo, hi = tnsHi;
            if (hi - lo < 64) return;
            double r[9];
            for (int lag = 0; lag <= 8; lag++) {
                double acc = 0;
                for (int k = lo + lag; k < hi; k++) acc += (double)x[k] * x[k - lag];
                r[lag] = acc * std::exp(-0.5 * (0.02 * lag) * (0.02 * lag));
            }
            if (r[0] < 1e-12) return;
            double a[9] = { 1, 0, 0, 0, 0, 0, 0, 0, 0 }, kk[9] = {}, err = r[0];
            for (int i = 1; i <= 8; i++) {
                double acc = r[i];
                for (int j = 1; j < i; j++) acc += a[j] * r[i - j];
                const double k = -acc / err;
                double old[9]; for (int j = 0; j < 9; j++) old[j] = a[j];
                for (int j = 1; j < i; j++) a[j] = old[j] + k * old[i - j];
                a[i] = k; kk[i] = k; err *= (1 - k * k);
                if (err < 1e-12) break;
            }
            if (r[0] / std::max(err, 1e-30) < P.tnsThr / 10.0) return;
            int idx[8], n = 0;
            for (int i = 0; i < 8; i++) {
                const double k = std::min(0.999, std::max(-0.999, kk[i + 1] * gTnsDamp / 100.0));
                idx[i] = (int)std::lrint(std::atan2(k, std::sqrt(1.0 - k * k)) * (k >= 0 ? 4.775 : 5.411));
                idx[i] = std::min(7, std::max(-8, idx[i]));
                if (idx[i]) n = i + 1;
            }
            if (!n) return;
            float cf[10]; tnsCoefs(idx, n, cf);
            vector<float> e(x + lo, x + hi);
            for (int k = lo; k < hi; k++) {
                float acc = x[k];
                for (int i = 1; i <= n && k - i >= lo; i++) acc += cf[i] * x[k - i];
                e[k - lo] = acc;
            }
            for (int k = lo; k < hi; k++) x[k] = e[k - lo];
            tnsN[c] = n;
            for (int i = 0; i < n; i++) tnsI[c][i] = idx[i];
        }
        AModel<32> pfDelta;
        AModel<8> pfGain;
        // ---- bandwidth extension (eSBR-style whitened copy-up with a signalled tonality mix)
        double mfeF = 0;                      // smoothed coverage floor level
        double mfeTopF = 0;                   // the same for the bands above the minimum pulse density limit
        double mfBudget = 0;                  // smoothed frame budget for the mid-frequency floor
        AModel<4> sbrM[2][4];                 // [channel][previous index]
        uint8_t sbrSlot[2][SLOTS] = {};       // last mix index per channel and frequency slot
        float sbrSrcBuf[4096], sbrEnv[4096];  // patch source and per-bin envelope of the current block
        static constexpr float kSbrMix[4] = { 0.f, 0.4f, 0.75f, 1.f };
        // encoder: score 0..3 from the tonality (excess kurtosis) of the original band x and of the whitened patch v
        static float sbrScore(const float* x, int w, const float* v) {
            double s2 = 0, s4 = 0, p2 = 0, p4 = 0;
            for (int i = 0; i < w; i++) { double c = (double)x[i] * x[i], d = (double)v[i] * v[i]; s2 += c; s4 += c * c; p2 += d; p4 += d * d; }
            if (s2 < 1e-20 || p2 < 1e-20) return 0.f;
            const double ko = w * s4 / (s2 * s2) - 3, kp = w * p4 / (p2 * p2) - 3;
            if (ko < 0.7) return 0.f;
            return (float)(3.0 * std::min(1.0, ko / std::max(kp, 0.7)));
        }
        int curType = 0, curTypePrev = 0, prevMS = 0, monoFlag = 0, prevMono = 0;
        // treble temporal envelope (TES) for noise-filled bands >= kTesHz in long frames
        static constexpr int kTesHz = 4000;
        BitModel bTES[2];
        AModel<21> tesM[3];
        int prevTes = 0, tesFlag = 0, tesN = 8, tesQ[32] = {};  // tesN = N/128 gains per region
        double tesA[32] = {};  // encoder input: treble power per 128-sample segment of this frame's region
        bool tesHaveA = false;
        double ehfPrev = -1;  // treble band energy of the previous frame (-1: previous frame was not long)
        int frameIdx = 0;
        u32 seed = 12345;
        float gainTab[QMAX - QMIN + 1];

        explicit Core(const Params& p) : P(p) {
            pvqInit();
            std::memset(prevR, 255, sizeof prevR); std::memset(curR, 255, sizeof curR); std::memset(p2R, 255, sizeof p2R);
            envC.assign((size_t)envCtxTotal() * kEnvNodes, Cnt());
            for (auto& w : envW) for (auto& v : w) v = 16384;
            pmA.assign(6 * 6 * 3 * 4, Cnt()); pmB.assign(64 * 88, Cnt()); pmC.assign(32 * 32 * 4, Cnt()); pmD.assign(2048, Cnt());
            for (auto& w : pmW0) for (auto& v : w) v = 6554;
            for (auto& w : pmW1) for (auto& v : w) v = 6554;
            N = frameLen(P.log2N);
            { const double bh = P.sr * 0.5 / N; tnsLo = (int)(600 / bh); tnsHi = std::min(N, (int)(std::min(P.bwHz > 0 ? P.bwHz : 16000, 16000) / bh)); }
            pfTmin = std::max(16, P.sr / 500);
            nblk[1] = std::max(1, N / 512); nblk[2] = std::max(1, N / 256); nblk[3] = std::max(1, N / 128);
            if (N == 768) { nblk[1] = 2; nblk[2] = 4; nblk[3] = 8; }
            tesN = N / 128;
            for (int t = 0; t < 4; t++) mdct[t].init(N / nblk[t]);
            int tq = tiltQ16(P);
            // pulse-capable (narrow) bands extend further up as the rate rises; above that only the envelope is coded
            double pcr = (double)P.bitrate / P.nch;
            int pulseHz = std::min(P.bwHz, P.pulse100 > 0 ? P.pulse100 * 100 : (int)(5000 + std::max(0.0, pcr - 8000) * 0.5));
            int minWL = std::max(4, ((N / 128) / 4) * 4);
            lay[0] = makeLayout(N, P.sr, minWL, 0.14, false, P.bwHz, tq, pulseHz, P.hfDetail);
            lay[1] = makeLayout(N / nblk[1], P.sr, 8, 0.16, false, P.bwHz, tq, pulseHz, P.hfDetail);
            lay[2] = makeLayout(N / nblk[2], P.sr, 8, 0.20, false, P.bwHz, tq, pulseHz, P.hfDetail);
            lay[3] = makeLayout(N / nblk[3], P.sr, 8, 0.50, true, P.bwHz, tq, pulseHz, P.hfDetail);
            for (int t = 0; t < 4; t++) {
                if (lay[t].nb > MAXB) { fprintf(stderr, "band layout too large\n"); std::abort(); }
                double binHz = P.sr * 0.5 / lay[t].n;
                int c = 0;
                double envHz = P.sr / 2.0;  // every band up to Nyquist
                while (c < lay[t].nb && lay[t].start[c] * binHz < envHz) c++;
                nbCoded[t] = std::max(1, c);
            }
            for (int t = 1; t < 4; t++) {
                int nb = nblk[t];
                for (int g = 2; g <= nb && g <= 32; g <<= 1) {  // DCT-IV matrices for every merge group size
                    if (!mC[g].empty()) continue;
                    mC[g].resize(g * g);
                    for (int j = 0; j < g; j++) for (int b = 0; b < g; b++) mC[g][j * g + b] = (float)(std::sqrt(2.0 / g) * std::cos(kPi / g * (b + 0.5) * (j + 0.5)));
                }
            }
            for (int q = 0; q <= QMAX - QMIN; q++) gainTab[q] = std::pow(2.0f, (q + QMIN) * 0.25f);
            for (int c = 0; c < 2; c++) for (int i = 0; i < SLOTS; i++) prevPc[c][i] = QMIN;
        }

        // block window: 2m samples, left/right overlap slopes of length ll/rr (<= m), Vorbis power-sine shape
        const float* getWin(int m, int ll, int rr) {
            u64 key = ((u64)m << 40) | ((u64)ll << 20) | (u64)rr;
            auto it = winCache.find(key);
            if (it != winCache.end()) return it->second.data();
            vector<float> w(2 * m);
            auto sl = [](int L, int n) { double a = std::sin(kPi * (n + 0.5) / (2.0 * L)); return (float)std::sin(kPi / 2 * a * a); };
            for (int i = 0; i < m; i++) {
                int z = (m - ll) / 2, y = (m - rr) / 2;
                w[i] = i < z ? 0.f : (i < z + ll ? sl(ll, i - z) : 1.f);
                w[2 * m - 1 - i] = i < y ? 0.f : (i < y + rr ? sl(rr, i - y) : 1.f);
            }
            return winCache.emplace(key, std::move(w)).first->second.data();
        }
        // overlap slope between frame types: the smaller block wins (long counts as N)
        int slopeOf(int t) const { return N / nblk[t]; }

        // ---------------- transforms
        void analyze(const float* seg, int prevT, int curT, int nextT, float* out) {
            vector<float> tmp(2 * N);
            int Sp = slopeOf(prevT), Sn = slopeOf(nextT), nb = nblk[curT], m = N / nb, o = N / 2 - m / 2;
            if (curT == 0) o = 0;
            for (int k = 0; k < nb; k++) {
                int ll = k == 0 ? std::min(Sp, m) : m, rr = k == nb - 1 ? std::min(Sn, m) : m;
                const float* w = getWin(m, ll, rr);
                const float* x = seg + o + k * m;
                for (int i = 0; i < 2 * m; i++) tmp[i] = x[i] * w[i];
                mdct[curT].forward(tmp.data(), out + k * m);
            }
        }
        void synth(const float* spec, int prevT, int curT, int nextT, float* acc /*2N, accumulated*/) {
            vector<float> y(2 * N);
            int Sp = slopeOf(prevT), Sn = slopeOf(nextT), nb = nblk[curT], m = N / nb, o = N / 2 - m / 2;
            if (curT == 0) o = 0;
            for (int k = 0; k < nb; k++) {
                int ll = k == 0 ? std::min(Sp, m) : m, rr = k == nb - 1 ? std::min(Sn, m) : m;
                const float* w = getWin(m, ll, rr);
                mdct[curT].inverse(spec + k * m, y.data());
                for (int i = 0; i < 2 * m; i++) acc[o + k * m + i] += y[i] * w[i];
            }
        }

        // orthonormal, self-inverse transform of band [a, a+w) across groups of g adjacent blocks (g = 0: all nbk blocks):
        // g = 1 keeps the block size, g = 2 gives the band twice the frequency resolution (half the time resolution) ...
        static constexpr int kPsBias[8] = { 0, 3, 6, 10, -2, -4, -6, -8 };
        bool noiseOn(int a, int w, int n, bool hf) const {
            const double f = (a + 0.5 * w) * (P.sr * 0.5 / n);
            const int r = f < 2000 ? 0 : f < 6000 ? 1 : f < 12000 ? 2 : 3;
            return ((gNoiseMask >> r) & 1) && (!hf || ((gNoiseMask >> 4) & 1));
        }
        void mergeBand(float* x, int n, int nbk, int a, int w, int g = 0) const {
            if (g <= 0) g = nbk;
            const float* C = mC[g].data();
            float v[32], t[32];
            for (int grp = 0; grp < nbk; grp += g)
                for (int i = 0; i < w; i++) {
                    float* base = x + (size_t)grp * n + a + i;
                    for (int b = 0; b < g; b++) v[b] = base[(size_t)b * n];
                    for (int j = 0; j < g; j++) { float s = 0; for (int b = 0; b < g; b++) s += C[j * g + b] * v[b]; t[j] = s; }
                    for (int j = 0; j < g; j++) base[(size_t)j * n] = t[j];
                }
        }
        // encoder: per band, pick the merge level (group of 2^level blocks; 0 = none) that makes the coefficients
        // sparsest; bands with a time-localised attack stay at level 0. One decision per band for all channels.
        // Haar pairs of neighbouring bins (CELT's haar1): each level halves the time span of the basis functions. Orthogonal and, level by level, its own inverse.
        static void haarBand(float* x, int w, int level, bool inverse) {
            for (int s = 0; s < level; s++) {
                const int k = inverse ? level - 1 - s : s, stride = 1 << k, n0 = (w >> k) / 2;
                for (int i = 0; i < stride; i++)
                    for (int j = 0; j < n0; j++) {
                        float& a = x[stride * 2 * j + i]; float& b = x[stride * (2 * j + 1) + i];
                        const float u = 0.70710678f * a, v = 0.70710678f * b; a = u + v; b = u - v;
                    }
            }
        }
        static int splitMax(int w) { return w < 4 ? 0 : w % 4 == 0 ? 2 : w % 2 == 0 ? 1 : 0; }
        // one resolution level per band, smoothed over frequency (Viterbi), cost = bins * log2 of the L1 norm relative to level 0 (energy is the same at every level, so a smaller L1 means a sparser band)
        static void pickLevels(int nb, const double cost[][6], int nl, double lambda, int* out) {
            static thread_local double acc[MAXB][6]; static thread_local int back[MAXB][6];
            for (int b = 0; b < nb; b++)
                for (int l = 0; l < nl; l++) {
                    double best = 0; int bi = 0;
                    if (b) { best = 1e300; for (int m = 0; m < nl; m++) { const double c = acc[b - 1][m] + lambda * std::abs(l - m); if (c < best) { best = c; bi = m; } } }
                    acc[b][l] = best + cost[b][l]; back[b][l] = bi;
                }
            int l = 0; for (int m = 1; m < nl; m++) if (acc[nb - 1][m] < acc[nb - 1][l]) l = m;
            for (int b = nb - 1; b >= 0; b--) { out[b] = l; l = back[b][l]; }
        }
        // encoder, long blocks: split bands whose energy is bunched in time
        void decideSplit(float* spec[2], int tp) {
            std::memset(smode, 0, sizeof smode);
            if (tp != 0 || !P.tfOpus) return;
            const Layout& L = lay[0];
            const int nb = nbCoded[0];
            static thread_local double cost[MAXB][6];
            for (int b = 0; b < nb; b++) {
                const int a = L.start[b], w = L.start[b + 1] - a, mx = (L.hf[b] || w > 128) ? 0 : splitMax(w);
                double l1[3] = { 0, 0, 0 };
                for (int ch = 0; ch < P.nch; ch++)
                    for (int l = 0; l <= mx; l++) {
                        float t[128];
                        if (w > 128) continue;
                        std::memcpy(t, spec[ch] + a, w * sizeof(float)); haarBand(t, w, l, false);
                        for (int i = 0; i < w; i++) l1[l] += std::fabs(t[i]);
                    }
                for (int l = 0; l < 3; l++) cost[b][l] = l > mx || l1[0] < 1e-6 ? (l ? 1e9 : 0.0) : w * std::log2((l1[l] + 1e-12) / (l1[0] + 1e-12)) + (l ? 0.04 * w * l + 1.0 : 0.0);
            }
            int lv[MAXB];
            pickLevels(nb, cost, 3, 1.0, lv);
            for (int b = 0; b < nb; b++) {
                smode[b] = (uint8_t)lv[b];
                if (lv[b]) for (int ch = 0; ch < P.nch; ch++) haarBand(spec[ch] + L.start[b], L.start[b + 1] - L.start[b], lv[b], false);
            }
        }
        void decideMergeOpus(float* spec[2], int tp) {
            const Layout& L = lay[tp];
            const int n = L.n, nbk = nblk[tp], nb = nbCoded[tp];
            int maxLvl = 0; while ((1 << maxLvl) < nbk) maxLvl++;
            const int nl = std::min(6, maxLvl + 1);
            static thread_local double cost[MAXB][6];
            for (int b = 0; b < nb; b++) {
                const int a = L.start[b], w = L.start[b + 1] - a;
                const bool can = !L.hf[b] && w <= PVQ_MAXN;
                double l1[6] = { 0, 0, 0, 0, 0, 0 };
                if (can)
                    for (int ch = 0; ch < P.nch; ch++)
                        for (int i = 0; i < w; i++) {
                            float v[32];
                            for (int k = 0; k < nbk; k++) v[k] = spec[ch][k * n + a + i];
                            for (int l = 0; l < nl; l++) {
                                const int g = 1 << l;
                                const float* C = l ? mC[g].data() : nullptr;
                                for (int grp = 0; grp < nbk; grp += g)
                                    for (int j = 0; j < g; j++) { float t = 0; if (l) for (int k = 0; k < g; k++) t += C[j * g + k] * v[grp + k]; else t = v[grp]; l1[l] += std::fabs(t); }
                            }
                        }
                for (int l = 0; l < 6; l++) cost[b][l] = l >= nl || !can || l1[0] < 1e-6 ? (l ? 1e9 : 0.0) : w * nbk * std::log2((l1[l] + 1e-12) / (l1[0] + 1e-12)) + (l ? 0.02 * w * nbk * l : 0.0);
            }
            int lv[MAXB];
            pickLevels(nb, cost, nl, 2.0, lv);
            for (int b = 0; b < nb; b++)
                if (lv[b]) {
                    mflag[b] = (uint8_t)lv[b]; mergeTaken++;
                    for (int ch = 0; ch < P.nch; ch++) mergeBand(spec[ch], n, nbk, L.start[b], L.start[b + 1] - L.start[b], 1 << lv[b]);
                }
        }
        void decideMerge(float* spec[2], int tp) {
            std::memset(mflag, 0, sizeof mflag);
            if (P.tfOpus) { if (tp != 0 && nblk[tp] >= 2) decideMergeOpus(spec, tp); return; }
            if (tp == 0 || nblk[tp] < 2) return;
            const Layout& L = lay[tp];
            const int n = L.n, nbk = nblk[tp];
            for (int b = 0; b < nbCoded[tp]; b++) {
                int a = L.start[b], w = L.start[b + 1] - a;
                if (L.hf[b] || w > PVQ_MAXN) continue;  // only bands that can take pulses are worth merging
                double e2 = 0;
                float tv[2][32][32];  // [ch][bin][block]
                for (int ch = 0; ch < P.nch; ch++)
                    for (int i = 0; i < w; i++)
                        for (int k = 0; k < nbk; k++) { tv[ch][i][k] = spec[ch][k * n + a + i]; e2 += (double)tv[ch][i][k] * tv[ch][i][k]; }
                if (e2 < 1e-9) continue;
                mergeCand++;
                // bits ~ sum log2(1 + c^2 / (theta * mean energy)): counts significant coefficients, so a tone
                // standing out of loud broadband noise still registers as compact
                const double cnt = (double)P.nch * w * nbk, thr = kMergeTheta * e2 / cnt;
                double best = 0;
                for (int ch = 0; ch < P.nch; ch++)
                    for (int i = 0; i < w; i++)
                        for (int k = 0; k < nbk; k++) best += std::log2(1.0 + (double)tv[ch][i][k] * tv[ch][i][k] / thr);
                int bestLvl = 0;
                if (P.mergeLowHz && (a + 0.5 * w) * (P.sr * 0.5 / n) < P.mergeLowHz) { int ml = 0; while ((1 << ml) < nbk) ml++; mflag[b] = (uint8_t)ml; mergeTaken++; for (int ch = 0; ch < P.nch; ch++) mergeBand(spec[ch], n, nbk, a, w, 1 << ml); continue; }
                if (P.mergeFlat) {  // a band whose energy does not jump from block to block has no attack to resolve: long resolution
                    double eb[32] = {}; for (int ch = 0; ch < P.nch; ch++) for (int i = 0; i < w; i++) for (int k = 0; k < nbk; k++) eb[k] += (double)tv[ch][i][k] * tv[ch][i][k];
                    const double R = P.mergeFlat == 1 ? 4.0 : P.mergeFlat == 2 ? 8.0 : 16.0; double run = eb[0], rmax = 0;
                    for (int k = 1; k < nbk; k++) { rmax = std::max(rmax, eb[k] / (run / k + 1e-9 * e2 / nbk + 1e-30)); run += eb[k]; }
                    if (rmax < R) { int ml = 0; while ((1 << ml) < nbk) ml++; mflag[b] = (uint8_t)ml; mergeTaken++; for (int ch = 0; ch < P.nch; ch++) mergeBand(spec[ch], n, nbk, a, w, 1 << ml); continue; }
                }
                for (int lvl = 1, g = 2; g <= nbk; lvl++, g <<= 1) {
                    if (!P.tfBand && g != nbk) continue;  // classic: merge all blocks or none
                    const float* C = mC[g].data();
                    double pm = 0;
                    for (int ch = 0; ch < P.nch; ch++)
                        for (int i = 0; i < w; i++)
                            for (int grp = 0; grp < nbk; grp += g)
                                for (int j = 0; j < g; j++) {
                                    float t = 0;
                                    for (int k = 0; k < g; k++) t += C[j * g + k] * tv[ch][i][grp + k];
                                    pm += std::log2(1.0 + (double)t * t / thr);
                                }
                    if (pm < best * (1.0 - kMergeMargin)) { best = pm; bestLvl = lvl; }
                }
                if (bestLvl) {
                    mflag[b] = (uint8_t)bestLvl;
                    mergeTaken++;
                    for (int ch = 0; ch < P.nch; ch++) mergeBand(spec[ch], n, nbk, a, w, 1 << bestLvl);
                }
            }
        }

        // ---------------- bit allocation (integer only => identical on both sides)
        struct AB { int w, x; bool sil; int fl; bool fm = false, top = false; int chn = 0; int lv = 0, bark = 0; };
        // floor weight 0..16: zero below the start frequency, ramping up over 3/4 of that frequency again
        static double midFloorEdge(int i) { static const double k[8] = { 5000.0, 8000.0, 10000.0, 12000.0, 14000.0, 16000.0, 18000.0, 20000.0 }; return k[i & 7]; }
        int floorWeight(double hz) const { const double f0 = P.floorHz100 * 100.0; if (hz < f0) return 0; return (int)std::min(16.0, 1.0 + (hz - f0) * 15.0 / (0.75 * f0 + 1)); }
        int lastD = 0;
        int slopeEff = 16;  // allocation slope of the current frame (steeper in switched frames with swSlope)
        double vbrRefD = 1e9, vbrNeedAvg = 0;
        i64 vbrTarget = 0;
        int prevLvl = 6;
        AModel<16> vbrM[16];
        // bits the allocator would spend at distortion level D (no floors): the frame's demand at a given quality
        i64 needAt(const vector<AB>& ab, int D) const {
            i64 t = 0;
            for (size_t i = 0; i < ab.size(); i++) {
                if (ab[i].sil || ab[i].w > PVQ_MAXN) continue;
                i64 bits = ((i64)ab[i].w * (ab[i].x - D) * P.slope16) >> 4;
                if (P.capQ3 && bits > (i64)ab[i].w * P.capQ3) bits = (i64)ab[i].w * P.capQ3 + (bits - (i64)ab[i].w * P.capQ3) / 4;
                if (bits > 0) t += gCost[ab[i].w][pvqKFit(ab[i].w, (int)std::min<i64>(bits, 1 << 20))];
            }
            return t;
        }
        void allocate(vector<AB>& ab, vector<int>& K, i64 avail) {
            K.assign(ab.size(), 0);
            int ff = P.floorQ3;
            while (ff > 0) {  // the floors may use at most a third of the frame budget
                i64 t = 0;
                for (size_t i = 0; i < ab.size(); i++) if (ab[i].fl) t += gCost[ab[i].w][pvqKFit(ab[i].w, ab[i].w * ff * ab[i].fl / 16)];
                if (t * 16 <= avail * P.floorFrac16) break;
                ff--;
            }
            const int mf = P.midFloor;  // 1/8 bit per coefficient, applied as requested
            int mfe = mf, mfeTop = mf;  // floor level below / above the minimum pulse density limit
            if (mf > 0) {
                // The floor may use at most 3/4 of the frame budget. When the budget is too small for every mid band it is kept at the
                // requested level for the lowest bands and the bands above it stay noise-filled (a smaller floor everywhere would give each
                // band one or two pulses whose position changes every frame: audible flutter). The budget is smoothed so the limit does not jump.
                if (mfBudget <= 0) mfBudget = (double)avail;
                static const int kMfShare[4] = { 9, 6, 4, 3 };  // in twelfths
                const i64 cap = (i64)std::min((double)avail, mfBudget), share = kMfShare[P.mfShare & 3];
                mfBudget += 0.1 * ((double)avail - mfBudget);
                if (P.mfCover) {  // coverage: lower the floor (not below 1/4 bit) until every mid band fits, so real pulses reach the upper edge for the band replication
                    int mfMin = 2;  // with a minimum pulse density the floor is never lowered to a sparse handful of pulses: the bands that do not fit stay noise-filled instead
                    if (P.minDen) { const int kmn = (32 + (P.minDen == 1 ? 6 : P.minDen == 2 ? 5 : 3)) / (P.minDen == 1 ? 7 : P.minDen == 2 ? 6 : 4); while (mfMin < mf && pvqKFit(32, 32 * mfMin) < kmn) mfMin++; }
                    for (mfe = mf; mfe > mfMin; mfe--) {
                        i64 tt = 0;
                        for (size_t i = 0; i < ab.size(); i++) if (ab[i].fm && !ab[i].top && !ab[i].sil && ab[i].w <= PVQ_MAXN) tt += gCost[ab[i].w][pvqKFit(ab[i].w, ab[i].w * mfe)];
                        if (tt * 12 <= cap * share) break;
                    }
                    // the level that fits changes with every frame's budget: follow it slowly so the number of pulses per band does not wobble (swish); never above what fits
                    if (mfeF <= 0) mfeF = mfe;
                    mfeF += (mfe < mfeF ? 0.5 : 0.08) * (mfe - mfeF);
                    mfe = std::min(mf, std::min(mfe, (int)std::lround(mfeF)));
                }
                mfeTop = mfe;
                const bool split = P.minDen && P.minDenTo;
                if (split && P.mfCover) {  // above the limit the floor takes what the lower bands leave, down to 1/4 bit, without a minimum pulse count
                    i64 lowCost = 0;
                    for (size_t i = 0; i < ab.size(); i++) if (ab[i].fm && !ab[i].top && !ab[i].sil && ab[i].w <= PVQ_MAXN) lowCost += gCost[ab[i].w][pvqKFit(ab[i].w, ab[i].w * mfe)];
                    for (mfeTop = mfe; mfeTop > 2; mfeTop--) {
                        i64 tt = lowCost;
                        for (size_t i = 0; i < ab.size(); i++) if (ab[i].fm && ab[i].top && !ab[i].sil && ab[i].w <= PVQ_MAXN) tt += gCost[ab[i].w][pvqKFit(ab[i].w, ab[i].w * mfeTop)];
                        if (tt * 12 <= cap * share) break;
                    }
                    if (mfeTopF <= 0) mfeTopF = mfeTop;
                    mfeTopF += (mfeTop < mfeTopF ? 0.5 : 0.08) * (mfeTop - mfeTopF);
                    mfeTop = std::min(mfeTop, (int)std::lround(mfeTopF));
                }
                // visit the bands in frequency order with the channels interleaved: the budget cap then cuts the top of the spectrum in every channel
                // alike instead of giving the whole floor to the first channel and nothing to the second
                std::vector<i64> ord; ord.reserve(ab.size());
                { int pos[2] = { 0, 0 }; for (size_t i = 0; i < ab.size(); i++) { const int c = ab[i].chn & 1; ord.push_back((i64)(pos[c]++ * 2 + c) * (1 << 24) + (i64)i); } }
                std::sort(ord.begin(), ord.end());
                i64 t = 0; bool stop = false;
                for (int hiPass = 0; hiPass < 2; hiPass++) {  // bands below the density limit first; above it the floor may go up to 3/4 of the frame, so the top is not cut off by the lower bands
                    stop = false;
                    const i64 lim = hiPass ? std::max<i64>(share, 9) : share;
                    for (size_t oi = 0; oi < ord.size(); oi++) {
                        const size_t i = (size_t)(ord[oi] & ((1 << 24) - 1));
                        if (!ab[i].fm || ab[i].top != (hiPass != 0)) continue;
                        if (ab[i].sil || ab[i].w > PVQ_MAXN) continue;
                        if (!stop) { const i64 c = gCost[ab[i].w][pvqKFit(ab[i].w, ab[i].w * (hiPass ? mfeTop : mfe))]; if ((t + c) * 12 > cap * lim) stop = true; else t += c; }
                        if (stop) ab[i].fm = false;
                    }
                }
            }
            auto total = [&](int D, bool fill) -> i64 {
                i64 t = 0;
                for (size_t i = 0; i < ab.size(); i++) {
                    int k = 0;
                    if (!ab[i].sil && ab[i].w <= PVQ_MAXN) {
                        i64 bits = ((i64)ab[i].w * (ab[i].x - D) * slopeEff) >> 4;  // 3/4 of the old slope: flatter, protects weak partials
                        if (ab[i].fl && (i64)ab[i].w * ff * ab[i].fl / 16 > bits) bits = (i64)ab[i].w * ff * ab[i].fl / 16;
                        if (P.capQ3 && bits > (i64)ab[i].w * P.capQ3) bits = (i64)ab[i].w * P.capQ3 + (bits - (i64)ab[i].w * P.capQ3) / 4;
                        if (mf && ab[i].fm && (i64)ab[i].w * (ab[i].top ? mfeTop : mfe) > bits) bits = (i64)ab[i].w * (ab[i].top ? mfeTop : mfe);
                        if (bits > 0) k = pvqKFit(ab[i].w, (int)std::min<i64>(bits, 1 << 20));
                        if (P.minDen && k > 0 && ab[i].w >= 16 && !ab[i].fm && !ab[i].top) { const int km = (ab[i].w + (P.minDen == 1 ? 6 : P.minDen == 2 ? 5 : 3)) / (P.minDen == 1 ? 7 : P.minDen == 2 ? 6 : 4); if (k < km) k = k * 2 >= km ? km : 0; }
                        t += gCost[ab[i].w][k];
                    }
                    if (fill) K[i] = k;
                }
                return t;
                };
            int lo = -120, hi = 200;
            while (lo < hi) { int mid = lo + (hi - lo) / 2; if (total(mid, false) <= avail) hi = mid; else lo = mid + 1; }
            total(lo, true);
            lastD = lo;

        }

        // ---------------- one frame, shared by encoder and decoder.
        // spec[ch] holds N coefficients: input (encoder) / output (decoder).
        void codeFrame(RC& rc, float* spec[2], float* nspec[2], int& nextType, int& ms) {
            const bool enc = rc.encoding;
            int nch = P.nch;
            catBegin(rc);
            {
                int b1 = rc.bit(bT1[curType], nextType != 0), b2 = 0, b3 = 0;
                if (b1) b2 = rc.bit(bT2[curType], nextType >= 2);
                if (b2) b3 = rc.bit(bT3[curType], nextType == 3);
                nextType = b1 ? (b2 ? (b3 ? 3 : 2) : 1) : 0;
            }
            if (nch == 2) ms = rc.bit(bMS[prevMS], ms); else ms = 0;
            prevMS = ms;
            if (nch == 2) { monoFlag = ms ? rc.bit(bMono[prevMono], enc ? monoFlag : 0) : 0; prevMono = monoFlag; }  // frames whose Side is far below Mid carry only Mid
            else monoFlag = 0;
            if (monoFlag) {  // mono frame: only Mid is coded, Side is zero
                nch = 1;
                if (!enc) { std::memset(spec[1], 0, N * sizeof(float)); std::memset(nspec[1], 0, N * sizeof(float)); }
            }
            if (P.pitch) {  // pitch pre/post-filter parameters of this frame's region
                int on = rc.bit(bPf[prevPfOn], enc ? pfOn : 0);
                if (on) {
                    int lagIdx = enc ? pfLag - pfTmin : 0;
                    if (prevPfOn) {
                        int d = lagIdx - prevPfLag, sv = (enc && std::abs(d) <= 15) ? d + 16 : 0;
                        sv = rc.sym(pfDelta, sv);
                        lagIdx = sv == 0 ? (int)rc.uni((u64)lagIdx, 256) : prevPfLag + sv - 16;
                    }
                    else lagIdx = (int)rc.uni((u64)lagIdx, 256);
                    lagIdx = std::min(255, std::max(0, lagIdx));
                    pfLag = pfTmin + lagIdx;
                    prevPfLag = lagIdx;
                    pfGq = std::max(1, rc.sym(pfGain, enc ? pfGq : 0));
                }
                pfOn = on; prevPfOn = on;
            }
            if (!enc) for (int ch = 0; ch < nch; ch++) std::memset(nspec[ch], 0, N * sizeof(float));

            const int tp = curType;
            const Layout& L = lay[tp];
            const int n = L.n, nbk = nblk[tp], nbc = nbCoded[tp];
            static thread_local int q[2][32][MAXB];  // up to N/128 blocks (N <= 4096)

            catMark(rc, 0);
            // ---- temporal noise shaping parameters (long frames)
            if (P.tns && tp == 0) {
                for (int c = 0; c < nch; c++) {
                    const int on = rc.bit(bTns[c][prevTns[c]], enc ? tnsN[c] > 0 : 0);
                    if (on) {
                        const int nn = 1 + rc.sym(tnsOrd, enc ? tnsN[c] - 1 : 0);
                        for (int i = 0; i < nn; i++) tnsI[c][i] = rc.sym(tnsCf[std::min(i, 3)], enc ? tnsI[c][i] + 8 : 0) - 8;
                        tnsN[c] = nn;
                    }
                    else tnsN[c] = 0;
                    if (enc) { gTnsFr++; gTnsOn += on; gTnsTog += on != prevTns[c]; }
                    prevTns[c] = on;
                }
            }
            else { tnsN[0] = tnsN[1] = 0; prevTns[0] = prevTns[1] = 0; }

            catMark(rc, 1);
            // ---- merge flags (short/mid frames only)
            if (tp > 0 && nbk >= 2) {
                int maxLvl = 0; while ((1 << maxLvl) < nbk) maxLvl++;
                int prevBand = 0;
                for (int b = 0; b < nbc; b++) {
                    int fl = 0;
                    if (!L.hf[b]) {
                        const int lv = enc ? mflag[b] : 0;
                        fl = rc.bit(bMerge[(prevBand > 0) * 2 + (prevMslot[L.cslot[b]] > 0)], lv > 0);
                        if (fl) { int l = 1; while (l < maxLvl && rc.bit(bMergeUp[l][std::min(prevBand, 5)], lv > l)) l++; fl = l; }
                    }
                    mflag[b] = (uint8_t)fl;
                    prevBand = fl;
                }
            }
            else std::memset(mflag, 0, sizeof mflag);

            // ---- time splits (long frames)
            if (tp == 0 && P.tfOpus) {
                int any = 0;
                if (enc) for (int b = 0; b < nbc; b++) any |= smode[b] > 0;
                any = rc.bit(bSplitAny, any);
                int prev = 0;
                for (int b = 0; b < nbc; b++) {
                    const int w = L.start[b + 1] - L.start[b], mx = (L.hf[b] || w > 128) ? 0 : splitMax(w);
                    int l = 0;
                    if (any && mx) { l = rc.bit(bSplit[prev > 0], enc ? smode[b] > 0 : 0); if (l && mx > 1) l += rc.bit(bSplit[2], enc ? smode[b] > 1 : 0); }
                    smode[b] = (uint8_t)l; prev = l;
                }
            }
            else std::memset(smode, 0, sizeof smode);

            catMark(rc, 2);
            // ---- envelope
            for (int ch = 0; ch < nch; ch++)
                for (int blk = 0; blk < nbk; blk++) {
                    int newPc[SLOTS], newRes[SLOTS];
                    for (int i = 0; i < SLOTS; i++) newRes[i] = 0;
                    for (int i = 0; i < SLOTS; i++) newPc[i] = QMIN;
                    const float* x = spec[ch] + blk * n;
                    int rprev = 0;
                    for (int b = 0; b < nbc; b++) {
                        int a = L.start[b], w = L.start[b + 1] - a;
                        // short blocks and the BWE region use a coarser envelope step
                        if (!kdInit) { std::memset(prevKd, 255, sizeof prevKd); kdInit = true; }
                        static const int kEaThr[4] = { 0, 3, 6, 12 };
                        const int eCoarse = P.envAdapt && (int)prevKd[ch][L.cslot[b]] < kEaThr[P.envAdapt] ? 1 : 0;
                        static const int kEnvRank[4] = { 0, 2, 1, 3 };  // which bands get the coarser step: evenly spread
                        const int eres = P.eres + (tp > 1) + (L.hf[b] && P.hfDetail == 0) + eCoarse + (kEnvRank[b & 3] < P.envMix ? 1 : 0);
                        const int qsMin = QMIN >> eres, qsMax = QMAX >> eres;
                        int predQ = prevPc[ch][L.cslot[b]] + L.off[b];
                        int pred = ((predQ + ((1 << eres) >> 1)) >> eres) + rprev / 2;
                        pred = std::min(std::max(pred, qsMin), qsMax);
                        int qs = 0;
                        if (enc) {
                            float e2 = 0;
                            for (int i = 0; i < w; i++) e2 += x[a + i] * x[a + i];
                            float amp = std::sqrt(e2);
                            if (amp < 3e-5f) qs = qsMin;
                            else { float qf = 4.0f * std::log2(amp) / (float)(1 << eres); qs = (int)std::lrintf(qf); if (L.hf[b] && std::fabs(qf - (float)pred) < 1.0f) qs = pred; }
                            qs = std::min(std::max(qs, qsMin), qsMax);
                        }
                        int r;
                        {
                            // ---- adaptive prediction (values relative to the same band of the previous frame)
                            auto prevAt = [&](int bb) { return (bb >= 0 && bb < nbc) ? prevPc[ch][L.cslot[bb]] + L.off[bb] : -999; };
                            auto curAt = [&](int bb) { return (bb >= 0 && bb < b) ? q[ch][blk][bb] : -999; };
                            auto lowAt = [&](int bb) { return (ch && bb >= 0 && bb < nbc) ? q[0][blk][bb] : -999; };
                            auto rel = [](int v, int ref) { return (v <= -500 || ref <= -500) ? 0 : std::min(24, std::max(-24, v - ref)); };
                            const int P0m = prevAt(b - 1), P0p = prevAt(b + 1), P0p2 = prevAt(b + 2), C1 = curAt(b - 1), C2 = curAt(b - 2), O = lowAt(b), Op = lowAt(b + 1);
                            int x[12] = { rel(C1, P0m) * 32, rel(C2, predQ) * 32, rel(P0p, predQ) * 32, rel(P0m, predQ) * 32, rel(C1, predQ) * 32,
                                          (ch && !ms) ? rel(O, predQ) * 32 : 0, rel(P0p2, predQ) * 32, rprev * (1 << eres) * 32,
                                          predQ > -500 ? std::max(-40, std::min(40, predQ - 30)) * 32 : 0, rel(Op, O) * 32, 256, rel(C1, C2) * 32 };
                            int32_t* lw = envLms[tp > 0][b < 4 ? 0 : b < 10 ? 1 : b < 16 ? 2 : 3];
                            int64_t acc = 0, nx = 32768;
                            for (int i = 0; i < 12; i++) { acc += (int64_t)lw[i] * x[i]; nx += (int64_t)x[i] * x[i]; }
                            const int y8 = (int)std::min<int64_t>(1 << 16, std::max<int64_t>(-(1 << 16), acc >> 16)) * 8;
                            int mu = (predQ * 256 + y8) >> eres;
                            mu = std::min(90 * 256, std::max(-60 * 256, mu));
                            const int m = (mu + 128) >> 8, fr = mu - m * 256;
                            const int fb = fr < -77 ? 0 : fr < -26 ? 1 : fr < 26 ? 2 : fr < 77 ? 3 : 4;
                            const int ab = envAct < 128 ? 0 : envAct < 205 ? 1 : envAct < 307 ? 2 : envAct < 461 ? 3 : envAct < 768 ? 4 : 5;
                            auto q3 = [](int v) { return v < -6 ? 0 : v < -2 ? 1 : v < 2 ? 2 : v < 6 ? 3 : 4; };
                            const int tc = std::min(1, std::max(-1, prevRes[ch][L.cslot[b]])) + 1;
                            const int bm = b % 48;
                            const int cx[kEnvIn] = {
                                fb * 8 + ab,
                                (fb * 8 + std::min(eres, 7)) * 48 + bm,
                                (fb * 12 + std::min(11, std::max(0, rel(C1, P0m) / 2 + 6))) * 8 + ab,
                                (tc * 5 + std::min(4, std::max(0, rprev + 2))) * 20 + fb * 4 + eCoarse * 2 + (tp > 0),
                                (ch * 2 + ms) * 64 + ab * 8 + fb,
                                ((q3(rel(P0p, predQ)) * 5 + q3(rel(P0m, predQ))) * 5 + q3(rel(C1, predQ))) * 5 + fb,
                                ((q3(rel(C1, P0m)) * 5 + q3(rel(C2, predQ))) * 5 + q3(rprev * (1 << eres) * 2)) * 5 + fb,
                                (bm * 5 + fb) * 4 + (tp > 0) * 2 + ch,
                                ((std::min(15, std::max(0, (predQ + 20) / 6)) * 5 + fb) * 6 + ab) * 4 + std::min(eres, 3) };
                            auto code = [&](int node, int bit) {
                                Cnt* c[kEnvIn]; size_t base = 0;
                                for (int i = 0; i < kEnvIn; i++) { c[i] = &envC[(base + (size_t)cx[i]) * kEnvNodes + node]; base += (size_t)kEnvCtx[i]; }
                                int32_t* w[1] = { envW[node * 2 + (ab > 2)] };
                                return rc.mbit<kEnvIn, 1>(c, w, 5, bit);
                                };
                            int e = enc ? qs - m : 0;
                            if (code(0, e != 0)) {
                                const int neg = code(fr > 0 ? 1 : 2, e < 0);
                                const int mag = std::abs(e) - 1;
                                int k = 0;
                                while (k < 30 && code(3 + std::min(k, 8), mag > k)) k++;
                                if (k == 30) k = 30 + (int)rc.uni((u64)(enc ? mag - 30 : 0), 256);
                                e = neg ? -(k + 1) : k + 1;
                            }
                            else e = 0;
                            qs = std::min(std::max(m + e, qsMin), qsMax);
                            r = qs - pred;
                            // ---- predictor update
                            const int err = std::min(512, std::max(-512, (((qs * (1 << eres)) - predQ) * 256 - y8) / 8));
                            for (int i = 0; i < 12; i++) lw[i] = std::min(1 << 20, std::max(-(1 << 20), lw[i] + (int)((int64_t)1311 * err * x[i] / nx)));
                            envAct = (envAct * 218 + std::min(e < 0 ? -e : e, 64) * 256 * 38) >> 8;
                        }
                        catMark(rc, L.hf[b] ? 9 : 3);
                        rprev = r;
                        int qv = std::min(qs * (1 << eres), (int)QMAX);  // a valid stream never exceeds QMAX; a damaged one must not index past gainTab
                        q[ch][blk][b] = qv;
                        int pc = qv - L.off[b];
                        for (int i = L.slo[b]; i < L.shi[b]; i++) { newPc[i] = pc; newRes[i] = r; }
                    }
                    std::memcpy(prevPc[ch], newPc, sizeof(newPc)); std::memcpy(prevRes[ch], newRes, sizeof(newRes));
                }

            // A merged band's slots are frequency slots, so the last slot says little about the next frame:
            // predict from the average energy over the slots instead (integer-only => identical on both sides).
            if (tp > 0)
                for (int ch = 0; ch < nch; ch++)
                    for (int b = 0; b < nbc; b++) {
                        if (!mflag[b]) continue;
                        int qmax = QMIN;
                        for (int blk = 0; blk < nbk; blk++) qmax = std::max(qmax, q[ch][blk][b]);
                        int pc = QMIN - L.off[b];
                        if (qmax > QMIN) {
                            u64 S = 0;
                            for (int blk = 0; blk < nbk; blk++) {
                                int qv = q[ch][blk][b];
                                if (qv <= QMIN) continue;
                                int d = qmax - qv;
                                if ((d >> 1) < 40) S += ((d & 1) ? 759250125ull : (1ull << 30)) >> (d >> 1);  // 2^(-d/2) in Q30
                            }
                            int x = (log2q3(S) - 240 - log2q3(nbk)) + 2;
                            int qa = qmax + (x >= 0 ? x / 4 : -((-x + 3) / 4));
                            pc = std::min(std::max(qa, QMIN), QMAX) - L.off[b];
                        }
                        for (int i = L.slo[b]; i < L.shi[b]; i++) prevPc[ch][i] = pc;
                    }

            catMark(rc, 3);
            // ---- treble temporal envelope (long frames): gain = actual treble power / the power the decoder
            // would produce anyway from the band energies of the two overlapping frames. Relative to that
            // smooth model there is no per-region renormalisation, so decays stay continuous across frames.
            {
                const double binHzL = P.sr * 0.5 / n;
                double ehf = -1;
                if (tp == 0) {
                    ehf = 0;
                    for (int ch = 0; ch < nch; ch++)
                        for (int b = 0; b < nbc; b++)
                            if (L.start[b] * binHzL >= kTesHz && q[ch][0][b] > QMIN) { float g = gainTab[q[ch][0][b] - QMIN]; ehf += (double)g * g; }
                }
                int tes = 0;
                if (tp == 0) {
                    if (enc) {
                        tesFlag = 0;
                        if (tesHaveA && frameIdx >= 1 && curTypePrev == 0 && ehfPrev >= 0) {
                            int big = 0;
                            for (int k = 0; k < tesN; k++) {
                                double sl = std::sin(kPi / 2 * std::pow(std::sin(kPi * ((k + 0.5) * 128 + 0.5) / (2.0 * N)), 2)), w2 = sl * sl;
                                double R = (w2 * ehf + (1 - w2) * ehfPrev) / N, A = tesA[k];
                                int qk = (R < 1e-13 || A < 1e-13) ? 0 : (int)std::lrint(std::log2(A / R));
                                tesQ[k] = std::min(10, std::max(-10, qk));
                                big |= std::abs(tesQ[k]) >= 2;
                            }
                            tesFlag = big;
                        }
                    }
                    tes = rc.bit(bTES[prevTes], enc ? tesFlag : 0);
                    if (tes) {
                        int pq = 0;
                        for (int k = 0; k < tesN; k++) {
                            int ctx = pq < 0 ? 0 : (pq == 0 ? 1 : 2);
                            int sv = rc.sym(tesM[ctx], enc ? tesQ[k] + 10 : 0);
                            tesQ[k] = sv - 10; pq = tesQ[k];
                        }
                    }
                }
                prevTes = tes; tesFlag = tes; ehfPrev = ehf;
            }
            catMark(rc, 4);
            // ---- allocation from decoded envelope and remaining budget
            vector<AB> ab;
            ab.reserve(nch * nbk * nbc);
            for (int ch = 0; ch < nch; ch++)
                for (int blk = 0; blk < nbk; blk++)
                    for (int b = 0; b < nbc; b++) {
                        int w = L.start[b + 1] - L.start[b], qv = q[ch][blk][b];
                        ab.push_back({ w, qv - L.off[b] - L.tilt[b] - ((ch == 1 && nch == 2 && ms) ? kPsBias[P.psBias & 7] : 0), qv <= QMIN || L.hf[b] != 0, floorWeight((L.start[b] + 0.5 * w) * (P.sr * 0.5 / n)) });
                        ab.back().chn = ch; ab.back().lv = qv;
                        { const double f = (L.start[b] + 0.5 * w) * (P.sr * 0.5 / n); ab.back().bark = (int)(100.0 * (26.81 * f / (1960.0 + f) - 0.53) + 100.5); }  // Traunmueller, in 1/100 Bark (+1); plain arithmetic, so identical everywhere
                        {
                            const double hzc = (L.start[b] + 0.5 * w) * (P.sr * 0.5 / n); { static const int kTo[4] = { 4000, 5000, 6000, 8000 }; ab.back().top = P.minDen && P.minDenTo && hzc > kTo[P.minDenTo - 1]; } ab.back().fm = P.midFloor > 0 && hzc >= 300.0 && hzc <= (midFloorEdge(P.midFloorHi));
                            if (P.bandPrio) ab.back().x += hzc < 300.0 ? 2 * P.bandPrio : hzc < 2000.0 ? 3 * P.bandPrio : hzc < 5000.0 ? P.bandPrio : 0;
                            if (P.presence && hzc >= 2000.0 && hzc < 6000.0) ab.back().x += P.presence == 1 ? 2 : P.presence == 2 ? 4 : 8;
                        }  // bass +2, mids +3, presence +1, treble 0 (x1.5 dB per step and strength)
                    }
            if (P.qboost) {
                i64 sw = 0, sx = 0;
                for (const auto& e : ab) if (!e.sil) { sw += e.w; sx += (i64)e.w * e.x; }
                if (sw > 0) {
                    const int ref = (int)(sx / sw), qb = P.qboost == 3 ? 8 : P.qboost * 2;
                    for (auto& e : ab) if (!e.sil && e.x < ref) e.x += ((ref - e.x) * qb) >> 3;
                }
            }
            if (P.mask) {
                // Masking: quantisation noise hides under loud parts of the spectrum. A spread level S (each band's level leaking into its neighbours, 10 dB per Bark
                // upwards, 20 downwards) stands for the masking curve. Loud regions (high S) accept more noise and give up bits to quieter, exposed ones (alpha);
                // a band far under its S is half hidden and gets less still (beta). Integer arithmetic on the decoded levels only, so nothing extra is sent.
                static const int alpha[4] = { 0, 4, 8, 12 }, beta[4] = { 0, 4, 8, 12 };  // in 1/32
                vector<int> sp(ab.size(), 0);
                i64 sw = 0, ss = 0;
                for (size_t g = 0; g + nbc <= ab.size(); g += nbc)  // maskers: the bands of the same channel and block
                    for (int i = 0; i < nbc; i++) {
                        int v = ab[g + i].lv * 150;
                        for (int j = 0; j < nbc; j++) {
                            const int dz = ab[g + i].bark - ab[g + j].bark;
                            v = std::max(v, ab[g + j].lv * 150 - (dz > 0 ? 10 * dz : -20 * dz));
                        }
                        sp[g + i] = v;
                        if (!ab[g + i].sil) { sw += ab[g + i].w; ss += (i64)ab[g + i].w * v; }
                    }
                if (sw > 0) {
                    const int mean = (int)(ss / sw);
                    for (size_t i = 0; i < ab.size(); i++) if (!ab[i].sil) {
                        const int d = alpha[P.mask] * std::max(-1200, std::min(1200, sp[i] - mean)) + beta[P.mask] * (sp[i] - ab[i].lv * 150);  // 1/32 of 1/100 dB
                        ab[i].x -= (d >= 0 ? d + 2400 : d - 2400) / 4800;  // to 1.5 dB steps
                    }
                }
            }
            if (P.hfSteady) {
                // A quiet high band gets few bits under level-following allocation, so its pulses come and go from frame to frame. Like CELT, depend less on level
                // up there: bands above 4 kHz that are below the frame's mean level are moved towards it (lift only; bits still follow level below 4 kHz).
                // Both channels of a band move by the same amount, so the Side keeps its distance below the Mid. Integer arithmetic on decoded levels only.
                const int nblk2 = nbk * nbc;
                vector<int> lvl(nblk2, -1000000);
                for (size_t i = 0; i < ab.size(); i++) if (!ab[i].sil && ab[i].w <= PVQ_MAXN) lvl[i % nblk2] = std::max(lvl[i % nblk2], ab[i].x);
                i64 sw = 0, sm = 0; int top = -1000000;
                for (int i = 0; i < nblk2; i++) if (lvl[i] > -1000000) { const int w = ab[i].w; sw += w; sm += (i64)w * lvl[i]; top = std::max(top, lvl[i]); }
                if (sw > 0) {
                    const int m = (int)(sm / sw);
                    for (size_t i = 0; i < ab.size(); i++) {
                        const int b = (int)(i % nbc), l = lvl[i % nblk2];
                        const int f = (int)((i64)(L.start[b] + L.start[b + 1]) * P.sr / (4 * n));  // band centre, Hz
                        if (ab[i].sil || ab[i].w > PVQ_MAXN || f < 4000 || l >= m || l < top - 48) continue;  // 72 dB below the loudest band: left alone
                        ab[i].x += (m - l) * P.hfSteady / 4;
                    }
                }
            }
            if (P.floorQ3 > 0) {
                int xmax = -1000000;
                for (auto& e : ab) if (!e.sil) xmax = std::max(xmax, e.x);
                for (auto& e : ab) e.fl = (!e.sil && e.w <= PVQ_MAXN && e.x >= xmax - 64) ? e.fl : 0;
            }
            i64 target = ((i64)(frameIdx + 1) * P.bitrate * N / P.sr) * 8;
            i64 avgQ3 = ((i64)P.bitrate * N / P.sr) * 8;
            i64 avail = std::min(target - rc.tellQ3(), avgQ3 * 3);
            if (P.vbrMode == 0) avail = std::min(avail, avgQ3);
            else if (P.vbrMode == 2) {
                static const int kLvl[16] = { 91, 108, 128, 152, 181, 215, 256, 304, 362, 430, 512, 609, 724, 861, 1024, 1218 };  // 256 * 2^((l-6)/4)
                int lvl = 6;
                if (enc && vbrRefD < 1e8) {
                    const double need = (double)needAt(ab, (int)vbrRefD) + 1.0;
                    if (vbrNeedAvg <= 0) vbrNeedAvg = need;
                    const double ratio = std::min(5.0, std::max(0.2, need / vbrNeedAvg));
                    vbrNeedAvg = 0.97 * vbrNeedAvg + 0.03 * need;
                    const double used = ((double)rc.tellQ3() - (double)frameIdx * (double)avgQ3) / (8.0 * (double)avgQ3);  // frames ahead of the average
                    static const double kTb[4] = { 1.0, 1.25, 1.5, 2.0 };
                    const double m = std::pow(ratio, 0.05 * P.vbrInt) * std::exp(-used) * (tp != 0 ? kTb[P.vbrTb & 3] : 1.0);
                    lvl = std::min(tp != 0 ? 14 : 12, std::max(4, (int)std::lround(6 + 4 * std::log2(m))));
                }
                lvl = rc.sym(vbrM[prevLvl], lvl); prevLvl = lvl;
                vbrTarget += avgQ3 * kLvl[lvl] / 256;
                avail = std::min(vbrTarget - rc.tellQ3(), avgQ3 * 5);
            }
            catMark(rc, 6);
            vector<int> K;
            slopeEff = tp != 0 ? P.slope16 * 7 / 4 : P.slope16;  // switched frames: steeper, bits go to the loud bands
            allocate(ab, K, avail);
            if (P.envAdapt) {
                if (!kdInit) { std::memset(prevKd, 255, sizeof prevKd); kdInit = true; }
                size_t ix = 0; int mx[2][MAXB] = {};
                for (int ch = 0; ch < nch; ch++)
                    for (int blk = 0; blk < nbk; blk++)
                        for (int b = 0; b < nbc; b++, ix++) mx[ch][b] = std::max(mx[ch][b], (int)std::min<i64>(255, (i64)K[ix] * 16 / (L.start[b + 1] - L.start[b])));
                for (int ch = 0; ch < nch; ch++)
                    for (int b = 0; b < nbc; b++)
                        for (int i = L.slo[b]; i < L.shi[b]; i++) prevKd[ch][i] = (uint8_t)mx[ch][b];
            }
            vbrRefD = vbrRefD > 1e8 ? lastD : 0.9 * vbrRefD + 0.1 * lastD;

            // ---- shapes
            // bandwidth extension geometry: first hf band, crossover bin, first source bin
            int sbrFirst = nbc, sbrCb = 0, sbrLo = 0;
            if (P.sbr && tp == 0) {
                for (int b = 0; b < nbc; b++) if (L.hf[b]) { sbrFirst = b; break; }
                if (sbrFirst < nbc) {
                    const double bh = P.sr * 0.5 / n;
                    sbrCb = L.start[sbrFirst];
                    sbrLo = std::max(4, (int)((P.sbrSrc + 1) * 1000.0 / bh));
                    sbrLo = std::min(sbrLo, sbrCb - 16);
                    if (sbrLo < 4) sbrFirst = nbc;  // not enough source below the crossover
                }
            }
            for (int c = 0; c < 2; c++) { std::memcpy(p2R[c], prevR[c], 4096); std::memcpy(prevR[c], curR[c], 4096); std::memset(curR[c], 255, 4096); }
            size_t idx = 0;
            for (int ch = 0; ch < nch; ch++)
                for (int blk = 0; blk < nbk; blk++) {
                    float* x = spec[ch] + blk * n;
                    int foldHi = 0, foldPtr = 0; const int foldLo = (int)(700.0 / (P.sr * 0.5 / n)); bool sbrReady = false;
                    if (!enc) std::memset(x, 0, n * sizeof(float));
                    for (int b = 0; b < nbc; b++, idx++) {
                        int a = L.start[b], w = L.start[b + 1] - a, k = K[idx], qv = q[ch][blk][b];
                        if (qv <= QMIN) continue;
                        if (k > 0) foldHi = a + w;
                        float g = gainTab[std::min(qv, (int)QMAX) - QMIN];
                        // bandwidth extension: whitened copy-up of the decoded low band into this noise-only band
                        int sbrMi = 0; float sbrV[128];
                        const bool sbrBand = sbrFirst < nbc && b >= sbrFirst && L.hf[b] && k == 0 && w <= 128;
                        if (sbrBand) {
                            if (!sbrReady) {  // whitened source, once per channel and block
                                for (int bb = 0; bb < sbrFirst; bb++) {
                                    const int a2 = L.start[bb], w2 = L.start[bb + 1] - a2, q2 = q[ch][blk][bb];
                                    const float e = q2 > QMIN ? gainTab[std::min(q2, (int)QMAX) - QMIN] / std::sqrt((float)w2) : 0.f;
                                    for (int i = a2; i < a2 + w2; i++) { sbrEnv[i] = e; sbrSrcBuf[i] = x[i] + (enc ? 0.f : nspec[ch][i]); }
                                }
                                sbrReady = true;
                            }
                            const int Wsrc = sbrCb - sbrLo;
                            for (int i = 0; i < w; i++) {
                                int s = sbrLo + (a + i - sbrCb) % Wsrc;
                                if (P.sbr == 3) {  // harmonic transposition: bin j takes the source at j/T, T = 2..4 (ceil(j / crossover)), so source harmonics land on their multiples
                                    const int j = a + i, T = std::min(4, std::max(1, (j + sbrCb - 1) / sbrCb));
                                    if (T > 1) { s = (int)((j + 0.5) / T); if (s < sbrLo) s = sbrLo + (sbrLo - s) % Wsrc; if (s >= sbrCb) s = sbrCb - 1; }
                                }
                                sbrV[i] = sbrEnv[s] > 1e-9f ? sbrSrcBuf[s] / sbrEnv[s] : 0.f;
                            }
                            if (P.sbr == 1) sbrMi = 2;
                            else {
                                const int prevMi = sbrSlot[ch][L.cslot[b]];
                                int want = prevMi;
                                if (enc) {
                                    float sco = sbrScore(x + a, w, sbrV);
                                    if (P.sbr == 3) {  // transposed patches: score by how well the patch's magnitude pattern matches the original band (correlation), not by tonality alone
                                        float ma = 0, mv = 0, sxy = 0, sxx = 0, syy = 0;
                                        for (int i = 0; i < w; i++) { ma += std::fabs(x[a + i]); mv += std::fabs(sbrV[i]); }
                                        ma /= w; mv /= w;
                                        for (int i = 0; i < w; i++) { const float dx = std::fabs(x[a + i]) - ma, dy = std::fabs(sbrV[i]) - mv; sxy += dx * dy; sxx += dx * dx; syy += dy * dy; }
                                        const float r = (sxx > 1e-20f && syy > 1e-20f) ? sxy / std::sqrt(sxx * syy) : 0.f;
                                        sco = r < 0.30f ? 0.f : r < 0.50f ? 1.f : r < 0.70f ? 2.f : 3.f;
                                    }
                                    want = std::fabs(sco - (float)prevMi) < 0.8f ? prevMi : std::min(3, std::max(0, (int)std::lrintf(sco)));  // hysteresis
                                }
                                catMark(rc, 7); sbrMi = rc.sym(sbrM[ch][prevMi], want); catMark(rc, 8);
                                for (int i = L.slo[b]; i < L.shi[b]; i++) sbrSlot[ch][i] = (uint8_t)sbrMi;
                            }
                        }
                        float u[128];  // widest band: 128 bins (BWE region); PVQ bands are <= 32
                        if (k > 0) {
                            int y[PVQ_MAXN];
                            if (enc) {
                                float e2 = 0;
                                for (int i = 0; i < w; i++) e2 += x[a + i] * x[a + i];
                                if (e2 < 1e-30f) { for (int i = 0; i < w; i++) u[i] = 0; u[0] = 1; }
                                else { float inv = 1.0f / std::sqrt(e2); for (int i = 0; i < w; i++) u[i] = x[a + i] * inv; }
                                spreadRot(u, w, k, +1);
                                if (P.rdoq < 0) pvqSearchCelt(u, w, k, y);
                                else pvqSearch(u, w, k, y);
                                if (P.rdoq > 0) rdoRefine(u, w, k, y, ch, (nbk == 1 && tp == 0) ? a : -1);
                            }
                            codePulses(rc, y, w, k, enc, ch, (nbk == 1 && tp == 0) ? a : -1);
                            if (!enc) {
                                float ss = 0;
                                for (int i = 0; i < w; i++) ss += (float)y[i] * y[i];
                                float inv = ss > 0 ? 1.0f / std::sqrt(ss) : 0.f;
                                for (int i = 0; i < w; i++) u[i] = y[i] * inv;
                                spreadRot(u, w, k, -1);
                                if (P.pnMix && noiseOn(a, w, n, L.hf[b])) {
                                    static const float rt[11] = { 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 }, bt[11] = { 0, .29f, .43f, .55f, .66f, .77f, .84f, .91f, .95f, .98f, .99f };
                                    const float r16 = std::min(32.0f, 16.0f * k / w);
                                    int si = 0; while (si < 9 && r16 > rt[si + 1]) si++;
                                    const float beta = bt[si] + (bt[si + 1] - bt[si]) * (r16 - rt[si]) / (rt[si + 1] - rt[si]);
                                    const float rho = (1.0f - beta) * (P.pnMix == 2 ? 0.5f : 1.0f);
                                    if (rho > 0.01f) {
                                        float nzv[PVQ_MAXN], nsum = 0;
                                        for (int i = 0; i < w; i++) { seed = seed * 1664525u + 1013904223u; nzv[i] = (int32_t)seed * (1.0f / 2147483648.0f); nsum += nzv[i] * nzv[i]; }
                                        const float ps = std::sqrt(1.0f - rho), ns = std::sqrt(rho / std::max(nsum, 1e-12f));
                                        for (int i = 0; i < w; i++) u[i] = u[i] * ps + nzv[i] * ns;
                                    }
                                }
                                for (int i = 0; i < w; i++) x[a + i] = u[i] * g;
                            }
                        }
                        else if (!enc) {  // noise fill at the transmitted energy
                            float ss = 0;
                            for (int i = 0; i < w; i++) { seed = seed * 1664525u + 1013904223u; u[i] = (int32_t)seed * (1.0f / 2147483648.0f); ss += u[i] * u[i]; }
                            if (P.fold && tp == 0 && foldHi - foldLo >= 16 && w <= 128 && !(sbrBand && sbrMi > 0)) {
                                const int span = foldHi - foldLo;
                                float sv[128], se = 0, s4 = 0;
                                for (int i = 0; i < w; i++) { sv[i] = x[foldLo + (foldPtr + i) % span]; se += sv[i] * sv[i]; s4 += sv[i] * sv[i] * sv[i] * sv[i]; }
                                foldPtr = (foldPtr + w) % span;
                                if (se > 1e-20f) {
                                    const float kurt = s4 * w / (se * se);
                                    const float f = P.fold == 2 ? 0.8f : 0.85f * std::min(1.0f, std::max(0.0f, (kurt - 3.0f) / 6.0f));
                                    const float ca = std::sqrt(f / se), cb = std::sqrt((1.0f - f) / std::max(ss, 1e-12f));
                                    ss = 0;
                                    for (int i = 0; i < w; i++) { u[i] = sv[i] * ca + u[i] * cb; ss += u[i] * u[i]; }
                                }
                            }
                            if (w >= 4 && !(tp > 0 && mflag[b]) && !smode[b]) {  // noise follows the slope of the neighbouring bands
                                const float l0 = qv * 0.25f - 0.5f * std::log2((float)w), c0 = a + 0.5f * w;
                                float lp = l0 - 3.0f, cp = c0 - w, ln = l0 - 3.0f, cn = c0 + w;
                                if (b > 0) { const int wp = a - L.start[b - 1]; cp = L.start[b - 1] + 0.5f * wp; if (q[ch][blk][b - 1] > QMIN) lp = q[ch][blk][b - 1] * 0.25f - 0.5f * std::log2((float)wp); }
                                if (b + 1 < nbc) { const int wn = L.start[b + 2] - L.start[b + 1]; cn = L.start[b + 1] + 0.5f * wn; if (q[ch][blk][b + 1] > QMIN) ln = q[ch][blk][b + 1] * 0.25f - 0.5f * std::log2((float)wn); }
                                ss = 0;
                                for (int i = 0; i < w; i++) {
                                    const float pos = a + i + 0.5f;
                                    float l = pos < c0 ? (lp - l0) * (c0 - pos) / (c0 - cp) : (ln - l0) * (pos - c0) / (cn - c0);
                                    l = std::min(3.0f, std::max(-3.0f, l * 0.5f));
                                    u[i] *= std::pow(2.0f, l); ss += u[i] * u[i];
                                }
                            }
                            if (sbrBand && sbrMi > 0) {  // blend the whitened patch into the noise; the renormalisation below restores the transmitted energy
                                float vs = 0;
                                for (int i = 0; i < w; i++) vs += sbrV[i] * sbrV[i];
                                if (vs > 1e-12f) {
                                    const float m = kSbrMix[sbrMi], ca = std::sqrt(m / vs), cb2 = std::sqrt((1.0f - m) / std::max(ss, 1e-12f));
                                    ss = 0;
                                    for (int i = 0; i < w; i++) { u[i] = sbrV[i] * ca + u[i] * cb2; ss += u[i] * u[i]; }
                                }
                            }
                            float sc = g / std::sqrt(std::max(ss, 1e-12f));
                            const bool inTns = tnsN[ch] > 0 && a >= tnsLo && a < tnsHi;
                            float* dst = (tp == 0 && ((a * (P.sr * 0.5 / n) >= kTesHz && (gTnsNoise || !inTns)) || (gTnsNoise >= 2 && inTns))) ? nspec[ch] + a : x + a;
                            if (noiseOn(a, w, n, L.hf[b])) for (int i = 0; i < w; i++) dst[i] = u[i] * sc;
                        }
                    }
                }
            if (!enc && tp == 0)
                for (int ch = 0; ch < nch; ch++)
                    for (int b = 0; b < nbc; b++)
                        if (smode[b]) { const int a = L.start[b], w = L.start[b + 1] - a; haarBand(spec[ch] + a, w, smode[b], true); haarBand(nspec[ch] + a, w, smode[b], true); }
            if (!enc && tp == 0)
                for (int ch = 0; ch < nch; ch++)
                    if (tnsN[ch] > 0) {
                        float cf[10]; tnsCoefs(tnsI[ch], tnsN[ch], cf);
                        float* xs = spec[ch];
                        for (int k = tnsLo; k < tnsHi; k++) {
                            float acc = xs[k];
                            for (int i = 1; i <= tnsN[ch] && k - i >= tnsLo; i++) acc -= cf[i] * xs[k - i];
                            xs[k] = acc;
                        }
                    }
            if (!enc && tp > 0)
                for (int ch = 0; ch < nch; ch++)
                    for (int b = 0; b < nbc; b++)
                        if (mflag[b]) mergeBand(spec[ch], n, nbk, L.start[b], L.start[b + 1] - L.start[b], 1 << mflag[b]);
            {
                uint8_t nm[SLOTS] = {};
                if (tp > 0) for (int b = 0; b < nbc; b++) for (int i = L.slo[b]; i < L.shi[b]; i++) nm[i] = mflag[b];
                std::memcpy(prevMslot, nm, sizeof nm);
            }
            catMark(rc, 7);
            curTypePrev = tp;
            curType = nextType;
            frameIdx++;
        }
    };

    // ============================================================ stream (header + frames)
    void put32(vector<uint8_t>& v, u32 x) { for (int i = 0; i < 4; i++) v.push_back((uint8_t)(x >> (8 * i))); }
    u32 get32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((u32)p[3] << 24); }

    const int HDR = 41;

    // Frame type per frame: 0 long, 1 = N/256 x 256 (moderate attack), 2 = N/128 x 128 (sharp attack).
    // Full-band energy jumps (kicks, snares, note onsets) always switch blocks. Treble-only events (hi-hats)
    // switch blocks only when `trebleSwitch` is set, i.e. at rates where treble is pulse-coded: there the
    // quantisation noise of a long block would smear the attack. At low rates treble is noise-filled and the
    // treble temporal envelope handles it; switching the whole spectrum would only make sustained mid-range
    // notes briefly lose frequency resolution (audible as short drops).
    static int gTransDet = 0, gTransDetSens = 100, gTfOpus = 0;  // Params::transDet and the user's sensitivity, set by the encode entry points (they apply to every core stream, the MDCT + BWE one included)
    // Opus CELT's transient_analysis (celt_encoder.c, float build): high-pass, forward and backward masking followers, then the frame energy over the harmonic mean of the masked envelope
    static double opusMaskMetric(const float* x, int len) {
        static const unsigned char inv[128] = {
            255,255,156,110,86,70,59,51,45,40,37,33,31,28,26,25, 23,22,21,20,19,18,17,16,16,15,15,14,13,13,12,12, 12,12,11,11,11,10,10,10,9,9,9,9,9,9,8,8, 8,8,8,7,7,7,7,7,7,6,6,6,6,6,6,6,
            6,6,6,6,6,6,6,6,6,5,5,5,5,5,5,5, 5,5,5,5,5,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,2 };
        const int len2 = len / 2;
        vector<float> t((size_t)len);
        float m0 = 0, m1 = 0;
        for (int i = 0; i < len; i++) {
            const float in = x[i] - (i ? 0.85f * x[i - 1] : 0.f);  // CELT analyses its pre-emphasised input
            const float y = m0 + in, m00 = m0;
            m0 = m0 - in + 0.5f * m1; m1 = in - m00; t[(size_t)i] = y;
        }
        for (int i = 0; i < 12 && i < len; i++) t[(size_t)i] = 0;
        double mean = 0; float mem = 0, maxE = 0;
        for (int i = 0; i < len2; i++) { const float x2 = t[(size_t)(2 * i)] * t[(size_t)(2 * i)] + t[(size_t)(2 * i + 1)] * t[(size_t)(2 * i + 1)]; mean += x2; mem = x2 + (1.f - 0.0625f) * mem; t[(size_t)i] = 0.0625f * mem; }
        if (mean / len < 1e-8) return 0;  // silence
        mem = 0;
        for (int i = len2 - 1; i >= 0; i--) { mem = t[(size_t)i] + 0.875f * mem; t[(size_t)i] = 0.125f * mem; maxE = std::max(maxE, t[(size_t)i]); }
        const double fe = std::sqrt(mean * maxE * 0.5 * len2), norm = len2 / (1e-15 + fe);
        long unmask = 0;
        for (int i = 12; i < len2 - 5; i += 4) unmask += inv[std::max(0, std::min(127, (int)std::floor(64.0 * norm * (t[(size_t)i] + 1e-15))))];
        return len2 > 17 ? 64.0 * unmask * 4 / (6.0 * (len2 - 17)) : 0;
    }
    static vector<char> opusTransients(const vector<vector<float>>& pad, int N, int F) {
        const int sens = gTransDetSens % 10000, maxType = 3 - std::min(2, std::max(0, gTransDetSens / 10000));
        vector<char> type((size_t)F, 0);
        if (sens <= 0) return type;
        const double thr = 200.0 * 100.0 / std::max(10, sens);  // CELT's own threshold is 200
        const int ov = N / 16;
        for (int f = 1; f < F; f++) {
            const long a = (long)f * N + N / 2 - ov;
            double mm = 0;
            for (const vector<float>& c : pad) { const long len = std::min<long>(N + 2 * ov, (long)c.size() - a) & ~1L; if (a >= 0 && len >= 64) mm = std::max(mm, opusMaskMetric(c.data() + a, (int)len)); }
            if (mm > thr) type[(size_t)f] = (char)maxType;
        }
        return type;
    }
    vector<char> detectTransients(const vector<vector<float>>& pad, int N, int F, int sens, bool trebleSwitch) {
        if (gTransDet) return opusTransients(pad, N, F);
        const int maxType = 3 - std::min(2, std::max(0, sens / 10000)); sens %= 10000;  // sens = % + 10000 * (0 / 1 / 2): split into at most 8 / 4 / 2 short blocks
        if (sens <= 0) return vector<char>((size_t)F, 0);  // sensitivity 0: block switching disabled, every frame is long
        const int M = 128, nsub = N / M, nch = (int)pad.size(), nb = F * nsub;
        vector<double> e[3];
        for (auto& v : e) v.assign(nb, 0.0);
        for (int j = 0; j < nb; j++) {
            int st = N / 2 + j * M;  // own region of the sub-block (frame f = j / nsub: fN + N/2 + k*M)
            double s0 = 0, s1 = 0, s2 = 0;
            for (int i = 0; i < M; i++) {
                double x0 = 0, x1 = 0, x2 = 0;
                for (int c = 0; c < nch; c++) { x0 += pad[c][st + i]; x1 += pad[c][st + i - 1]; x2 += pad[c][st + i - 2]; }
                x0 /= nch; x1 /= nch; x2 /= nch;
                double d1 = x0 - x1, d2 = x0 - 2 * x1 + x2;
                s0 += x0 * x0; s1 += d1 * d1; s2 += d2 * d2;
            }
            e[0][j] = s0; e[1][j] = s1; e[2][j] = s2;
        }
        const double sc = 100.0 / std::max(10, sens), thr[3] = { 6.0 * sc, 8.0 * sc, 5.0 * sc }, flo[3] = { 2e-5, 2e-5, 1e-5 };
        const int nm = trebleSwitch ? 3 : 1;
        vector<char> type(F, 0);
        for (int f = 1; f < F; f++)
            for (int k = 0; k < nsub; k++) {
                int j = f * nsub + k;
                double A = 0;
                for (int m = 0; m < nm; m++) {
                    double avg = 0; int cnt = 0;
                    for (int t = 1; t <= 6 && j - t >= 0; t++) { avg += e[m][j - t]; cnt++; }
                    avg = cnt ? avg / cnt : 0;
                    if (e[m][j] > flo[m] * M) A = std::max(A, e[m][j] / (thr[m] * avg + 1e-12 + flo[m] * M * 0.2));
                }
                char t = A >= 3.0 ? 3 : (A >= 1.8 ? 2 : (A >= 1.0 ? (N >= 1024 ? 1 : 2) : 0));
                if (t > maxType) t = (char)maxType;
                if (!t) continue;
                type[f] = std::max(type[f], t);
                // The first/last sub-block lies in the overlap zone shared with the neighbouring frame's
                // window: that frame must switch too or its long window smears the attack backwards/forwards.
                if (k == 0) type[f - 1] = std::max(type[f - 1], t);
                if (k == nsub - 1 && f + 1 < F) type[f + 1] = std::max(type[f + 1], t);
            }
        return type;
    }

    vector<uint8_t> encodeStream(const vector<vector<float>>& pcmIn, Params p) {
        if (gTfOpus) p.tfOpus = 1;
        const vector<vector<float>>& pcm = pcmIn;
        p.nch = (int)pcm.size();
        p.log2N = std::min(13, std::max(8, p.log2N));
        if (p.bwHz <= 0) p.bwHz = p.sbr ? autoSbrCut(p) : autoBw(p);
        p.bwHz = std::min(p.bwHz, p.sr / 2);
        Core core(p);
        const int N = core.N, nch = p.nch;
        size_t len = pcm[0].size();
        int F = (int)((len + N - 1) / N) + 1;
        vector<vector<float>> pad(nch, vector<float>((size_t)(F + 1) * N + 8, 0.f));
        for (int c = 0; c < nch; c++) for (size_t i = 0; i < len && i < pcm[c].size(); i++) pad[c][N + i] = pcm[c][i];
        EncStats stats; catReset(0);
        vector<PitchParams> pfp(F);
        if (p.pitch) {
            const int Tmin = std::max(16, p.sr / 500);
            const int TminS = std::min(Tmin + 100, std::max(Tmin, p.sr / std::max(100, p.pitchMaxHz)));  // search start (>= Tmin); lag indices stay relative to Tmin
            vector<float> mono(pad[0].size(), 0.f);
            for (int c = 0; c < nch; c++) for (size_t i = 0; i < mono.size(); i++) mono[i] += pad[c][i] / nch;
            for (int j = 1; j < F; j++) pfp[j] = estimatePitch(mono.data(), (size_t)j * N, N, TminS, 256 - (TminS - Tmin));
            if (gPitchDbg) { int on = 0, low = 0; vector<int> lg; for (int j = 1; j < F; j++) if (pfp[j].on) { on++; lg.push_back(pfp[j].lag); if (pfp[j].lag < Tmin + 8) low++; } double ms = 0; for (int l : lg) ms += 1000.0 * l / p.sr; std::fprintf(stderr, "core pitch filter (sr %d): on in %d/%d frames (%.0f%%), lag within 8 samples of the minimum (%.1f ms) in %d of them, mean lag %.1f ms\n", p.sr, on, F - 1, 100.0 * on / std::max(1, F - 1), 1000.0 * Tmin / p.sr, low, lg.empty() ? 0.0 : ms / lg.size()); }
            for (int c = 0; c < nch; c++) pitchFilter(pad[c], pfp, N, false);  // everything downstream sees the pre-filtered signal
        }
        vector<char> isShort = detectTransients(pad, N, F, p.transSens, (double)p.bitrate / nch >= 12000);
        isShort[0] = 0;

        // treble (>= ~4 kHz) power envelope for TES, per channel: zero-phase 4th-order Butterworth high-pass
        // (two biquads run forward and backward; ~10x cheaper than a long FIR and independent of vector checks)
        vector<vector<float>> hp(nch, vector<float>(pad[0].size(), 0.f));
        if (Core::kTesHz < 0.95 * p.sr / 2)
            for (int c = 0; c < nch; c++) butter4ZeroPhase(pad[c].data(), hp[c].data(), pad[c].size(), Core::kTesHz, p.sr, true);

        vector<uint8_t> out;
        out.push_back('N'); out.push_back('E'); out.push_back('C'); out.push_back('1');
        out.push_back((uint8_t)nch); out.push_back((uint8_t)p.log2N); out.push_back((uint8_t)(p.eres | (p.envMix << 3) | (p.mfShare << 5) | ((p.mask & 1) << 7))); out.push_back((uint8_t)((p.pitch ? 1 : 0) | ((p.tilt & 31) << 3)));
        put32(out, p.sr); put32(out, p.origSr ? p.origSr : p.sr); put32(out, p.bitrate); put32(out, (u32)len);
        out.push_back((uint8_t)(p.bwHz & 255)); out.push_back((uint8_t)(p.bwHz >> 8)); out.push_back((uint8_t)p.pulse100); out.push_back((uint8_t)((p.tns ? 4 : 0) | ((p.vbrMode == 1 ? 0 : p.vbrMode == 0 ? 1 : 2) << 5) | ((p.mask & 2) << 3))); out.push_back((uint8_t)(p.psBias << 5)); out.push_back((uint8_t)p.hfSteady); out.push_back((uint8_t)p.minDenTo); /* 28: side channel allocation; 29: steady high bands; 30: upper limit of the minimum pulse density */ out.push_back((uint8_t)p.floorQ3); out.push_back((uint8_t)(p.pnMix | (p.sbr << 4) | (p.sbrSrc << 6))); out.push_back((uint8_t)((p.floorFrac16 & 31) | ((p.midFloorHi & 4) << 5))); out.push_back((uint8_t)(p.floorHz100)); out.push_back((uint8_t)p.capQ3); out.push_back((uint8_t)(p.fold | (p.qboost << 4) | (p.hfDetail << 6))); out.push_back((uint8_t)(p.slope16 | (p.presence << 6))); out.push_back((uint8_t)(p.midFloor | (p.minDen << 6))); out.push_back((uint8_t)((p.bandPrio & 3) | ((p.midFloorHi & 3) << 2) | (p.mfCover << 4) | ((p.envAdapt & 3) << 6)));
        out.push_back((uint8_t)(p.tfOpus ? 1 : 0));  // byte 40: CELT-style time / frequency resolution

        RC rc; rc.encoding = true;
        vector<vector<float>> spec(nch, vector<float>(N));
        vector<vector<float>> nspec(nch, vector<float>(N));
        float* sp[2] = { spec[0].data(), nch > 1 ? spec[1].data() : nullptr };
        float* nsp[2] = { nspec[0].data(), nch > 1 ? nspec[1].data() : nullptr };
        for (int f = 0; f < F; f++) {
            int prevS = f ? isShort[f - 1] : 0, curS = isShort[f], nextS = (f + 1 < F) ? isShort[f + 1] : 0;
            for (int c = 0; c < nch; c++) core.analyze(pad[c].data() + (size_t)f * N, prevS, curS, nextS, spec[c].data());
            core.pfOn = pfp[f].on; core.pfLag = pfp[f].lag; core.pfGq = pfp[f].gq;
            core.decideMerge(sp, curS);
            core.tnsN[0] = core.tnsN[1] = 0;
            int ms = 0;
            if (nch == 2) {
                double cLR = 0, cMS = 0;
                const float r2 = 0.70710678f;
                for (int i = 0; i < N; i++) {
                    float l = spec[0][i], r = spec[1][i];
                    cLR += std::fabs(l) + std::fabs(r);
                    cMS += (std::fabs(l + r) + std::fabs(l - r)) * r2;
                }
                core.monoFlag = 0;
                {   // a Side 45 dB or more below Mid is inaudible: code the frame as mono (no Side envelope or bits)
                    double eM = 0, eS = 0;
                    for (int i = 0; i < N; i++) { const double m = (spec[0][i] + spec[1][i]) * r2, s = (spec[0][i] - spec[1][i]) * r2; eM += m * m; eS += s * s; }
                    if (eM > 0 && eS < eM * std::pow(10.0, -4.5)) core.monoFlag = 1;
                }
                ms = core.P.stereo == 1 ? 0 : core.P.stereo == 2 ? 1 : (cMS < cLR * (core.prevMS ? 1.0 : 0.9));
                if (core.monoFlag) ms = 1;
                if (ms) for (int i = 0; i < N; i++) { float l = spec[0][i], r = spec[1][i]; spec[0][i] = (l + r) * r2; spec[1][i] = (l - r) * r2; }
                if (core.monoFlag) for (int i = 0; i < N; i++) spec[1][i] = 0.f;
            }
            int next = nextS;
            {
                const int S = 128;
                for (int k = 0; k < core.tesN; k++) {
                    double e = 0;
                    for (int c = 0; c < nch; c++) for (int i = 0; i < S; i++) { double v = hp[c][(size_t)f * N + k * S + i]; e += v * v; }
                    core.tesA[k] = e / S;
                }
                core.tesHaveA = true;
            }
            if (p.tns && curS == 0) for (int c = 0; c < nch; c++) core.tnsAnalyze(spec[c].data(), c);
            core.decideSplit(sp, curS);
            core.codeFrame(rc, sp, nsp, next, ms);
            stats.tes += core.tesFlag; stats.pitchOn += core.pfOn;
            if ((f & 7) == 0) gProgress.store((int)(100.0 * f / F), std::memory_order_relaxed);
        }
        stats.frames = F; stats.mergeCand = core.mergeCand; stats.mergeTaken = core.mergeTaken;
        for (int f = 0; f < F; f++) { stats.mid += isShort[f] == 1 || isShort[f] == 2; stats.shortf += isShort[f] == 3; }
        gStats = stats; gCat[12] = HDR * 8.0; gCat[13] = 0.0;
#ifdef LBC_PSTATS
        fprintf(stderr, "PSTAT uniform %.0f ctx %.0f bits\n", gPUni, gPCtx); gPUni = gPCtx = 0;
#endif
#ifdef LBC_SIDE_STATS
        fprintf(stderr, "SIDE %.0f\n", gSideBits); gSideBits = 0;
#endif
        rc.e.finish(); out.insert(out.end(), rc.e.buf.begin() + 1, rc.e.buf.end());  // first byte is always 0
        return out;
    }

    // zero-phase windowed-sinc low-pass (255 taps, Blackman-Harris): the BWE mode's band split. The same function runs in the encoder and the decoder.
    static vector<float> lowpassZP(const vector<float>& x, int sr, int fcHz) {
        const int H = 127; vector<double> k(2 * H + 1); double sum = 0; const double f = (double)fcHz / sr;
        for (int j = -H; j <= H; j++) {
            const double s = j == 0 ? 2 * f : std::sin(2 * 3.14159265358979 * f * j) / (3.14159265358979 * j), u = (j + H) / (double)(2 * H);
            const double w = 0.35875 - 0.48829 * std::cos(2 * 3.14159265358979 * u) + 0.14128 * std::cos(4 * 3.14159265358979 * u) - 0.01168 * std::cos(6 * 3.14159265358979 * u);
            k[j + H] = s * w; sum += k[j + H];
        }
        for (auto& v : k) v /= sum;
        const long n = (long)x.size(); vector<float> y((size_t)n);
        vector<float> kf((size_t)H + 1); for (int j = 0; j <= H; j++) kf[(size_t)j] = (float)k[(size_t)(H + j)];  // symmetric kernel: kf[j] = k[H+j] = k[H-j]
        const float* xp = x.data();
        for (long i = 0; i < n; i++) {
            if (i >= H && i + H < n) { float s0 = kf[0] * xp[i], s1 = 0, s2 = 0, s3 = 0; int j = 1; for (; j + 4 <= H + 1; j += 4) { s0 += kf[(size_t)j] * (xp[i - j] + xp[i + j]); s1 += kf[(size_t)j + 1] * (xp[i - j - 1] + xp[i + j + 1]); s2 += kf[(size_t)j + 2] * (xp[i - j - 2] + xp[i + j + 2]); s3 += kf[(size_t)j + 3] * (xp[i - j - 3] + xp[i + j + 3]); } for (; j <= H; j++) s0 += kf[(size_t)j] * (xp[i - j] + xp[i + j]); y[(size_t)i] = (s0 + s1) + (s2 + s3); }
            else { double s = 0; const long a = std::max(0L, i - H), b = std::min(n - 1, i + H); for (long q = a; q <= b; q++) s += k[(size_t)(q - i + H)] * xp[q]; y[(size_t)i] = (float)s; }
        }
        return y;
    }


    vector<float> resample(const vector<float>& in, double inSr, double outSr);  // defined with the WAV code below

    // ============================================================ MDCT + bandwidth extension
    // The MDCT core codes 0 to the crossover (4 kHz by default). Everything above 4 kHz (up to the codec rate / 2) is parametric: per frame and band a power level
    // (3 dB steps, time-differential, range coded) and a modulation depth. The decoder shapes random-phase noise to the levels
    // and multiplies it with the temporal envelope of the decoded 2-4 kHz band, which gives the high band the pitch-synchronous
    // pulsing of a real voice without any pulses being coded.
    namespace bwe {
        struct Cfg { int S, fc = 4000, N, H, nb, qs = 1; /* qs: level steps per 3 dB (2 = 1.5 dB steps, detail 2) */ vector<int> eb; u32 seed = 0; /* noise seed offset: the Side stream of a stereo file uses another one, so its noise does not correlate with the Mid's */ };
        static Cfg cfgFor(int S, bool coarse = false, int bandMode = 0, int fcHz = 4000, int detail = 0) {  // detail 1/2: fine / finest band layout (about 20 / 35 bands at 32 kHz; 2 = also 1.5 dB level steps)
            if (detail > 0) { coarse = false; bandMode = 0; }  // coarse: fewer, wider bands (low bitrates); bandMode 1/2: fewer still (width >= 1.5 kHz and 35% / >= 2 kHz and 50% of the edge frequency)
            Cfg c; c.S = S; c.fc = fcHz; c.qs = detail == 2 ? 2 : 1; c.N = S <= 24000 ? 512 : 1024; c.H = c.N / 2;
            vector<double> e; double f = fcHz;
            while (f < S / 2.0 - 1) { e.push_back(f); f += detail == 1 ? std::max(250.0, 0.07 * f) : detail == 2 ? std::max(160.0, 0.04 * f) : bandMode == 1 ? std::max(1500.0, 0.35 * f) : bandMode == 2 ? std::max(2000.0, 0.5 * f) : coarse ? std::max(1000.0, 0.22 * f) : std::max(500.0, 0.12 * f); }
            if (!e.empty() && S / 2.0 - e.back() < 350.0 && e.size() > 1) e.pop_back();
            e.push_back(S / 2.0);
            c.nb = (int)e.size() - 1;
            for (double x : e) c.eb.push_back((int)std::lround(x / ((double)S / c.N)));
            c.eb.back() = std::min(c.eb.back(), c.N / 2);
            return c;
        }
        static void fft(vector<double>& re, vector<double>& im, bool inv) {
            const int n = (int)re.size();
            for (int i = 1, j = 0; i < n; i++) { int bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); } }
            for (int len = 2; len <= n; len <<= 1) {
                const double ang = 2 * 3.14159265358979323846 / len * (inv ? 1 : -1), wr = std::cos(ang), wi = std::sin(ang);
                for (int i = 0; i < n; i += len) {
                    double cr = 1, ci = 0;
                    for (int k = 0; k < len / 2; k++) {
                        const double ur = re[i + k], ui = im[i + k], vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci, vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
                        re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
                        const double nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
                    }
                }
            }
        }
        static bool gBweNoDepth = false;  // diagnostics: force the modulation depth to 0
        static const double kDepth[4] = { 0.0, 0.35, 0.7, 1.0 };
        // normalised temporal envelope (mean about 1) of x, from 'hp' = its high-passed version
        static vector<float> normEnv(const vector<float>& hp, int S) {
            const long n = (long)hp.size(); vector<float> e((size_t)n);
            const long B = std::max(1L, (long)(0.0015 * S)); vector<double> c1((size_t)n + 1, 0.0);
            for (long i = 0; i < n; i++) c1[(size_t)i + 1] = c1[(size_t)i] + std::fabs(hp[(size_t)i]);
            vector<float> sm((size_t)n);
            for (long i = 0; i < n; i++) { const long a = std::max(0L, i - B / 2), b = std::min(n, i + B / 2 + 1); sm[(size_t)i] = (float)((c1[(size_t)b] - c1[(size_t)a]) / (b - a)); }
            const long W = std::max(1L, (long)(0.012 * S)); vector<double> c2((size_t)n + 1, 0.0);
            for (long i = 0; i < n; i++) c2[(size_t)i + 1] = c2[(size_t)i] + sm[(size_t)i];
            for (long i = 0; i < n; i++) { const long a = std::max(0L, i - W / 2), b = std::min(n, i + W / 2 + 1); const double m = (c2[(size_t)b] - c2[(size_t)a]) / (b - a); e[(size_t)i] = m > 1e-9 ? (float)std::min(3.0, std::max(0.25, sm[(size_t)i] / m)) : 1.f; }
            return e;
        }
        struct Frames { vector<vector<int>> q; vector<int> d; vector<vector<float>> L; };  // L: unquantised log2 band power
        // analysis of the original: band levels per frame
        static Frames analyse(const vector<float>& x, const Cfg& c) {
            const long n = (long)x.size(); const int N = c.N, H = c.H; const long nF = (n + H - 1) / H + 1;
            Frames F; F.q.assign((size_t)nF, vector<int>((size_t)c.nb, 0)); F.d.assign((size_t)nF, 0); F.L.assign((size_t)nF, vector<float>((size_t)c.nb, -30.f));
            vector<double> re(N), im(N), w(N); for (int i = 0; i < N; i++) w[i] = std::sin(3.14159265358979323846 * (i + 0.5) / N);
            for (long f = 0; f < nF; f++) {
                for (int i = 0; i < N; i++) { const long p = (f - 1) * H + i; re[i] = (p >= 0 && p < n) ? x[(size_t)p] * w[i] : 0.0; im[i] = 0; }
                fft(re, im, false);
                for (int b = 0; b < c.nb; b++) {
                    double P = 0; int cnt = 0; for (int k = c.eb[b]; k < c.eb[b + 1]; k++) { P += re[k] * re[k] + im[k] * im[k]; cnt++; }
                    P = cnt ? P / cnt : 0;
                    F.L[(size_t)f][(size_t)b] = (float)std::log2(P + 1e-12);
                    F.q[(size_t)f][(size_t)b] = std::min(64 * c.qs - 1, std::max(0, (int)std::lround((F.L[(size_t)f][(size_t)b] + 30.f) * c.qs)));
                }
            }
            return F;
        }
        // quantise target levels (log2 power) with a dead zone: a band keeps the previous frame's level unless the target moved by more than dz steps
        static void quantise(Frames& F, const vector<vector<float>>& tgt, const Cfg& c, float dz) {
            vector<int> prev((size_t)c.nb, 24 * c.qs); const int qm = 64 * c.qs - 1, jm = 12 * c.qs; dz *= (float)c.qs;
            for (size_t f = 0; f < F.q.size(); f++)
                for (int b = 0; b < c.nb; b++) {
                    const float tg = (tgt[f][(size_t)b] + 30.f) * c.qs; int q = (int)std::lround(tg);
                    if (std::fabs(tg - prev[(size_t)b]) <= dz) q = prev[(size_t)b];
                    q = std::min(qm, std::max(0, std::min(prev[(size_t)b] + jm, std::max(prev[(size_t)b] - jm, q))));
                    F.q[f][(size_t)b] = q; prev[(size_t)b] = q;
                }
        }
        // level coding, version 3: the delta symbol's context is the previous band's delta in the same frame (levels of neighbouring bands move together), models shared across bands
        static int lvlCtx(int b, int dlPrev) { return b == 0 ? 5 : std::min(2, std::max(-2, dlPrev)) + 2; }
        static double gDbgDepthBits = 0;
        static vector<uint8_t> encodeStream(const Frames& Fin, const Cfg& c, Frames& Fq, int ver = 3) {
            RC rc; rc.encoding = true;
            const size_t nF = Fin.q.size(); Fq = Fin;
            vector<AModel<25>> lm((size_t)(ver >= 3 ? 6 : c.nb)); vector<AModel<49>> lm2((size_t)(c.qs == 2 ? 6 : 0)); AModel<4> dm[4]; const int qm = 64 * c.qs - 1, jm = 12 * c.qs;
            vector<int> prev((size_t)c.nb, 24 * c.qs); int pd = 0; gDbgDepthBits = 0;
            for (size_t f = 0; f < nF; f++) {
                int dlp = 0;
                for (int b = 0; b < c.nb; b++) {
                    int dl = Fin.q[f][(size_t)b] - prev[(size_t)b]; dl = std::min(jm, std::max(-jm, dl));
                    if (c.qs == 2) rc.sym(lm2[(size_t)lvlCtx(b, dlp / 2)], dl + jm); else rc.sym(lm[(size_t)(ver >= 3 ? lvlCtx(b, dlp) : b)], dl + 12);
                    dlp = dl;
                    prev[(size_t)b] = std::min(qm, std::max(0, prev[(size_t)b] + dl)); Fq.q[f][(size_t)b] = prev[(size_t)b];
                }
                const i64 t0 = rc.tellQ3(); rc.sym(dm[pd], Fin.d[f]); pd = Fin.d[f]; gDbgDepthBits += (rc.tellQ3() - t0) / 8.0;
            }
            rc.e.finish();
            return vector<uint8_t>(rc.e.buf.begin() + 1, rc.e.buf.end());
        }
        static bool decodeLevels(const vector<uint8_t>& in, size_t off, const Cfg& c, long nF, Frames& F, int ver = 3) {
            RC rc; rc.encoding = false; vector<uint8_t> body(1, 0); body.insert(body.end(), in.begin() + off, in.end()); rc.d.init(body.data(), body.size());
            F.q.assign((size_t)nF, vector<int>((size_t)c.nb, 0)); F.d.assign((size_t)nF, 0);
            vector<AModel<25>> lm((size_t)(ver >= 3 ? 6 : c.nb)); vector<AModel<49>> lm2((size_t)(c.qs == 2 ? 6 : 0)); AModel<4> dm[4]; const int qm = 64 * c.qs - 1, jm = 12 * c.qs;
            vector<int> prev((size_t)c.nb, 24 * c.qs); int pd = 0;
            for (long f = 0; f < nF; f++) {
                int dlp = 0;
                for (int b = 0; b < c.nb; b++) { const int dl = c.qs == 2 ? rc.sym(lm2[(size_t)lvlCtx(b, dlp / 2)], 0) - jm : rc.sym(lm[(size_t)(ver >= 3 ? lvlCtx(b, dlp) : b)], 0) - 12; dlp = dl; prev[(size_t)b] = std::min(qm, std::max(0, prev[(size_t)b] + dl)); F.q[(size_t)f][(size_t)b] = prev[(size_t)b]; }
                const int dd = rc.sym(dm[pd], 0); F.d[(size_t)f] = dd; pd = dd;
            }
            return true;
        }
        // choose, per frame, the modulation depth that best matches the original's high-band envelope to the low band's
        static vector<float> origEnv(const vector<float>& orig, const Cfg& c, int fcHz = 4000) { return normEnv([&] { vector<float> lp = lowpassZP(orig, c.S, fcHz), h(orig.size()); for (size_t i = 0; i < h.size(); i++) h[i] = orig[i] - lp[i]; return h; }(), c.S); }
        static vector<float> lowEnv(const vector<float>& lowDec, const Cfg& c, int fcHz = 4000) { return normEnv([&] { vector<float> lp = lowpassZP(lowDec, c.S, fcHz / 2), h(lowDec.size()); for (size_t i = 0; i < h.size(); i++) h[i] = lowDec[i] - lp[i]; return h; }(), c.S); }
        static void chooseDepth(Frames& F, const vector<float>& orig, const vector<float>& lowDec, const Cfg& c, const vector<float>* hnPre = nullptr, const vector<float>* mnPre = nullptr) {
            const long n = (long)orig.size(); const int H = c.H;
            const vector<float> hn = hnPre ? *hnPre : origEnv(orig, c, c.fc);
            const vector<float> mn = mnPre ? *mnPre : lowEnv(lowDec, c, c.fc);
            for (size_t f = 0; f < F.q.size(); f++) {
                const long a = (long)f * H - H / 2 - H + H, b = a + H; double best = 1e30; int bd = 0;
                for (int d = 0; d < 4; d++) { double e = 0; for (long i = std::max(0L, a); i < std::min(n, b); i++) { const double m = 1.0 + kDepth[d] * (mn[(size_t)i] - 1.0), df = hn[(size_t)i] - m; e += df * df; } if (e < best - 1e-9) { best = e; bd = d; } }
                F.d[f] = gBweNoDepth ? 0 : bd;
            }
        }
        // shaped noise of frame f (unscaled inverse FFT in re); f also seeds the phases, so frames can be generated in any order
        static void synthFrame(const Frames& F, const Cfg& c, long f, vector<double>& re, vector<double>& im) {
            const int N = c.N;
            std::fill(re.begin(), re.end(), 0.0); std::fill(im.begin(), im.end(), 0.0);
            u32 st = (u32)(f * 2654435761u + 12345u) ^ c.seed;
            for (int b = 0; b < c.nb; b++) {
                // level (log2 power) interpolated linearly between band centres, so a band follows the spectral tilt instead of stepping
                const double iq = 1.0 / c.qs; const double cb0 = 0.5 * (c.eb[b] + c.eb[b + 1]); const double qb = F.q[(size_t)f][(size_t)b] * iq;
                const double cl = b > 0 ? 0.5 * (c.eb[b - 1] + c.eb[b]) : cb0, cr = b + 1 < c.nb ? 0.5 * (c.eb[b + 1] + c.eb[b + 2]) : cb0;
                const double ql = b > 0 ? F.q[(size_t)f][(size_t)b - 1] * iq : qb, qr = b + 1 < c.nb ? F.q[(size_t)f][(size_t)b + 1] * iq : qb;
                for (int k = c.eb[b]; k < c.eb[b + 1]; k++) {
                    double lv = qb;
                    if (k < cb0 && cb0 > cl) lv = qb + (ql - qb) * (cb0 - k) / (cb0 - cl); else if (k > cb0 && cr > cb0) lv = qb + (qr - qb) * (k - cb0) / (cr - cb0);
                    const double mag = std::sqrt(std::pow(2.0, lv - 30)) * 1.41421356;
                    st = st * 1664525u + 1013904223u; const double ph = (st >> 8) * (2 * 3.14159265358979323846 / 16777216.0);
                    re[k] = mag * std::cos(ph); im[k] = mag * std::sin(ph); re[N - k] = re[k]; im[N - k] = -im[k];
                }
            }
            fft(re, im, true);
        }
        static void synth(const Frames& F, const Cfg& c, const vector<float>& lowDec, vector<float>& out, const vector<float>* mnPre = nullptr) {
            const long n = (long)lowDec.size(); const int N = c.N, H = c.H; const long nF = (long)F.q.size();
            vector<double> hf((size_t)n + 2 * N, 0.0), re(N), im(N), w(N); for (int i = 0; i < N; i++) w[i] = std::sin(3.14159265358979323846 * (i + 0.5) / N);
            for (long f = 0; f < nF; f++) {
                synthFrame(F, c, f, re, im);
                for (int i = 0; i < N; i++) { const long p = (f - 1) * H + i; if (p >= 0 && p < n + N) hf[(size_t)p] += re[i] / N * w[i]; }
            }
            // temporal modulation from the decoded 2-4 kHz band
            const vector<float> mn = mnPre ? *mnPre : lowEnv(lowDec, c, c.fc);
            vector<float> mod((size_t)n); vector<double> sq((size_t)n + 1, 0.0);
            for (long i = 0; i < n; i++) {
                const double pos = (double)i / H + 0.5; long f0 = (long)std::floor(pos); const double fr = pos - f0; f0 = std::min(nF - 1, std::max(0L, f0)); const long f1 = std::min(nF - 1, f0 + 1);
                const double d = (1 - fr) * kDepth[F.d[(size_t)f0]] + fr * kDepth[F.d[(size_t)f1]];
                mod[(size_t)i] = (float)(1.0 + d * (mn[(size_t)i] - 1.0)); sq[(size_t)i + 1] = sq[(size_t)i] + (double)mod[(size_t)i] * mod[(size_t)i];
            }
            const long W = std::max(1L, (long)(0.012 * c.S));
            out.assign((size_t)n, 0.f);
            for (long i = 0; i < n; i++) { const long a = std::max(0L, i - W / 2), b = std::min(n, i + W / 2 + 1); const double m = std::sqrt((sq[(size_t)b] - sq[(size_t)a]) / (b - a)); out[(size_t)i] = (float)(hf[(size_t)i + 0] * mod[(size_t)i] / std::max(0.3, m)); }
        }
    }  // namespace bwe

    // stream: "NECB", u32 ver = 2, u32 codec rate, u32 original rate, u32 samples (at the codec rate), u32 low-band length, u32 flags (bit 0: coarse bands); CELP stream (8 kHz), then the high-band stream
    bool decodeStream(const vector<uint8_t>& in, vector<vector<float>>& out, Params& p, vector<unsigned>* frameBitratesKbps = nullptr);
    // ---------------- transient sharpening (playback post-process; nothing is stored in the stream).
    // Some material (a distorted kick, for one) is a train of very short clicks with near silence in between. The transform spreads coding noise
    // over its whole window, which fills those gaps with a hiss that follows the hit. Where the decoded 2-8 kHz band looks like such a train (tall
    // narrow peaks), everything above 2 kHz is turned down between the peaks, by up to about 10 dB. Steady sounds and noise are left alone.
    // Every output sample depends on a fixed neighbourhood of the input only, so whole-file and streaming decode give the same result.
    static int gSharpen = 1;  // 0 off, 1 normal, 2 strong
    struct Sharpener {
        int M = 0, es = 0, pkR = 0, crR = 0, csR = 0, gs = 0, R = 0;
        bool on = false;
        vector<float> hp, bp, we, wg;
        explicit Sharpener(int sr) {
            if (sr < 18000) return;  // nothing to work with above 2 kHz worth the trouble
            on = true;
            const double k = sr / 40000.0;
            M = (int)std::lround(80 * k); es = (int)std::lround(30 * k); pkR = (int)std::lround(240 * k); crR = (int)std::lround(800 * k);
            csR = (int)std::lround(400 * k); gs = (int)std::lround(20 * k); R = M + es + crR + csR + gs + pkR + 2;
            auto lowpass = [&](double fc) {
                const double pi = 3.14159265358979323846;
                vector<double> h((size_t)2 * M + 1); double sum = 0;
                for (int i = 0; i <= 2 * M; i++) {
                    const double t = i - M, x = 2.0 * fc / sr;
                    h[i] = (t == 0 ? x : std::sin(pi * x * t) / (pi * t)) * (0.54 - 0.46 * std::cos(pi * i / M));
                    sum += h[i];
                }
                for (double& v : h) v /= sum;
                return h;
                };
            const vector<double> a = lowpass(2000), b = lowpass(8000);
            hp.resize(a.size()); bp.resize(a.size());
            for (size_t i = 0; i < a.size(); i++) { hp[i] = (float)((i == (size_t)M ? 1.0 : 0.0) - a[i]); bp[i] = (float)(b[i] - a[i]); }
            auto hann = [](int r) {
                vector<float> w((size_t)2 * r + 1); double sum = 0;
                for (int i = 0; i <= 2 * r; i++) { w[i] = (float)(0.5 - 0.5 * std::cos(2 * 3.14159265358979323846 * (i + 1) / (2 * r + 2))); sum += w[i]; }
                for (float& v : w) v = (float)(v / sum);
                return w;
                };
            we = hann(es); wg = hann(gs);
        }
        static void conv(const vector<float>& x, const vector<float>& h, vector<float>& y) {  // centred, zero outside
            const int n = (int)x.size(), m = (int)h.size() / 2;
            y.assign((size_t)n, 0.f);
            for (int i = 0; i < n; i++) {
                const int lo = std::max(0, i - m), hi = std::min(n - 1, i + m);
                float acc = 0;
                for (int j = lo; j <= hi; j++) acc += x[j] * h[(size_t)(j - i + m)];
                y[i] = acc;
            }
        }
        static void slideMax(const vector<float>& x, int r, vector<float>& y) {
            const int n = (int)x.size();
            y.assign((size_t)n, 0.f);
            vector<int> q((size_t)n + 1); int head = 0, tail = 0, next = 0;
            for (int i = 0; i < n; i++) {
                while (next < n && next <= i + r) { while (tail > head && x[q[tail - 1]] <= x[next]) tail--; q[tail++] = next++; }
                while (q[head] < i - r) head++;
                y[i] = x[q[head]];
            }
        }
        static void slideMean(const vector<float>& x, int r, vector<float>& y) {
            const int n = (int)x.size();
            vector<double> acc((size_t)n + 1, 0.0);
            for (int i = 0; i < n; i++) acc[i + 1] = acc[i] + x[i];
            y.assign((size_t)n, 0.f);
            for (int i = 0; i < n; i++) { const int lo = std::max(0, i - r), hi = std::min(n, i + r + 1); y[i] = (float)((acc[hi] - acc[lo]) / (2 * r + 1)); }
        }
        // in: interleaved frames [lo, hi) of a signal of len frames; out: interleaved frames [a, b), where lo <= max(0, a - R) and hi >= min(len, b + R)
        void run(const float* in, uint64_t lo, uint64_t hi, uint64_t len, int nch, uint64_t a, uint64_t b, float* out) const {
            std::memcpy(out, in + (size_t)(a - lo) * nch, (size_t)(b - a) * nch * sizeof(float));
            if (!on) return;
            const long long w0 = (long long)a - R, w1 = (long long)b + R;  // working window, zero outside the signal
            const int n = (int)(w1 - w0);
            vector<vector<float>> x((size_t)nch, vector<float>((size_t)n, 0.f));
            vector<float> mono((size_t)n, 0.f);
            for (long long t = std::max<long long>(w0, (long long)lo); t < std::min<long long>(w1, (long long)std::min(hi, len)); t++)
                for (int c = 0; c < nch; c++) { const float v = in[(size_t)(t - (long long)lo) * nch + c]; x[c][(size_t)(t - w0)] = v; mono[(size_t)(t - w0)] += v / nch; }
            vector<float> band, e, pk, cmax, cmean, cr, crs, g((size_t)n), gsm;
            conv(mono, bp, band);
            for (float& v : band) v = std::fabs(v);
            conv(band, we, e);
            slideMean(e, crR, cmean); slideMax(e, crR, cmax);
            cr.resize((size_t)n);
            for (int i = 0; i < n; i++) cr[i] = cmax[i] / (cmean[i] + 1e-9f);
            slideMean(cr, csR, crs);
            bool any = false;
            for (long long t = (long long)a; t < (long long)b; t++) if (crs[(size_t)(t - w0)] > 2.2f) { any = true; break; }
            if (!any) {  // also look just outside: the gain is smoothed over a few samples
                for (long long t = (long long)a - gs; t < (long long)b + gs; t++) if (crs[(size_t)(t - w0)] > 2.2f) { any = true; break; }
                if (!any) return;
            }
            slideMax(e, pkR, pk);
            for (int i = 0; i < n; i++) {
                const float shape = std::min(1.f, std::max(gSharpen > 1 ? 0.15f : 0.3f, e[i] / (pk[i] + 1e-9f) / (gSharpen > 1 ? 0.5f : 0.35f)));
                const float amount = std::min(1.f, std::max(0.f, (crs[i] - 2.2f) / 1.4f));  // how much the neighbourhood looks like a click train
                g[i] = 1.f - amount * (1.f - shape);
            }
            conv(g, wg, gsm);
            for (int c = 0; c < nch; c++) {
                vector<float> high;
                conv(x[c], hp, high);
                for (uint64_t t = a; t < b; t++) { const size_t i = (size_t)((long long)t - w0); out[(size_t)(t - a) * nch + c] += high[i] * (gsm[i] - 1.f); }
            }
        }
    };
    static void sharpenTransients(vector<vector<float>>& d, int sr) {  // whole signal, in the same blocks as the streaming decoder
        const Sharpener sh(sr);
        if (!gSharpen || !sh.on || d.empty() || d[0].empty()) return;
        const int nch = (int)d.size();
        const uint64_t len = d[0].size(), kB = 8192;
        vector<float> in((size_t)len * nch), out;
        for (uint64_t t = 0; t < len; t++) for (int c = 0; c < nch; c++) in[(size_t)t * nch + c] = t < d[c].size() ? d[c][(size_t)t] : 0.f;
        for (uint64_t a = 0; a < len; a += kB) {
            const uint64_t b = std::min(len, a + kB), lo = a > (uint64_t)sh.R ? a - sh.R : 0, hi = std::min(len, b + sh.R);
            out.resize((size_t)(b - a) * nch);
            sh.run(in.data() + (size_t)lo * nch, lo, hi, len, nch, a, b, out.data());
            for (uint64_t t = a; t < b; t++) for (int c = 0; c < nch; c++) if (t < d[c].size()) d[c][(size_t)t] = out[(size_t)(t - a) * nch + c];
        }
    }
    // gain control for the transform core: before an onset the (quiet) signal is raised by up to 18 dB along a 40 ms ramp, so the MDCT's quantisation noise is spread at the raised level and the decoder's inverse gain pushes it down again (less pre-echo).
    // side info: events (2.5 ms knot index, strength in 3 dB steps); the gain curve is linear in dB between knots
    struct GcEv { int k, a; };
    static float gGcThrDb = 12.f;
    static vector<GcEv> gcDetect(const vector<float>& x8) {
        const int W = 20; const long K = (long)x8.size() / W; vector<GcEv> ev; if (K < 12) return ev;
        vector<double> E((size_t)K); double tot = 0;
        for (long k = 0; k < K; k++) { double e = 0; for (int i = 0; i < W; i++) { const long q = k * W + i; const double v = x8[(size_t)q] - (q > 0 ? 0.9 * x8[(size_t)q - 1] : 0.0); e += v * v; } E[(size_t)k] = e; tot += e; }
        const double mean = tot / K, ratio = std::pow(10.0, gGcThrDb / 10.0); long last = -100;
        for (long k = 9; k + 1 < K; k++) {
            double pr = 0; for (int j = 1; j <= 8; j++) pr += E[(size_t)(k - j)]; pr = std::max(pr / 8, 1e-4 * mean);
            const double cur = std::max(E[(size_t)k], E[(size_t)k + 1]);
            if (cur > ratio * pr && cur > 0.3 * mean && k - last >= 12) {
                const int a = (int)std::min(6.0, std::floor((10.0 * std::log10(cur / pr) - 3.0) / 3.0));
                if (a >= 1) { GcEv e; e.k = (int)k; e.a = a; ev.push_back(e); last = k; }
            }
        }
        return ev;
    }
    static vector<uint8_t> gcPack(const vector<GcEv>& ev) {
        vector<uint8_t> o; o.push_back((uint8_t)(ev.size() & 255)); o.push_back((uint8_t)(ev.size() >> 8)); int prev = 0;
        for (const auto& e : ev) { unsigned d = (unsigned)(e.k - prev); prev = e.k; while (d >= 128) { o.push_back((uint8_t)(d | 128)); d >>= 7; } o.push_back((uint8_t)d); o.push_back((uint8_t)e.a); }
        return o;
    }
    static bool gcUnpack(const vector<uint8_t>& b, vector<GcEv>& ev) {
        ev.clear(); if (b.size() < 2) return false; const size_t n = b[0] | (b[1] << 8); size_t i = 2; int prev = 0;
        for (size_t t = 0; t < n; t++) {
            unsigned d = 0; int sh = 0; while (true) { if (i >= b.size() || sh > 28) return false; const uint8_t c = b[i++]; d |= (unsigned)(c & 127) << sh; sh += 7; if (!(c & 128)) break; }
            if (i >= b.size()) return false; GcEv e; e.k = prev + (int)d; e.a = b[i++]; if (e.a < 1 || e.a > 8) return false; prev = e.k; ev.push_back(e);
        }
        return true;
    }
    static vector<float> gcGain(const vector<GcEv>& ev, long n) {  // per-sample linear gain (<= 1)
        const long K = n / 20 + 3; vector<float> D((size_t)K, 0.f);
        for (const auto& e : ev) for (int t = 1; t <= 16; t++) { const long j = (long)e.k - t; if (j < 0 || j >= K) continue; const float d = -3.f * e.a * (1.f - (t - 1) / 16.f); if (d < D[(size_t)j]) D[(size_t)j] = d; }
        vector<float> g((size_t)n);
        for (long i = 0; i < n; i++) { const long j = i / 20; const float f = (i % 20) / 20.f; g[(size_t)i] = std::pow(10.f, (D[(size_t)j] * (1.f - f) + D[(size_t)j + 1] * f) / 20.f); }
        return g;
    }
    // low band of an MDCT + BWE stream: the MDCT codec at the low rate (optionally with gain control), resampled to the codec rate
    static vector<float> bweLow(const vector<uint8_t>& cs, int S, long len, bool gcOn = false) {
        vector<float> yc; Params qc;
        {
            // transform core (TCX-like): the MDCT codec at 8 kHz
            vector<vector<float>> rd; vector<GcEv> ev; size_t off = 0;
            if (gcOn) { if (cs.size() < 4) return vector<float>(); const size_t gl = get32(&cs[0]); if (gl + 4 > cs.size() || !gcUnpack(vector<uint8_t>(cs.begin() + 4, cs.begin() + 4 + gl), ev)) return vector<float>(); off = 4 + gl; }
            if (!decodeStream(off ? vector<uint8_t>(cs.begin() + off, cs.end()) : cs, rd, qc, nullptr) || rd.size() != 1) return vector<float>();
            yc = rd[0];
            if (gcOn) { const vector<float> g = gcGain(ev, (long)yc.size()); for (size_t i = 0; i < yc.size(); i++) yc[i] *= g[i]; }
        }
        const double ls = qc.sr > 0 ? (double)qc.sr : 8000.0;
        vector<float> up = resample(yc, ls, (double)S); up.resize((size_t)len, 0.f); return up;
    }
    static bool bweDecode(const vector<uint8_t>& in, vector<float>& out, Params& p) {
        if (in.size() < 28 || std::memcmp(in.data(), "NECB", 4) != 0 || (get32(&in[4]) != 2 && get32(&in[4]) != 3)) return false;
        const int S = (int)get32(&in[8]), origSr = (int)get32(&in[12]); const long len = (long)get32(&in[16]); const u32 cl = get32(&in[20]);
        if (S < 16000 || S > 48000 || len > (1L << 30) || (size_t)28 + cl > in.size()) return false;
        const int fcH = (int)((get32(&in[24]) >> 8) & 255) * 100;
        bwe::Cfg c = bwe::cfgFor(S, (get32(&in[24]) & 1) != 0, (int)((get32(&in[24]) >> 4) & 3), fcH ? fcH : 4000, (int)((get32(&in[24]) >> 20) & 3)); if (get32(&in[24]) & 65536u) c.seed = 0x9E3779B9u;
        vector<uint8_t> cs(in.begin() + 28, in.begin() + 28 + cl);
        const u32 fl = get32(&in[24]); if (!(fl & 2) || (fl & 4)) return false;  // streams with a CELP low band (removed in this version) are not decodable
        vector<float> low = bweLow(cs, S, len, (fl & 8) != 0); if (low.empty()) return false;
        bwe::Frames F; bwe::decodeLevels(in, 28 + cl, c, (len + c.H - 1) / c.H + 1, F, (int)get32(&in[4]));
        vector<float> hf; bwe::synth(F, c, low, hf);
        out.assign((size_t)len, 0.f); for (long i = 0; i < len; i++) out[(size_t)i] = low[(size_t)i] + hf[(size_t)i];
        p = Params(); p.sr = S; p.origSr = origSr; p.nch = 1; p.log2N = 9;
        return true;
    }

    static double gStSideMin = 0.003, gStSideK = 0.8;  /* stereo: Side/Mid energy below this -> Side dropped; Side bitrate share = clamp(K*sqrt(ratio), 0.1, 0.4) */
    void bwe_stSide(double mn, double k) { if (mn >= 0) gStSideMin = mn; if (k >= 0) gStSideK = k; }
    static int gCoreTs = 800, gCoreTns = 0;  /* MDCT core: block-switching sensitivity 800% (measured better than 100 at 5-8 kbps) */ static bool gBweDbg = false;
    void bwe_dbg() { gBweDbg = true; gPitchDbg = true; } void bwe_corePitch(int v) { gCorePitch = v; } void bwe_corePitchHz(int v) { gCorePitchHz = v; } void bwe_noDepth() { bwe::gBweNoDepth = true; } void bwe_gcThr(float v) { gGcThrDb = v; } void bwe_coreTs(int v) { gCoreTs = v; } void bwe_coreTns(int v) { gCoreTns = v; }
    static vector<uint8_t> bweEncode(const vector<float>& x, int S, int origSr, int bitrate, float trimDb, bool gcWant, int log2N, int lvl, int bandMode, int fcReq, int& coreBytes, int& bweBytes, bool side = false) {
        // crossover between the low-band core and the bandwidth extension: 3-10 kHz, in 100 Hz steps, at least 1 kHz below the codec rate's Nyquist
        const int fcHz = std::max(3000, std::min(std::min(10000, S / 2 - 1000), (fcReq > 0 ? fcReq : 4000) / 100 * 100));
        bool gcUsed = false;
        const bool coarse = bitrate <= 8000;
        const int detail = (bandMode >> 2) & 3; bandMode &= 3;  // bits 2-3 of the band mode carry the high-band detail (cv bits 18-19)
        if (bandMode == 3) bandMode = bitrate < 3500 ? 2 : bitrate < 4500 ? 1 : 0;  // auto: a cheaper high band at very low total rates, so the core keeps most of the bits
        bwe::Cfg c = bwe::cfgFor(S, coarse, bandMode, fcHz, detail); if (side) c.seed = 0x9E3779B9u; const long n = (long)x.size(); const double secs = (double)n / S;
        const int lowSr = fcHz <= 4000 ? 8000 : fcHz <= 7000 ? 16000 : 24000;  // low-band core rate
        const vector<float> xlp = lowpassZP(x, S, fcHz - 50); vector<float> x8 = resample(xlp, (double)S, (double)lowSr);
        const bwe::Frames F0 = bwe::analyse(x, c); const vector<float> hnOrig = bwe::origEnv(x, c, fcHz);
        const float trim = trimDb / 3.0103f;  // log2 power units
        const int coreMin = 1000;
        int b1 = std::max(coreMin, (int)(bitrate * 0.9));
        vector<uint8_t> cs, bs; coreBytes = 0;
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1) {  // pass 0 only estimates the high-band cost against the uncoded low band; pass 1 codes the low band for real
                gcUsed = false; vector<float> xin = x8; vector<uint8_t> gcb;
                if (gcWant) { const vector<GcEv> ev = gcDetect(x8); if (!ev.empty()) { gcUsed = true; gcb = gcPack(ev); const vector<float> g = gcGain(ev, (long)x8.size()); for (size_t i = 0; i < xin.size(); i++) xin[i] /= g[i]; } }
                Params pm; pm.sr = lowSr; pm.nch = 1; pm.bitrate = b1; pm.bwHz = lowSr > 8000 ? fcHz + 200 : 0; pm.log2N = log2N > 0 ? log2N : (b1 < 6500 ? 9 : 8) + (lowSr >= 16000 ? 1 : 0); /* 64 ms frames at low rates, 32 ms above */
                pm.pitch = gCorePitch; pm.pitchMaxHz = gCorePitchHz; pm.origSr = origSr; pm.transSens = gTransDetSens % 10000 == 0 ? 0 : gCoreTs; if (gCoreTns) { pm.tns = 1; pm.tnsThr = gCoreTns; }
                cs = encodeStream(vector<vector<float>>(1, xin), pm);
                if (gcUsed) { vector<uint8_t> w; put32(w, (u32)gcb.size()); w.insert(w.end(), gcb.begin(), gcb.end()); w.insert(w.end(), cs.begin(), cs.end()); cs = w; }
                coreBytes = (int)cs.size();
            }
            vector<float> low;
            if (pass == 0) low = xlp;
            else low = bweLow(cs, S, n, gcUsed);
            const vector<float> mnLow = bwe::lowEnv(low, c, fcHz);
            bwe::Frames F = F0; bwe::chooseDepth(F, x, low, c, &hnOrig, &mnLow);
            // closed loop: synthesise, measure what the decoder will produce per frame and band, and correct the levels
            vector<vector<float>> goal = F0.L, tgt = F0.L;
            for (auto& r : goal) for (auto& v : r) v += trim;
            // level precision modes: 1 and 2 smooth the target over time ([1 2 1] once / twice) and widen the dead zone, so the level track needs fewer bits
            float dz = lvl == 0 ? 0.8f : lvl == 1 ? 1.2f : 1.6f; if (detail) dz = detail == 1 ? 1.6f : 1.8f; /* narrow bands: a wider dead zone (in dB) keeps the level track from following noise */ const int smx = lvl; const float chase = 0.8f;
            for (int sm = 0; sm < smx; sm++) { vector<vector<float>> g2 = goal; for (size_t f = 0; f < goal.size(); f++) for (int b = 0; b < c.nb; b++) { const size_t a = f ? f - 1 : f, z = f + 1 < goal.size() ? f + 1 : f; if (goal[f][(size_t)b] > -20.f) g2[f][(size_t)b] = 0.25f * goal[a][(size_t)b] + 0.5f * goal[f][(size_t)b] + 0.25f * goal[z][(size_t)b]; } goal = g2; }
            tgt = goal;
            for (int it = 0; it < 3; it++) {
                bwe::quantise(F, tgt, c, dz);
                vector<float> hf; bwe::synth(F, c, low, hf, &mnLow);
                const bwe::Frames Fd = bwe::analyse(hf, c);
                for (size_t f = 0; f < tgt.size(); f++) for (int b = 0; b < c.nb; b++) {
                    const float err = goal[f][(size_t)b] - Fd.L[f][(size_t)b];
                    if (goal[f][(size_t)b] > -20.f) tgt[f][(size_t)b] += chase * std::min(2.f, std::max(-2.f, err));
                }
            }
            bwe::quantise(F, tgt, c, dz);
            bwe::Frames Fq; bs = bwe::encodeStream(F, c, Fq);
            if (gBweDbg && pass == 1) {
                vector<float> hf; bwe::synth(F, c, low, hf, &mnLow);
                const bwe::Cfg cr = bwe::cfgFor(S, coarse, 0, fcHz);  // reference grid (the normal band layout) so that different band counts are measured on the same resolution
                const bwe::Frames Fd = bwe::analyse(hf, cr), Fr = bwe::analyse(x, cr);
                double ae = 0, hi = 0, big = 0; long cnt = 0;
                for (size_t f = 0; f < Fr.L.size(); f++) for (int b = 0; b < cr.nb; b++) if (Fr.L[f][(size_t)b] > -20.f) { const double e = (Fd.L[f][(size_t)b] - Fr.L[f][(size_t)b]) * 3.0103; ae += std::fabs(e); if (e > 3) hi++; if (std::fabs(e) > 3) big++; cnt++; }
                std::fprintf(stderr, "bwe lvl=%d: levels+depth %.3f kbps (depth %.3f), mean |err| %.2f dB, >+3dB %.1f%%, |err|>3dB %.1f%%, frames/s %.1f, bands %d\n", lvl, bs.size() * 8.0 / secs / 1000, bwe::gDbgDepthBits / secs / 1000, ae / std::max(1L, cnt), 100 * hi / std::max(1L, cnt), 100 * big / std::max(1L, cnt), (double)S / c.H, c.nb);
            }
            const int bweRate = (int)(bs.size() * 8.0 / std::max(0.1, secs));
            if (pass == 0) b1 = std::max(coreMin, bitrate - bweRate - 120);
        }
        bweBytes = (int)bs.size();
        vector<uint8_t> out = { 'N', 'E', 'C', 'B' }; put32(out, 3); put32(out, (u32)S); put32(out, (u32)origSr); put32(out, (u32)n); put32(out, (u32)cs.size()); put32(out, (coarse ? 1u : 0u) | 2u | (side ? 65536u : 0u) | (gcUsed ? 8u : 0u) | ((u32)bandMode << 4) | ((u32)(fcHz / 100) << 8) | ((u32)detail << 20));
        out.insert(out.end(), cs.begin(), cs.end()); out.insert(out.end(), bs.begin(), bs.end());
        return out;
    }


    // ============================================================ parametric stereo (HE-AAC v2 style, in an STFT domain)
    // The encoder codes the mono downmix M = (L+R)/2 with the MDCT + BWE codec and sends per band and parameter set an inter-channel level difference (IID, 2 dB steps)
    // and a coherence (ICC, 7 levels), both delta coded over time. The decoder decorrelates M with an all-pass cascade, scales it to M's band energy and mixes
    // (rotation by 0.5*acos(ICC), level split from IID) so that the output channels have the transmitted levels and coherence. Phase differences are not sent.
    namespace ps {
        static double gRhoExp = 0.9;  /* decoder coherence compensation (measured: plain ICC comes out ~0.08 too coherent) */
        static int gPer = 4;  // STFT hops (512 samples) between parameter sets
        static const int NFFT = 1024, HOP = 512;
        static const float kRho[8] = { 1.f, .95f, .86f, .73f, .56f, .38f, .18f, 0.f };  // coherence levels, finer near 1 where decorrelation is most audible
        static const double PHS = 2.0 * 3.14159265358979323846 / 16.0;  // phase difference step (16 levels)
        struct Cfg { int S = 32000, nb = 0, nipd = 0, mode = 0, ib0 = 0, fresHz = 0; vector<int> eb; };  // ib0: bands below it are coded by prediction from the downmix plus a coded residual (xHE-AAC style), fresHz is that edge  // nipd: bands (from the lowest) that carry an inter-channel phase difference
        static bool gIpd = true;
        static int gSide = 0;    // encoder: side fill amount written to the parameter header
        static int gDecor = 0;   // encoder: decorrelator type written to the parameter header
        static int gIpdSel = 0;  // encoder: Params::psIpd
        static const double kSide[8] = { 1.0, 0.70, 0.45, 0.25, 0.0, 0.0, 0.0, 0.0 };
        // coherence after shrinking the uncorrelated part to kSide[s] (the sign of rho is kept; levels are renormalised by the caller)
        static double sideRho(double rho, int s) { if (!s) return rho; const double u = kSide[s & 7] * std::sqrt(std::max(0.0, 1.0 - rho * rho)); return (rho < 0 ? -1.0 : 1.0) * std::sqrt(std::max(0.0, 1.0 - u * u)); }
        static int gDetail = 0;  // encoder: 0 normal, 1 less data, 2 least data (parameter period, hysteresis and band count; the stream header carries what the decoder needs)
        static const double kHy[3] = { 0.75, 1.1, 1.5 }; static const int kPer[3] = { 4, 6, 8 };
        static int gPerOv = 0; static double gHyOv = -1;  // developer overrides (-psper, -pshy)
        static void setDetail(int d) { gDetail = std::min(2, std::max(0, d)); gPer = gPerOv > 0 ? gPerOv : kPer[gDetail]; }
        static int modeFor() { return gDetail >= 2 ? 1 : 0; }
        static Cfg cfgFor(int S, int mode = 0, int fres = 0, int ipdHz = 2000) {
            static const int hz[] = { 150, 300, 450, 600, 800, 1000, 1250, 1550, 1900, 2300, 2800, 3400, 4200, 5200, 6500, 8000, 10000, 13000, 16000 };
            Cfg c; c.S = S; c.eb.push_back(0);
            int hi = 0; for (int h : hz) { if (mode >= 1 && (hi++ & 1) == 0) continue; if (h >= S / 2 - 500) break; const int k = (int)std::lround((double)h * NFFT / S); if (k > c.eb.back()) c.eb.push_back(k); }
            c.eb.push_back(NFFT / 2 + 1); c.nb = (int)c.eb.size() - 1; c.mode = mode;
            if (fres > 0) { while (c.ib0 + 1 < c.nb && (double)c.eb[(size_t)c.ib0 + 1] * S / NFFT <= fres + 1.0) c.ib0++; c.fresHz = c.ib0 ? (int)std::lround((double)c.eb[(size_t)c.ib0] * S / NFFT) : 0; }
            for (int b = 0; b < c.nb; b++) if ((double)c.eb[(size_t)b] * S / NFFT < (double)ipdHz) c.nipd = b + 1;
            return c;
        }
        struct Spec { vector<vector<float>> re, im; };
        static long nFrames(long n) { return (n + HOP - 1) / HOP + 1; }
        static void stft(const vector<float>& x, Spec& s) {
            const long n = (long)x.size(), nF = nFrames(n); s.re.assign((size_t)nF, vector<float>(NFFT / 2 + 1)); s.im = s.re;
            vector<double> re(NFFT), im(NFFT), w(NFFT); for (int i = 0; i < NFFT; i++) w[i] = std::sin(3.14159265358979323846 * (i + 0.5) / NFFT);
            for (long f = 0; f < nF; f++) {
                for (int i = 0; i < NFFT; i++) { const long q = (f - 1) * HOP + i; re[i] = q >= 0 && q < n ? x[(size_t)q] * w[i] : 0.0; im[i] = 0.0; }
                bwe::fft(re, im, false);
                for (int k = 0; k <= NFFT / 2; k++) { s.re[(size_t)f][(size_t)k] = (float)re[k]; s.im[(size_t)f][(size_t)k] = (float)im[k]; }
            }
        }
        struct Q { long K = 0; int per = 4; bool hasIpd = false; int side = 0, decor = 0; vector<vector<int>> iid, icc, ipd, alr, ali; };  // alr/ali: prediction coefficient of S = (L-R)/2 from M, tenths, bands below ib0  // ipd index 0..7 = multiples of pi/4 (phase of L relative to R)  // iid index -20..20 (x 1 dB... see below: 2 dB steps, range +-20 steps clipped to +-10 on analysis), icc index 0..6
        static long nSets(long n, int per) { return (nFrames(n) - 1 + per / 2) / per + 1; }
        static Q analyse(const vector<float>& l, const vector<float>& r, const Cfg& c) {
            const long n = (long)std::min(l.size(), r.size()); Spec A, B; stft(vector<float>(l.begin(), l.begin() + n), A); stft(vector<float>(r.begin(), r.begin() + n), B);
            Q q; q.per = gPer; q.K = nSets(n, q.per); const size_t nb = (size_t)c.nb;
            vector<vector<double>> el((size_t)q.K, vector<double>(nb, 0.0)), er = el, xc = el, xq = el, mm = el, smr = el, smi = el;
            for (long f = 0; f < nFrames(n); f++) {
                const long k = std::min(q.K - 1, (f + gPer / 2) / gPer);
                for (int b = 0; b < c.nb; b++) for (int j = c.eb[(size_t)b]; j < c.eb[(size_t)b + 1]; j++) {
                    const double a0 = A.re[(size_t)f][(size_t)j], a1 = A.im[(size_t)f][(size_t)j], b0 = B.re[(size_t)f][(size_t)j], b1 = B.im[(size_t)f][(size_t)j];
                    el[(size_t)k][(size_t)b] += a0 * a0 + a1 * a1; er[(size_t)k][(size_t)b] += b0 * b0 + b1 * b1; xc[(size_t)k][(size_t)b] += a0 * b0 + a1 * b1; xq[(size_t)k][(size_t)b] += a1 * b0 - a0 * b1;
                    if (b < c.ib0) { const double mr = 0.5 * (a0 + b0), mi = 0.5 * (a1 + b1), sr = 0.5 * (a0 - b0), si = 0.5 * (a1 - b1); mm[(size_t)k][(size_t)b] += mr * mr + mi * mi; smr[(size_t)k][(size_t)b] += sr * mr + si * mi; smi[(size_t)k][(size_t)b] += si * mr - sr * mi; }
                }
            }
            q.iid.assign((size_t)q.K, vector<int>(nb, 0)); q.icc = q.iid; q.ipd = q.iid; q.alr = q.iid; q.ali = q.iid; q.hasIpd = gIpd && gIpdSel != 2;
            const double hy = gHyOv >= 0 ? gHyOv : kHy[std::min(2, std::max(0, gDetail))], PI = 3.14159265358979323846;
            vector<int> pi((size_t)nb, 0), pc((size_t)nb, 0), pp((size_t)nb, 0), par((size_t)nb, 0), pai((size_t)nb, 0);  // previous set's indices: a parameter keeps its value until the measurement has moved clearly away from it (hysteresis), which keeps the delta symbols at zero
            for (long k = 0; k < q.K; k++) for (int b = 0; b < c.nb; b++) {
                const size_t kb = (size_t)b;
                if (b < c.ib0) {  // prediction band: complex coefficient S ~ alpha M
                    const double d2 = mm[(size_t)k][kb];
                    if (d2 > 1e-2 * (c.eb[kb + 1] - c.eb[kb])) {
                        const double vr = std::max(-10.0, std::min(10.0, 10.0 * smr[(size_t)k][kb] / d2)), vi = std::max(-10.0, std::min(10.0, 10.0 * smi[(size_t)k][kb] / d2));
                        if (std::fabs(vr - par[kb]) >= hy) par[kb] = (int)std::lround(vr);
                        if (std::fabs(vi - pai[kb]) >= hy) pai[kb] = (int)std::lround(vi);
                    }
                    q.alr[(size_t)k][kb] = par[kb]; q.ali[(size_t)k][kb] = pai[kb]; continue;
                }
                const double e1 = el[(size_t)k][kb], e2 = er[(size_t)k][kb], x = xc[(size_t)k][kb];
                if (e1 + e2 >= 1e-2 * (c.eb[kb + 1] - c.eb[kb])) {
                    const double eps = 1e-6 * (e1 + e2) + 1e-9;
                    const double vi = std::max(-10.0, std::min(10.0, 10.0 * std::log10((e1 + eps) / (e2 + eps)) / 2.0));
                    if (std::fabs(vi - pi[kb]) >= hy) pi[kb] = (int)std::lround(vi);
                    const double xi = xq[(size_t)k][kb], den = std::sqrt((e1 + eps) * (e2 + eps)), mag = std::sqrt(x * x + xi * xi) / den;
                    if (q.hasIpd && (b >= c.ib0 && b < c.nipd) && mag <= 0.25) pp[kb] = 0;  // no reliable angle: do not keep an old one, which could sit near 180 degrees
                    if (q.hasIpd && (b >= c.ib0 && b < c.nipd) && mag > 0.25) {
                        const double ang = std::atan2(xi, x); double dd = ang - pp[kb] * PHS; dd = std::atan2(std::sin(dd), std::cos(dd));
                        if (std::fabs(dd) >= hy * PHS * (mag > 0.6 ? 1.0 : 1.5)) pp[kb] = (int)std::lround(ang / PHS) & 15;
                    }
                    const double pa = pp[kb] * PHS, rho = (q.hasIpd && (b >= c.ib0 && b < c.nipd)) ? std::min(1.0, mag) : std::max(0.0, std::min(1.0, (x * std::cos(pa) + xi * std::sin(pa)) / den)); int bi = 0;  // with a phase difference sent, the coherence is the magnitude: a small phase error must not be paid for with decorrelated (diffuse) sound
                    for (int j = 1; j < 8; j++) if (std::fabs(kRho[j] - rho) < std::fabs(kRho[bi] - rho)) bi = j;
                    const double dcur = std::fabs(kRho[pc[kb]] - rho), dnew = std::fabs(kRho[bi] - rho);
                    if (bi != pc[kb] && dcur - dnew > 0.06 * hy * 2.0) pc[kb] = bi;  // ICC steps are 0.1-0.25 wide
                }
                q.iid[(size_t)k][kb] = pi[kb]; q.icc[(size_t)k][kb] = pc[kb]; q.ipd[(size_t)k][kb] = (q.hasIpd && (b >= c.ib0 && b < c.nipd)) ? pp[kb] : 0;
            }
            return q;
        }
        static vector<uint8_t> pack(const Q& q, const Cfg& c) {
            RC rc; rc.encoding = true; AModel<41> im[4]; AModel<15> cm[4]; AModel<16> pm[4]; AModel<41> am[4];
            vector<int> par((size_t)c.nb, 0), pai((size_t)c.nb, 0), tar((size_t)c.nb, 1), tai((size_t)c.nb, 1);
            vector<int> pi((size_t)c.nb, 0), pc((size_t)c.nb, 0), pp((size_t)c.nb, 0), ti((size_t)c.nb, 1), tc((size_t)c.nb, 1), tp((size_t)c.nb, 1);  // t*: the band's last delta was zero (temporal context)
            for (long k = 0; k < q.K; k++) {
                int zi = 1, zc = 1, zp = 1;
                for (int b = 0; b < c.nb; b++) {
                    if (b < c.ib0) { const size_t kb = (size_t)b; const int dr = q.alr[(size_t)k][kb] - par[kb], di2 = q.ali[(size_t)k][kb] - pai[kb]; rc.sym(am[tar[kb]], dr + 20); rc.sym(am[2 + tai[kb]], di2 + 20); tar[kb] = dr == 0; tai[kb] = di2 == 0; par[kb] = q.alr[(size_t)k][kb]; pai[kb] = q.ali[(size_t)k][kb]; continue; }
                    if (q.hasIpd && (b >= c.ib0 && b < c.nipd)) { const int dp = ((q.ipd[(size_t)k][(size_t)b] - pp[(size_t)b] + 24) & 15) - 8; rc.sym(pm[zp + 2 * tp[(size_t)b]], dp + 8); zp = dp == 0; tp[(size_t)b] = zp; pp[(size_t)b] = q.ipd[(size_t)k][(size_t)b]; }
                    const int di = q.iid[(size_t)k][(size_t)b] - pi[(size_t)b], dc = q.icc[(size_t)k][(size_t)b] - pc[(size_t)b];
                    rc.sym(im[zi + 2 * ti[(size_t)b]], di + 20); rc.sym(cm[zc + 2 * tc[(size_t)b]], dc + 7); zi = di == 0; zc = dc == 0; ti[(size_t)b] = zi; tc[(size_t)b] = zc; pi[(size_t)b] = q.iid[(size_t)k][(size_t)b]; pc[(size_t)b] = q.icc[(size_t)k][(size_t)b];
                }
            }
            rc.e.finish(); vector<uint8_t> out(1, (uint8_t)(gPer | (gIpdSel == 1 ? 0 : 32))); out.push_back((uint8_t)((q.hasIpd ? 1 : 0) | (c.mode << 1) | ((gSide & 7) << 3) | ((gDecor & 3) << 6))); out.push_back((uint8_t)((c.fresHz + 99) / 100)); out.insert(out.end(), rc.e.buf.begin() + 1, rc.e.buf.end()); return out;
        }
        static int hdrIpdHz(const uint8_t* d, size_t n) { return n >= 1 && (d[0] & 32) ? 2000 : 6000; }
        static int hdrMode(const uint8_t* d, size_t n, int ver) { return ver >= 2 && n >= 2 ? (d[1] >> 1) & 3 : 0; }
        static int hdrFres(const uint8_t* d, size_t n, int ver) { return ver >= 5 && n >= 3 ? d[2] * 100 : 0; }
        static bool unpack(const uint8_t* d, size_t nbytes, long n, const Cfg& c, Q& q, int ver) {
            if (nbytes < 3 || (d[0] & ~32) < 1 || (d[0] & ~32) > 16) return false; q.per = d[0] & ~32;
            const size_t hl = ver >= 5 ? 3 : ver >= 2 ? 2 : 1; q.hasIpd = ver >= 2 && (d[1] & 1); q.side = ver >= 2 ? std::min(5, (d[1] >> 3) & 7) : 0; q.decor = ver >= 2 ? std::min(2, d[1] >> 6) : 0;
            RC rc; rc.encoding = false; vector<uint8_t> body(1, 0); body.insert(body.end(), d + hl, d + nbytes); rc.d.init(body.data(), body.size());
            AModel<41> im[4]; AModel<15> cm[4]; AModel<16> pm[4]; AModel<41> am[4]; q.K = nSets(n, q.per); q.iid.assign((size_t)q.K, vector<int>((size_t)c.nb, 0)); q.icc = q.iid; q.ipd = q.iid; q.alr = q.iid; q.ali = q.iid;
            vector<int> par((size_t)c.nb, 0), pai((size_t)c.nb, 0), tar((size_t)c.nb, 1), tai((size_t)c.nb, 1);
            vector<int> pi((size_t)c.nb, 0), pc((size_t)c.nb, 0), pp((size_t)c.nb, 0), ti((size_t)c.nb, 1), tc((size_t)c.nb, 1), tp((size_t)c.nb, 1);
            for (long k = 0; k < q.K; k++) {
                int zi = 1, zc = 1, zp = 1;
                for (int b = 0; b < c.nb; b++) {
                    if (b < c.ib0) { const size_t kb = (size_t)b; const int dr = rc.sym(am[tar[kb]], 0) - 20, di2 = rc.sym(am[2 + tai[kb]], 0) - 20; tar[kb] = dr == 0; tai[kb] = di2 == 0; par[kb] = std::max(-10, std::min(10, par[kb] + dr)); pai[kb] = std::max(-10, std::min(10, pai[kb] + di2)); q.alr[(size_t)k][kb] = par[kb]; q.ali[(size_t)k][kb] = pai[kb]; continue; }
                    if (q.hasIpd && (b >= c.ib0 && b < c.nipd)) { const int dp = rc.sym(pm[zp + 2 * tp[(size_t)b]], 0) - 8; zp = dp == 0; tp[(size_t)b] = zp; pp[(size_t)b] = (pp[(size_t)b] + dp) & 15; q.ipd[(size_t)k][(size_t)b] = pp[(size_t)b]; }
                    const int di = rc.sym(im[zi + 2 * ti[(size_t)b]], 0) - 20, dc = rc.sym(cm[zc + 2 * tc[(size_t)b]], 0) - 7; zi = di == 0; zc = dc == 0; ti[(size_t)b] = zi; tc[(size_t)b] = zc;
                    pi[(size_t)b] = std::max(-10, std::min(10, pi[(size_t)b] + di)); pc[(size_t)b] = std::max(0, std::min(7, pc[(size_t)b] + dc));
                    q.iid[(size_t)k][(size_t)b] = pi[(size_t)b]; q.icc[(size_t)k][(size_t)b] = pc[(size_t)b];
                }
            }
            return true;
        }
        // phase difference of band b in STFT frame f: the sets' angles interpolated on the unit circle (shared by the encoder's downmix and the decoder's upmix)
        static double ipdAt(const Q& q, long f, int b) {
            if (!q.hasIpd) return 0.0;
            const double pos = (double)f / q.per; long k0 = (long)std::floor(pos); const double fr = pos - k0; k0 = std::min(q.K - 1, std::max(0L, k0)); const long k1 = std::min(q.K - 1, k0 + 1);
            const double a0 = q.ipd[(size_t)k0][(size_t)b] * PHS, a1 = q.ipd[(size_t)k1][(size_t)b] * PHS;
            return std::atan2((1 - fr) * std::sin(a0) + fr * std::sin(a1), (1 - fr) * std::cos(a0) + fr * std::cos(a1));
        }
        // phase-aligned downmix M = (L e^{-j phi/2} + R e^{+j phi/2}) / 2 per band, so that out-of-phase content does not cancel
        static vector<float> downmix(const vector<float>& l, const vector<float>& r, const Q& q, const Cfg& c) {
            const long n = (long)std::min(l.size(), r.size()), nF = nFrames(n); Spec A, B; stft(vector<float>(l.begin(), l.begin() + n), A); stft(vector<float>(r.begin(), r.begin() + n), B);
            vector<double> o((size_t)n + 2 * NFFT, 0.0), re(NFFT), im(NFFT), w(NFFT); for (int i = 0; i < NFFT; i++) w[i] = std::sin(3.14159265358979323846 * (i + 0.5) / NFFT);
            for (long f = 0; f < nF; f++) {
                std::fill(re.begin(), re.end(), 0.0); std::fill(im.begin(), im.end(), 0.0);
                for (int b = 0; b < c.nb; b++) {
                    const double ph = ipdAt(q, f, b), cs = std::cos(0.5 * ph), sn = std::sin(0.5 * ph);
                    double g = 1.0;  // bands without a phase difference: where the channels oppose each other, make up what the plain sum cancels (at most 6 dB)
                    if (b >= c.nipd && b >= c.ib0) {
                        double e = 0, x = 0, s = 0;
                        for (int j = c.eb[(size_t)b]; j < c.eb[(size_t)b + 1]; j++) { const double a0 = A.re[(size_t)f][(size_t)j], a1 = A.im[(size_t)f][(size_t)j], b0 = B.re[(size_t)f][(size_t)j], b1 = B.im[(size_t)f][(size_t)j]; e += a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1; x += a0 * b0 + a1 * b1; s += (a0 + b0) * (a0 + b0) + (a1 + b1) * (a1 + b1); }
                        if (x < 0 && e > 0) g = std::min(2.0, std::sqrt(e / std::max(s, 1e-12)));
                    }
                    for (int j = c.eb[(size_t)b]; j < c.eb[(size_t)b + 1]; j++) {
                        const double a0 = A.re[(size_t)f][(size_t)j], a1 = A.im[(size_t)f][(size_t)j], b0 = B.re[(size_t)f][(size_t)j], b1 = B.im[(size_t)f][(size_t)j];
                        const double xr = 0.5 * ((a0 * cs + a1 * sn) + (b0 * cs - b1 * sn)), xi = 0.5 * ((a1 * cs - a0 * sn) + (b1 * cs + b0 * sn));
                        re[(size_t)j] = g * xr; im[(size_t)j] = g * xi; if (j > 0 && j < NFFT / 2) { re[(size_t)(NFFT - j)] = g * xr; im[(size_t)(NFFT - j)] = -g * xi; }
                    }
                }
                bwe::fft(re, im, true);
                for (int i = 0; i < NFFT; i++) { const long p = (f - 1) * HOP + i; if (p >= 0 && p < n + NFFT) o[(size_t)p] += re[(size_t)i] / NFFT * w[(size_t)i]; }
            }
            vector<float> m((size_t)n); for (long i = 0; i < n; i++) m[(size_t)i] = (float)o[(size_t)i]; return m;
        }
        static void alphaAt(const Q& q, long f, int b, double& ar, double& ai) {
            const double pos = (double)f / q.per; long k0 = (long)std::floor(pos); const double fr = pos - k0; k0 = std::min(q.K - 1, std::max(0L, k0)); const long k1 = std::min(q.K - 1, k0 + 1);
            ar = 0.1 * ((1 - fr) * q.alr[(size_t)k0][(size_t)b] + fr * q.alr[(size_t)k1][(size_t)b]); ai = 0.1 * ((1 - fr) * q.ali[(size_t)k0][(size_t)b] + fr * q.ali[(size_t)k1][(size_t)b]);
        }
        // S predicted from the (decoded) downmix in the prediction bands, as a time signal: the encoder subtracts it from S before coding the residual
        static vector<float> sPred(const vector<float>& m, const Q& q, const Cfg& c) {
            const long n = (long)m.size(), nF = nFrames(n); Spec X; stft(m, X);
            vector<double> o((size_t)n + 2 * NFFT, 0.0), re(NFFT), im(NFFT), w(NFFT); for (int i = 0; i < NFFT; i++) w[i] = std::sin(3.14159265358979323846 * (i + 0.5) / NFFT);
            for (long f = 0; f < nF; f++) {
                std::fill(re.begin(), re.end(), 0.0); std::fill(im.begin(), im.end(), 0.0);
                for (int b = 0; b < c.ib0; b++) {
                    double ar, ai; alphaAt(q, f, b, ar, ai);
                    for (int j = c.eb[(size_t)b]; j < c.eb[(size_t)b + 1]; j++) { const double x0 = X.re[(size_t)f][(size_t)j], x1 = X.im[(size_t)f][(size_t)j], a = ar * x0 - ai * x1, bb = ar * x1 + ai * x0; re[(size_t)j] = a; im[(size_t)j] = bb; if (j > 0 && j < NFFT / 2) { re[(size_t)(NFFT - j)] = a; im[(size_t)(NFFT - j)] = -bb; } }
                }
                bwe::fft(re, im, true);
                for (int i = 0; i < NFFT; i++) { const long p = (f - 1) * HOP + i; if (p >= 0 && p < n + NFFT) o[(size_t)p] += re[(size_t)i] / NFFT * w[(size_t)i]; }
            }
            vector<float> r((size_t)n); for (long i = 0; i < n; i++) r[(size_t)i] = (float)o[(size_t)i]; return r;
        }
        static vector<float> decor(const vector<float>& x, int S, bool shortTail = false) {  // cascade of three Schroeder all-passes (flat magnitude, frequency dependent delay)
            static const double msLong[3] = { 0.0031, 0.0047, 0.0071 }, msShort[3] = { 0.0008, 0.0014, 0.0023 }; const double* ms = shortTail ? msShort : msLong; vector<float> y = x;
            for (int st = 0; st < 3; st++) {
                const long d = std::max(1L, (long)std::lround(S * ms[st])); const float g = shortTail ? 0.45f : 0.55f; vector<float> z(y.size(), 0.f);
                for (size_t i = 0; i < y.size(); i++) { const float xd = (long)i >= d ? y[i - (size_t)d] : 0.f, zd = (long)i >= d ? z[i - (size_t)d] : 0.f; z[i] = -g * y[i] + xd + g * zd; }
                y.swap(z);
            }
            return y;
        }
        // one STFT frame of the upmix: spectra of M (X), of the decorrelated M (Y) and of the residual (Z, may be null); the two windowed output frames go to fl / fr
        static void upmixFrame(long f, const Q& q, const Cfg& c, const float* Xr, const float* Xi, const float* Yr, const float* Yi, const float* Zr, const float* Zi, double* fl, double* fr_) {
            vector<double> re(NFFT), im(NFFT), w(NFFT); for (int i = 0; i < NFFT; i++) w[i] = std::sin(3.14159265358979323846 * (i + 0.5) / NFFT);
            vector<double> gl((size_t)c.nb), gr((size_t)c.nb), ca((size_t)c.nb), sa((size_t)c.nb), gd((size_t)c.nb), pr((size_t)c.nb), pi_((size_t)c.nb), cph((size_t)c.nb), sph((size_t)c.nb), rg((size_t)c.nb);
            {
                const double pos = (double)f / q.per; long k0 = (long)std::floor(pos); const double fr = pos - k0; k0 = std::min(q.K - 1, std::max(0L, k0)); const long k1 = std::min(q.K - 1, k0 + 1);
                for (int b = 0; b < c.nb; b++) {
                    // decorrelator output made exactly orthogonal to M within the band (removes the level bias that a chance correlation between the two would give), then scaled to M's energy
                    double em = 0, ed = 0, cr = 0, ci = 0;
                    for (int j = c.eb[(size_t)b]; j < c.eb[(size_t)b + 1]; j++) { const double a0 = Xr[(size_t)j], a1 = Xi[(size_t)j], d0 = Yr[(size_t)j], d1 = Yi[(size_t)j]; em += a0 * a0 + a1 * a1; ed += d0 * d0 + d1 * d1; cr += a0 * d0 + a1 * d1; ci += a0 * d1 - a1 * d0; }
                    if (em > 1e-12) { pr[(size_t)b] = cr / em; pi_[(size_t)b] = ci / em; ed -= (cr * cr + ci * ci) / em; }
                    else { pr[(size_t)b] = pi_[(size_t)b] = 0; }
                    gd[(size_t)b] = ed > 1e-9 * (em + 1e-12) && ed > 1e-12 ? std::min(3.0, std::sqrt(em / ed)) : 0.0;
                    const bool hiBand = (double)c.eb[(size_t)b] * c.S / NFFT >= 1800.0, monoHi = q.side == 5 && hiBand;  // side 5: left = right above 2 kHz
                    const double iid = monoHi ? 0.0 : 2.0 * ((1 - fr) * q.iid[(size_t)k0][(size_t)b] + fr * q.iid[(size_t)k1][(size_t)b]);
                    double rho = std::pow((1 - fr) * kRho[q.icc[(size_t)k0][(size_t)b]] + fr * kRho[q.icc[(size_t)k1][(size_t)b]], gRhoExp);
                    if (hiBand) rho = monoHi ? 1.0 : sideRho(rho, q.side);
                    if (!(gNoiseMask & 32)) rho = 1.0;  // parametric stereo fill switched off: nothing invented, each channel keeps its level
                    const double r = std::pow(10.0, iid / 10.0), sc = 2.0 * std::sqrt(r) / (1.0 + r), tot = 4.0 / (1.0 + sc * rho);
                    gl[(size_t)b] = std::sqrt(tot * r / (1.0 + r)); gr[(size_t)b] = std::sqrt(tot / (1.0 + r));
                    const double ph = monoHi ? 0.0 : ipdAt(q, f, b); cph[(size_t)b] = std::cos(0.5 * ph); sph[(size_t)b] = std::sin(0.5 * ph);
                    const double al = 0.5 * std::atan2(std::sqrt(std::max(0.0, 1.0 - rho * rho)), rho); ca[(size_t)b] = std::cos(al); sa[(size_t)b] = std::sin(al);
                }
                // the coded residual follows the mid signal's level: its long blocks spread their noise past the end of a sound, where the mid is already quiet
                std::fill(rg.begin(), rg.end(), 1.0);
                if (Zr) for (int b = 0; b < c.ib0; b++) {
                    double em = 0, ez = 0;
                    for (int j = c.eb[(size_t)b]; j < c.eb[(size_t)b + 1]; j++) { const double a0 = Xr[(size_t)j], a1 = Xi[(size_t)j], z0 = Zr[(size_t)j], z1 = Zi[(size_t)j]; em += a0 * a0 + a1 * a1; ez += z0 * z0 + z1 * z1; }
                    if (ez > 4.0 * em) rg[(size_t)b] = std::sqrt(4.0 * em / ez);
                }
                for (int ch = 0; ch < 2; ch++) {
                    std::fill(re.begin(), re.end(), 0.0); std::fill(im.begin(), im.end(), 0.0);
                    for (int b = 0; b < c.nb; b++) for (int j = c.eb[(size_t)b]; j < c.eb[(size_t)b + 1]; j++) {
                        if (b < c.ib0) {  // prediction band: S = alpha M + residual, L = M + S, R = M - S (no decorrelator)
                            double ar, ai; alphaAt(q, f, b, ar, ai); const double x0 = Xr[(size_t)j], x1 = Xi[(size_t)j];
                            double s0 = ar * x0 - ai * x1, s1 = ar * x1 + ai * x0; if (Zr) { s0 += rg[(size_t)b] * Zr[(size_t)j]; s1 += rg[(size_t)b] * Zi[(size_t)j]; }
                            if (q.side == 5 && (double)j * c.S / NFFT >= 2000.0) s0 = s1 = 0;
                            const double a = ch ? x0 - s0 : x0 + s0, bb = ch ? x1 - s1 : x1 + s1;
                            re[(size_t)j] = a; im[(size_t)j] = bb; if (j > 0 && j < NFFT / 2) { re[(size_t)(NFFT - j)] = a; im[(size_t)(NFFT - j)] = -bb; }
                            continue;
                        }
                        const double g = ch ? gr[(size_t)b] : gl[(size_t)b], sg = ch ? -1.0 : 1.0, dd = sg * sa[(size_t)b] * gd[(size_t)b];
                        const double x0 = Xr[(size_t)j], x1 = Xi[(size_t)j];
                        double y0 = Yr[(size_t)j] - (pr[(size_t)b] * x0 - pi_[(size_t)b] * x1), y1 = Yi[(size_t)j] - (pr[(size_t)b] * x1 + pi_[(size_t)b] * x0), dg = dd;
                        if (q.decor == 2) {  // M turned by 90 degrees, the direction alternating every 8 bins: same level, orthogonal to M, nothing smeared in time
                            const double turn = (j >> 3) & 1 ? -1.0 : 1.0; y0 = -turn * x1; y1 = turn * x0; dg = sg * sa[(size_t)b];
                        }
                        const double a0 = g * (ca[(size_t)b] * x0 + dg * y0), b0 = g * (ca[(size_t)b] * x1 + dg * y1), sp = ch ? -sph[(size_t)b] : sph[(size_t)b];
                        const double a = a0 * cph[(size_t)b] - b0 * sp, bb = a0 * sp + b0 * cph[(size_t)b];  // L is rotated by +phi/2, R by -phi/2
                        re[(size_t)j] = a; im[(size_t)j] = bb; if (j > 0 && j < NFFT / 2) { re[(size_t)(NFFT - j)] = a; im[(size_t)(NFFT - j)] = -bb; }
                    }
                    bwe::fft(re, im, true);
                    double* o = ch ? fr_ : fl;
                    for (int i = 0; i < NFFT; i++) o[i] = re[(size_t)i] / NFFT * w[(size_t)i];
                }
            }
        }
        static void upmix(const vector<float>& m, const Q& q, const Cfg& c, vector<float>& L, vector<float>& R, const vector<float>* res = nullptr) {
            const long n = (long)m.size(), nF = nFrames(n); Spec X, Y, Z; stft(m, X); stft(decor(m, c.S, q.decor == 1), Y); if (res && c.ib0 && (long)res->size() >= n) stft(vector<float>(res->begin(), res->begin() + n), Z);
            vector<double> oL((size_t)n + 2 * NFFT, 0.0), oR = oL, fl(NFFT), fr(NFFT);
            for (long f = 0; f < nF; f++) {
                const bool z = !Z.re.empty();
                upmixFrame(f, q, c, X.re[(size_t)f].data(), X.im[(size_t)f].data(), Y.re[(size_t)f].data(), Y.im[(size_t)f].data(), z ? Z.re[(size_t)f].data() : nullptr, z ? Z.im[(size_t)f].data() : nullptr, fl.data(), fr.data());
                for (int i = 0; i < NFFT; i++) { const long p = (f - 1) * HOP + i; if (p >= 0 && p < n + NFFT) { oL[(size_t)p] += fl[(size_t)i]; oR[(size_t)p] += fr[(size_t)i]; } }
            }
            L.assign((size_t)n, 0.f); R.assign((size_t)n, 0.f); for (long i = 0; i < n; i++) { L[(size_t)i] = (float)oL[(size_t)i]; R[(size_t)i] = (float)oR[(size_t)i]; }
        }
    }  // namespace ps
    static int gPsBytes = 0;
    void ps_noIpd() { ps::gIpd = false; }
    // low-band mono coder for the stereo residual: 0..fcHz through the MDCT core at 8 or 16 kHz
    static int gRO[16] = { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };  // developer overrides of the residual coder (-rcfg key=value,...): pvq rans rdoq n fold nfs pn grp ts env tns vbr spread slope tilt floor
    static int gResEdge = 0, gResFloor = 0, gResFloorShare = 0;  // Params::sideEdge, midFloor and mfShare of the encode in progress
    static int gResBlk = 0;      // Params::resBlk of the encode in progress
    static int gResMul = 0;      // Params::resBits of the encode in progress
    static int gResShare = 100;  // developer: residual rate in % of the nominal share (-rshare)
    static vector<uint8_t> lowEncode(const vector<float>& x, int S, int fcHz, int bitrate, int origSr) {
        const int lowSr = fcHz <= 3800 ? 8000 : fcHz <= 7600 ? 16000 : fcHz <= 14500 && S >= 32000 ? 32000 : std::max(S, 16000);
        const vector<float> x8 = resample(lowpassZP(x, S, fcHz - 50), (double)S, (double)lowSr);
        Params pm; pm.sr = lowSr; pm.nch = 1; pm.bitrate = std::max(1000, bitrate); pm.bwHz = fcHz + 200 < lowSr / 2 ? fcHz + 200 : 0; pm.log2N = (gResBlk == 2 ? 11 : gResBlk == 1 ? 8 : 9) + (lowSr >= 32000 ? 1 : 0);  // long blocks spread the residual's coding noise over 128 to 256 ms, heard as reverb  // long frames (256 ms at 8 kHz) suit the slowly changing side signal; with the finer block-switch sensitivity and the envelope/allocation settings below, the same side quality costs about 25 % fewer bits pm.origSr = origSr; pm.transSens = 200; pm.pitch = 0; pm.envAdapt = 3; pm.slope16 = 16;
        if (gResEdge) {  // side floor: mid floor with coverage up to the chosen edge, pulses allowed all the way there
            static const int kHi[5] = { 1, 1, 2, 4, 5 };
            pm.midFloor = gResFloor > 0 ? gResFloor : 8; pm.midFloorHi = kHi[gResEdge - 1]; pm.mfCover = 1; pm.mfShare = gResFloorShare; pm.pulse100 = std::min(255, (fcHz + 299) / 100);
        }
        if (gRO[2] >= 0) pm.rdoq = gRO[2]; if (gRO[3] >= 0) pm.log2N = gRO[3]; if (gRO[4] >= 0) pm.fold = gRO[4];
        if (gTransDetSens % 10000 == 0) pm.transSens = 0;  // block switching off applies to the residual too
        if (gRO[6] >= 0) pm.pnMix = gRO[6]; if (gRO[8] >= 0) pm.transSens = gRO[8]; if (gRO[9] >= 0) pm.envAdapt = gRO[9]; if (gRO[10] >= 0) { pm.tns = gRO[10] > 0; pm.tnsThr = gRO[10]; }
        if (gRO[11] >= 0) pm.vbrMode = gRO[11]; if (gRO[13] >= 0) pm.slope16 = gRO[13]; if (gRO[14] >= 0) pm.tilt = gRO[14]; if (gRO[15] >= 0) pm.floorQ3 = gRO[15];
        return encodeStream(vector<vector<float>>(1, x8), pm);
    }
    static int gResBytes = 0;
    // "NECP" (ver 5): u32 ver, u32 mono length, u32 parameter length, u32 residual length, mono stream (MDCT + BWE or music mode), parameter stream, residual stream.
    // resLevel 0 = no residual, 1..3 = residual up to 2 / 3 / 5 kHz with 11.5 / 20 / 32 % of the bitrate (prediction of S from M there, xHE-AAC style complex prediction + coded residual)
    template <class EncF, class DecF>
    static vector<uint8_t> psEncodeAll(const vector<float>& l, const vector<float>& r, int S, int origSr, int bitrate, int resLevel, EncF encMono, DecF decMono) {
        static const int kFres[4] = { 0, 2000, 3000, 5000 }, kEdge[5] = { 6500, 8000, 10000, 13000, 16000 }; static const double kShare[4] = { 0, 0.115, 0.20, 0.32 };
        resLevel = std::min(3, std::max(0, resLevel));
        const int edge = resLevel ? gResEdge : 0;  // residual off means off: the side floor only moves the residual's edge
        const size_t n = std::min(l.size(), r.size());
        const ps::Cfg c = ps::cfgFor(S, ps::modeFor(), edge ? std::min(S / 2 - 500, kEdge[edge - 1]) : kFres[resLevel], ps::gIpdSel == 1 ? 6000 : 2000); const ps::Q q = ps::analyse(l, r, c); const vector<float> m = ps::downmix(l, r, q, c); const vector<uint8_t> pb = ps::pack(q, c);
        if (gBweDbg) {
            ps::Q q2; const bool ok = ps::unpack(pb.data(), pb.size(), (long)n, c, q2, 5); long bad = 0, badA = 0; if (ok) for (long k = 0; k < q.K; k++) for (int b = 0; b < c.nb; b++) { if (q.iid[(size_t)k][(size_t)b] != q2.iid[(size_t)k][(size_t)b] || q.icc[(size_t)k][(size_t)b] != q2.icc[(size_t)k][(size_t)b] || q.ipd[(size_t)k][(size_t)b] != q2.ipd[(size_t)k][(size_t)b]) bad++; if (q.alr[(size_t)k][(size_t)b] != q2.alr[(size_t)k][(size_t)b] || q.ali[(size_t)k][(size_t)b] != q2.ali[(size_t)k][(size_t)b]) badA++; }
            std::fprintf(stderr, "ps pack/unpack check: ok %d, mismatching cells %ld (ps) %ld (prediction), ib0 %d, K %ld\n", (int)ok, bad, badA, c.ib0, q.K);
        }
        const double secs = (double)n / S; const int psRate = (int)((pb.size() + 20) * 8.0 / std::max(0.1, secs));
        const int resRate = c.ib0 ? (int)(bitrate * std::min(0.5, kShare[resLevel] * (1.0 + 0.5 * gResMul)) * gResShare / 100.0) : 0;
        const vector<uint8_t> a = encMono(m, std::max(1500, bitrate - psRate - resRate));
        vector<uint8_t> rb;
        const EncStats stMono = gStats; double catMono[CAT_MAX]; std::memcpy(catMono, gCat, sizeof catMono);  // the bit-usage statistics belong to the downmix stream; the residual encode below must not overwrite them
        if (c.ib0) {  // closed loop: the residual is what is left of S after predicting it from the downmix as the decoder will have it
            const vector<float> md = decMono(a); const vector<float> sp = ps::sPred(md, q, c); vector<float> sres(n, 0.f);
            for (size_t i = 0; i < n; i++) sres[i] = 0.5f * (l[i] - r[i]) - (i < sp.size() ? sp[i] : 0.f);
            rb = lowEncode(sres, S, c.fresHz, resRate, origSr);
            gStats = stMono; std::memcpy(gCat, catMono, sizeof catMono);
            if (gBweDbg) {
                const vector<float> rd = bweLow(rb, S, (long)n, false), ref = lowpassZP(sres, S, c.fresHz - 50); double es = 0, ee = 0, em = 0, ep = 0, eo = 0;
                for (size_t i = 0; i < n; i++) { es += (double)ref[i] * ref[i]; ee += (double)(ref[i] - rd[i]) * (ref[i] - rd[i]); const float so = 0.5f * (l[i] - r[i]); eo += (double)so * so; em += (double)md[i] * md[i]; ep += (double)sp[i] * sp[i]; }
                {
                    vector<float> L, R; ps::upmix(md, q, c, L, R, &rd); const vector<float> so = [&] { vector<float> t(n); for (size_t i = 0; i < n; i++) t[i] = 0.5f * (l[i] - r[i]); return lowpassZP(t, S, c.fresHz - 50); }(); vector<float> sd(n); for (size_t i = 0; i < n; i++) sd[i] = 0.5f * (L[i] - R[i]); sd = lowpassZP(sd, S, c.fresHz - 50);
                    double e1 = 0, e2 = 0, e3 = 0; const vector<float> up = lowpassZP(sp, S, c.fresHz - 50); for (size_t i = 0; i < n; i++) { e1 += (double)so[i] * so[i]; e2 += (double)(so[i] - sd[i]) * (so[i] - sd[i]); e3 += (double)(so[i] - up[i] - rd[i]) * (so[i] - up[i] - rd[i]); }
                    std::fprintf(stderr, "ps decoder-in-encoder: S(low) rms %.5f, error of upmix %.5f, error of pred+res %.5f\n", std::sqrt(e1 / n), std::sqrt(e2 / n), std::sqrt(e3 / n));
                }
                std::fprintf(stderr, "ps residual: S rms %.5f, predicted rms %.5f, residual rms %.5f (low-passed), coded residual error %.5f; M rms %.5f; res bytes %zu, kbps %.2f, fres %d\n", std::sqrt(eo / n), std::sqrt(ep / n), std::sqrt(es / n), std::sqrt(ee / n), std::sqrt(em / n), rb.size(), rb.size() * 8.0 / secs / 1000, c.fresHz);
            }
        }
        gPsBytes = (int)pb.size(); gResBytes = (int)rb.size();
        vector<uint8_t> out = { 'N', 'E', 'C', 'P' }; put32(out, 5); put32(out, (u32)a.size()); put32(out, (u32)pb.size()); put32(out, (u32)rb.size());
        out.insert(out.end(), a.begin(), a.end()); out.insert(out.end(), pb.begin(), pb.end()); out.insert(out.end(), rb.begin(), rb.end());
        return out;
    }
    static vector<uint8_t> bweEncodePs(const vector<float>& l, const vector<float>& r, int S, int origSr, int bitrate, float trimDb, bool gcWant, int log2N, int lvl, int bandMode, int fcReq, int resLevel, int& coreBytes, int& bweBytes) {
        return psEncodeAll(l, r, S, origSr, bitrate, resLevel,
            [&](const vector<float>& m, int rate) { return bweEncode(m, S, origSr, rate, trimDb, gcWant, log2N, lvl, bandMode, fcReq, coreBytes, bweBytes); },
            [&](const vector<uint8_t>& a) { vector<float> o; Params q; bweDecode(a, o, q); return o; });
    }

    // stereo MDCT + BWE: Mid = (L+R)/2 and Side = (L-R)/2 are each coded as a mono MDCT + BWE stream ("NECT" = u32 ver 1, u32 mid length, u32 side length, mid stream, side stream).
    // The Side share of the bitrate follows the Side/Mid energy ratio; a Side far below Mid is dropped (the decoder then outputs L = R).
    static vector<uint8_t> bweEncodeStereo(const vector<float>& l, const vector<float>& r, int S, int origSr, int bitrate, float trimDb, bool gcWant, int log2N, int lvl, int bandMode, int fcReq, int stMode, int& coreBytes, int& bweBytes) {
        const size_t n = std::min(l.size(), r.size()); vector<float> m(n), sd(n); double em = 1e-9, es = 0;
        for (size_t i = 0; i < n; i++) { m[i] = 0.5f * (l[i] + r[i]); sd[i] = 0.5f * (l[i] - r[i]); em += (double)m[i] * m[i]; es += (double)sd[i] * sd[i]; }
        const double ratio = es / em;
        const double kk = stMode == 2 ? gStSideK * 1.9 : gStSideK;  // stMode: 0 auto, 1 off (L = R), 2 more Side bits
        double share = stMode == 1 || ratio < gStSideMin ? 0.0 : std::min(stMode == 2 ? 0.5 : 0.4, std::max(0.1, kk * std::sqrt(ratio)));
        int cb1 = 0, bb1 = 0, cb2 = 0, bb2 = 0;
        const int sideRate = (int)(bitrate * share), midRate = bitrate - sideRate;
        vector<uint8_t> a, b; int mr = midRate;
        if (share > 0) b = bweEncode(sd, S, origSr, sideRate, trimDb, gcWant, log2N, lvl, bandMode, fcReq, cb2, bb2, true);
        const double secs = (double)n / S;
        for (int it = 0; it < 2; it++) {  // the Side stream has a floor (core minimum + levels): give the Mid whatever the Side did not use
            if (share > 0) mr = std::max(1000, (int)(bitrate - (b.size() + 16) * 8.0 / std::max(0.1, secs)));
            a = bweEncode(m, S, origSr, mr, trimDb, gcWant, log2N, lvl, bandMode, fcReq, cb1, bb1);
            if (share <= 0 || (a.size() + b.size() + 16) * 8.0 / secs <= bitrate * 1.01) break;
            mr = std::max(1000, mr - (int)((a.size() + b.size() + 16) * 8.0 / secs - bitrate));
            a = bweEncode(m, S, origSr, mr, trimDb, gcWant, log2N, lvl, bandMode, fcReq, cb1, bb1); break;
        }
        coreBytes = cb1 + cb2; bweBytes = bb1 + bb2;
        vector<uint8_t> out = { 'N', 'E', 'C', 'T' }; put32(out, 1); put32(out, (u32)a.size()); put32(out, (u32)b.size());
        out.insert(out.end(), a.begin(), a.end()); out.insert(out.end(), b.begin(), b.end());
        return out;
    }

    // NEC1 header (HDR bytes), shared by decodeStream() and the streaming decoder
    //==HQ-BEGIN
    // ============================================================ HQ mode ("NECH"), 96-512 kbps stereo
    // MDCT with a fixed short block (64, 128, 256 or 512 samples), never switched. Each band carries its energy in fine
    // steps (0.3-1.5 dB) and integer pulses; the decoder scales the pulses to that energy. Every band up to the
    // coded bandwidth that is not digital silence gets real pulses, so there is no folding or bandwidth
    // extension. Coefficients left without a pulse (common at low bitrates) can be noise filled at a level the
    // encoder measures per envelope group and frequency region. 4, 8 or 16 blocks form a superframe; steady blocks may share one envelope. Stereo is
    // Left/Right or Mid/Side per band. The encoder chooses the quantiser step (not stored: the decoder only
    // needs pulses and energies), so the psychoacoustic model can change without breaking old files.
    struct HqOpts {
        int sr = 0;          // codec rate, 40000..96000; 0 = as source
        int log2N = 8;       // block length 2^log2N: 6 = 64 samples .. 9 = 512
        int envStep = 2;     // index into kHqStep (0.5 dB)
        int stereo = 0;      // 0 auto per band, 1 Left/Right, 2 Mid/Side
        int bwCode = 0;      // 0 = 20 kHz, 1 = 24 kHz, 2 = up to Nyquist, 3 = 16 kHz
        int spread = 0;      // 1 = rotate each band of each block so a pulse also reaches its neighbours (less sparse, a bit hazier)
        int bitrate = 192000;
        int fill = 1;        // noise in coefficients without a pulse: 0 off, 1 light, 2 full (streams only store on/off)
        int pulses = 1;      // encoder only: 0 = minimum per envelope group, 1 = in every block, 2 = in every block, denser above 12 kHz
    };
    static inline int hqRegion(double hz) { return hz < 5000 ? 0 : hz < 11000 ? 1 : 2; }  // noise-fill level regions
    static inline int hqBlocks(int log2N) { return log2N >= 8 ? 4 : log2N == 7 ? 8 : 16; }  // blocks per superframe
    static const int kHqMaxBlocks = 16;
    static const double kHqStep[5] = { 0.3, 0.4, 0.5, 1.0, 1.5 };
    static const int kHqHeader = 28;

    struct HqBit { uint16_t a = 32768, b = 32768; uint8_t n = 0; };  // P(1), a fast and a slow estimate
    struct HqCoder {
        bool encoding = false;
        RangeEnc e;
        RangeDec d;
        int bit(HqBit& m, int v) {
            const u32 p1 = ((u32)m.a + m.b) >> 1;
            const u32 P = std::min<u32>(std::max<u32>((65536 - p1) >> 2, 8), 16384 - 8);  // P(0)
            if (encoding) { if (v) e.enc(P, 16384 - P, 16384); else e.enc(0, P, 16384); }
            else { v = d.target(16384) >= P; if (v) d.consume(P, 16384 - P, 16384); else d.consume(0, P, 16384); }
            const int d1 = std::min(m.n + 2, 24), d2 = std::min(m.n + 2, 160), tg = v ? 65535 : 0;
            if (m.n < 255) m.n++;
            m.a = (uint16_t)(m.a + (tg - (int)m.a) / d1); m.b = (uint16_t)(m.b + (tg - (int)m.b) / d2);
            return v;
        }
        u32 raw(u32 v, int bits) {
            u32 res = 0;
            while (bits > 0) {
                const int n = std::min(16, bits); bits -= n;
                u32 c = (v >> bits) & ((1u << n) - 1);
                if (encoding) e.enc(c, 1, 1u << n); else { c = d.target(1u << n); d.consume(c, 1, 1u << n); }
                res = (res << n) | c;
            }
            return res;
        }
    };
    // unsigned integer (up to 2^24): Golomb code with parameter k, long values escape to plain bits
    struct HqUint { HqBit u[20], low[2]; };
    static u32 hqUint(HqCoder& c, HqUint& m, int k, u32 v) {
        const u32 q = c.encoding ? v >> k : 0;
        u32 i = 0;
        while (i < 20 && c.bit(m.u[i], c.encoding ? (i < q) : 0)) i++;
        if (i == 20) return c.raw(v, 24);
        u32 r = 0;
        if (k > 0) {
            const int hi = c.bit(m.low[0], c.encoding ? (v >> (k - 1)) & 1 : 0);
            r = (u32)hi << (k - 1);
            if (k > 1) r |= c.raw(v & ((1u << (k - 1)) - 1), k - 1);
        }
        return (i << k) | r;
    }

    struct HqLayout {
        int N = 256, nb = 0, bins = 0;
        vector<int> e;  // band edges in bins of one block, nb + 1 values
        void build(int sr, int log2N, int bwCode) {
            N = 1 << log2N;
            const double binHz = sr / (2.0 * N);
            const double bw = bwCode == 0 ? 20000.0 : bwCode == 1 ? 24000.0 : bwCode == 3 ? 16000.0 : sr / 2.0;
            bins = std::min(N, (int)std::ceil(bw / binHz - 1e-9));
            e.assign(1, 0);
            while (e.back() < bins) {
                const double f = e.back() * binHz;
                int w = (int)std::lround(0.16 * f / binHz / 2) * 2;
                w = std::min(N / 8, std::max(N >= 256 ? 4 : 2, w));
                int next = e.back() + w;
                if (next > bins - 3) next = bins;
                e.push_back(next);
            }
            nb = (int)e.size() - 1;
        }
    };
    static inline int hqMinPulses(int n) { return std::max(1, n / 8); }
    static inline int hqFloorQ(int step) { return (int)std::lround(-108.0 / kHqStep[step]); }  // at or below: silent band
    static inline int hqTopQ(int step) { return (int)std::lround(40.0 / kHqStep[step]); }

    // adaptive state shared by encoder and decoder (copying it saves a decoder position)
    struct HqModel {
        HqBit split[4], stereo[3], envZero[4], envSign[4];
        HqUint envMag[4];
        HqBit zero[10][4], big[10][4], more[10][4];
        HqUint esc[4];
        HqBit fill[3][8];
        vector<int> prevQ[2];
        int envAvg[2][48] = {};
        int prevStereo = 0;
    };

    // One superframe in either direction. q/ms/y are inputs when encoding and outputs when decoding.
    struct HqFrame {
        int ng = 0, len[kHqMaxBlocks] = {};  // envelope groups and the blocks in each
        vector<int> q[kHqMaxBlocks][2];       // [group][channel][band]: energy index
        vector<uint8_t> ms[kHqMaxBlocks];     // [group][band]
        vector<float> fine[kHqMaxBlocks][2];  // [group][channel][band]: energy minus the index, in steps (-0.5..0.5)
        vector<int> y[2][kHqMaxBlocks];       // [channel][block][bin]: pulses
        uint8_t nf[kHqMaxBlocks][2][3] = {};  // [group][channel][region]: noise level, 0 = none, 1..7 = -18..0 dB
    };

    // the groups of one node of the split tree; encoding reads them from f.len starting at `gi`
    static void hqCodeSplit(HqCoder& c, HqModel& m, HqFrame& f, int size, int depth, int& gi) {
        if (size > 1) {
            const int split = c.bit(m.split[depth], c.encoding ? f.len[gi] < size : 0);
            if (split) { hqCodeSplit(c, m, f, size / 2, depth + 1, gi); hqCodeSplit(c, m, f, size / 2, depth + 1, gi); return; }
        }
        f.len[gi++] = size;
    }
    static void hqCodeFrame(HqCoder& c, HqModel& m, const HqLayout& L, const HqOpts& o, int nch, int sr, HqFrame& f) {
        const int N = L.N, nb = L.nb;
        const int floorQ = hqFloorQ(o.envStep), topQ = hqTopQ(o.envStep);
        const int kBase = o.envStep <= 1 ? 3 : o.envStep == 2 ? 2 : 1;
        const int nBlk = hqBlocks(o.log2N);
        { int gi = 0; hqCodeSplit(c, m, f, nBlk, 0, gi); f.ng = gi; }
        for (int ch = 0; ch < nch; ch++) {
            for (int b = 0; b < nBlk; b++) f.y[ch][b].resize(N, 0);
            if ((int)m.prevQ[ch].size() != nb) m.prevQ[ch].assign(nb, (int)std::lround(-60.0 / kHqStep[o.envStep]));
        }
        const double binHz = sr / (2.0 * N);
        int blk = 0;
        for (int g = 0; g < f.ng; g++) {
            const int len = f.len[g];
            for (int ch = 0; ch < nch; ch++) f.q[g][ch].resize(nb, floorQ);
            for (int ch = 0; ch < nch; ch++) f.fine[g][ch].resize(nb, 0.f);
            f.ms[g].resize(nb, 0);
            if (o.fill) for (int ch = 0; ch < nch; ch++) for (int r = 0; r < 3; r++) {
                int node = 1;
                for (int k = 2; k >= 0; k--) node = node * 2 + c.bit(m.fill[r][node], (f.nf[g][ch][r] >> k) & 1);
                f.nf[g][ch][r] = (uint8_t)(node - 8);
            }
            for (int b = 0; b < nb; b++) {
                if (nch == 2) {
                    if (o.stereo == 0) f.ms[g][b] = (uint8_t)c.bit(m.stereo[m.prevStereo], f.ms[g][b]), m.prevStereo = 1 + f.ms[g][b];
                    else f.ms[g][b] = o.stereo == 2;
                }
                const int n = (L.e[b + 1] - L.e[b]) * len;
                const int fc = L.e[b] * binHz < 1500 ? 0 : L.e[b] * binHz < 5000 ? 1 : L.e[b] * binHz < 11000 ? 2 : 3;
                for (int ch = 0; ch < nch; ch++) {
                    // energy: predicted from the previous group and the band below
                    int pred = m.prevQ[ch][b];
                    if (b > 0) pred += (f.q[g][ch][b - 1] - m.prevQ[ch][b - 1]) / 2;
                    const int ctx = std::min(3, m.envAvg[ch][b] >> (kBase + 3));
                    int diff = c.encoding ? f.q[g][ch][b] - pred : 0;
                    if (!c.bit(m.envZero[ctx], diff == 0)) {
                        const int neg = c.bit(m.envSign[ctx], diff < 0);
                        const int k = std::max(0, std::min(kBase + ctx - 1, 6));
                        const int mag = 1 + (int)hqUint(c, m.envMag[ctx], k, (u32)(std::abs(diff) - 1));
                        diff = neg ? -mag : mag;
                    }
                    else diff = 0;
                    const int q = std::min(topQ, std::max(floorQ, pred + diff));
                    f.q[g][ch][b] = q;
                    m.envAvg[ch][b] = (m.envAvg[ch][b] * 3 + std::min(std::abs(diff), 512) * 8) / 4;
                }
                // pulses, block by block
                for (int ch = 0; ch < nch; ch++) {
                    if (f.q[g][ch][b] <= floorQ) {
                        for (int s = 0; s < len; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++) f.y[ch][blk + s][i] = 0;
                        continue;
                    }
                    long long sum = 0;  // long: damaged files can decode huge pulses
                    for (int s = 0; s < len; s++) {
                        int* y = f.y[ch][blk + s].data();
                        const int* pv = (blk + s > 0) ? f.y[ch][blk + s - 1].data() : nullptr;
                        for (int i = L.e[b]; i < L.e[b + 1]; i++) {
                            const int a1 = i > 0 ? std::abs(y[i - 1]) : 0, a2 = i > 1 ? std::abs(y[i - 2]) : 0;
                            const int p0 = pv ? std::abs(pv[i]) : 0, p1 = pv && i + 1 < L.e[b + 1] ? std::abs(pv[i + 1]) : 0;  // (stays inside the band: the next one is not decoded yet)
                            const int nbh = 2 * a1 + a2 + p0 + p1;
                            const int cx = nbh < 5 ? nbh : nbh < 7 ? 5 : nbh < 10 ? 6 : nbh < 16 ? 7 : nbh < 32 ? 8 : 9;
                            int v = c.encoding ? y[i] : 0, a = std::abs(v);
                            const int last = (i == L.e[b + 1] - 1 && s == len - 1 && sum == 0);  // the band cannot be empty
                            const int nz = last ? 1 : c.bit(m.zero[cx][fc], a != 0);
                            if (!nz) { y[i] = 0; continue; }
                            const int neg = (int)c.raw(v < 0, 1);
                            int mag = 1;
                            if (c.bit(m.big[cx][fc], a > 1)) {
                                mag = 2;
                                if (c.bit(m.more[cx][fc], a > 2)) {
                                    const int k = nbh < 8 ? 0 : nbh < 24 ? 1 : nbh < 64 ? 3 : nbh < 256 ? 5 : 7;
                                    mag = 3 + (int)hqUint(c, m.esc[fc], k, (u32)(a - 3));
                                }
                            }
                            y[i] = neg ? -mag : mag;
                            sum += mag;
                        }
                    }
                    // densely coded bands: extra bits place the energy inside its step, so quality is not capped by the step
                    int fb = 0;
                    for (long long t = sum / n; t >= 2 && fb < 7; t >>= 1) fb++;
                    if (fb) {
                        const int cells = 1 << fb;
                        const u32 idx = c.raw(c.encoding ? (u32)std::min(cells - 1, std::max(0, (int)std::floor((f.fine[g][ch][b] + 0.5f) * cells))) : 0, fb);
                        f.fine[g][ch][b] = (idx + 0.5f) / cells - 0.5f;
                    }
                    else f.fine[g][ch][b] = 0.f;
                }
            }
            for (int ch = 0; ch < nch; ch++) m.prevQ[ch] = f.q[g][ch];
            blk += len;
        }
    }

    static vector<float> hqWindow(int N) {  // Vorbis power-complementary window, 2N samples
        vector<float> w(2 * N);
        for (int i = 0; i < 2 * N; i++) { const double s = detSin(kPi * (i + 0.5) / (2 * N)); w[i] = (float)detSin(kPi / 2 * s * s); }
        return w;
    }

    static void hqPut32(vector<uint8_t>& o, u32 v) { for (int i = 0; i < 4; i++) o.push_back((uint8_t)(v >> (8 * i))); }
    static u32 hqGet32(const uint8_t* p) { return p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }

    // pulse spreading: an orthonormal chain of small rotations (CELT's), weaker the more pulses `k` there are and
    // off when half the band or more is filled; dir = +1 before quantising, -1 to undo it
    static void hqRot(float* x, int n, long long k, int dir) {
        if (k <= 0 || 2 * k >= n) return;
        const float gain = (float)n / (n + 7.0f * k), theta = 0.5f * gain * gain;
        const float c = (float)detCos(0.5f * (float)kPi * theta), s = (float)detSin(0.5f * (float)kPi * theta);
        int st = 1;
        while (st * st + st < n) st++;
        st = std::max(1, st - 1);
        auto turn = [&](int d, float cc, float ss) {
            for (int i = 0; i < n - d; i++) { const float a = x[i], b = x[i + d]; x[i + d] = cc * b - ss * a; x[i] = cc * a + ss * b; }
            for (int i = n - 2 * d - 1; i >= 0; i--) { const float a = x[i], b = x[i + d]; x[i + d] = cc * b - ss * a; x[i] = cc * a + ss * b; }
            };
        if (dir > 0) { if (st > 1) turn(st, s, c); turn(1, c, s); }
        else { turn(1, c, -s); if (st > 1) turn(st, s, -c); }
    }

    // ---- decoder: one superframe per call; a copy of the object is a restart point
    struct HqDecoder {
        std::shared_ptr<const vector<uint8_t>> data;
        HqOpts o; HqLayout L; HqModel m; HqCoder c;
        int nch = 0, sr = 0, origSr = 0;
        u32 len = 0;
        long done = 0, frameNo = 0;
        vector<float> win, ov[2];
        bool open(const vector<uint8_t>& in) {
            if (in.size() < (size_t)kHqHeader + 1 || std::memcmp(in.data(), "NECH", 4) != 0 || hqGet32(&in[4]) != 2) return false;
            sr = (int)hqGet32(&in[8]); nch = (int)hqGet32(&in[12]); len = hqGet32(&in[16]); origSr = (int)hqGet32(&in[20]);
            o.sr = sr; o.log2N = in[24]; o.envStep = in[25]; o.stereo = in[26] & 15; o.fill = (in[26] >> 4) & 1; o.spread = in[26] >> 5; o.bwCode = in[27];
            if (sr < 8000 || sr > 192000 || nch < 1 || nch > 2 || o.log2N < 6 || o.log2N > 9 || o.envStep > 4 || o.stereo > 2 || o.spread > 1 || o.bwCode > 3 || len > (1u << 29)) return false;
            vector<uint8_t> body(1, 0); body.insert(body.end(), in.begin() + kHqHeader, in.end());
            data = std::make_shared<const vector<uint8_t>>(std::move(body));
            L.build(sr, o.log2N, o.bwCode);
            if (L.nb > 48) return false;
            c.encoding = false; c.d.init(data->data(), data->size());
            win = hqWindow(L.N);
            for (int ch = 0; ch < nch; ch++) ov[ch].assign(L.N, 0.f);
            return true;
        }
        // appends the next decoded samples to out[0..nch-1]; false at the end
        bool next(vector<vector<float>>& out) {
            const int N = L.N;
            out.assign(nch, vector<float>());
            if (done >= (long)len) return false;
            HqFrame f;
            hqCodeFrame(c, m, L, o, nch, sr, f);
            const int floorQ = hqFloorQ(o.envStep);
            const double step = kHqStep[o.envStep];
            const int nBlk = hqBlocks(o.log2N);
            vector<float> X[2][kHqMaxBlocks];
            for (int ch = 0; ch < nch; ch++) for (int s = 0; s < nBlk; s++) X[ch][s].assign(N, 0.f);
            int blk = 0;
            for (int g = 0; g < f.ng; g++) {
                const int gl = f.len[g];
                for (int b = 0; b < L.nb; b++) {
                    const int n = (L.e[b + 1] - L.e[b]) * gl;
                    for (int ch = 0; ch < nch; ch++) {
                        if (f.q[g][ch][b] <= floorQ) continue;
                        double yy = 0;
                        for (int s = 0; s < gl; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++) yy += (double)f.y[ch][blk + s][i] * f.y[ch][blk + s][i];
                        if (yy <= 0) continue;
                        const double E = detPow10((f.q[g][ch][b] + f.fine[g][ch][b]) * step / 10);  // per coefficient
                        // noise in the empty coefficients takes its share of the band energy, the pulses get the rest
                        const int lv = o.fill ? f.nf[g][ch][hqRegion(0.5 * (L.e[b] + L.e[b + 1]) * sr / (2.0 * N))] : 0;
                        int zeros = 0;
                        if (lv) for (int s = 0; s < gl; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++) zeros += f.y[ch][blk + s][i] == 0;
                        double g2 = lv ? detPow10((3 * lv - 21) / 10.0) : 0.0;
                        if (zeros && g2 * zeros > 0.6 * n) g2 = 0.6 * n / zeros;
                        const float gain = (float)std::sqrt(E * (n - g2 * zeros) / yy), noise = (float)std::sqrt(g2 * E);
                        for (int s = 0; s < gl; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++) {
                            const int v = f.y[ch][blk + s][i];
                            if (v || !zeros) { X[ch][blk + s][i] = gain * v; continue; }
                            // sign from the position, so seeking and re-decoding give the same samples
                            u32 h = (u32)(frameNo * nBlk + blk + s) * 0x9E3779B1u ^ (u32)(i * 2 + ch) * 0x85EBCA77u;
                            h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 13;
                            X[ch][blk + s][i] = (h & 0x10000) ? noise : -noise;
                        }
                    }
                    if (o.spread) for (int ch = 0; ch < nch; ch++) {
                        if (f.q[g][ch][b] <= floorQ) continue;
                        for (int s = 0; s < gl; s++) {
                            long long k = 0;
                            for (int i = L.e[b]; i < L.e[b + 1]; i++) k += std::abs((long long)f.y[ch][blk + s][i]);
                            hqRot(&X[ch][blk + s][L.e[b]], L.e[b + 1] - L.e[b], k, -1);
                        }
                    }
                    if (nch == 2 && f.ms[g][b]) {
                        const float r = 0.70710678f;
                        for (int s = 0; s < gl; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++) {
                            const float mm = X[0][blk + s][i], ss = X[1][blk + s][i];
                            X[0][blk + s][i] = (mm + ss) * r; X[1][blk + s][i] = (mm - ss) * r;
                        }
                    }
                }
                blk += gl;
            }
            MDCT mdct; mdct.init(N);
            vector<float> t(2 * N);
            for (int s = 0; s < nBlk; s++) {
                const bool emit = !(frameNo == 0 && s == 0);  // the first block is the encoder's lead-in
                long take = emit ? std::min<long>(N, (long)len - done) : 0;
                for (int ch = 0; ch < nch; ch++) {
                    mdct.inverse(X[ch][s].data(), t.data());
                    for (int i = 0; i < 2 * N; i++) t[i] *= win[i];
                    for (int i = 0; i < take; i++) out[ch].push_back(ov[ch][i] + t[i]);
                    for (int i = 0; i < N; i++) ov[ch][i] = t[N + i];
                }
                done += take;
            }
            frameNo++;
            return true;
        }
    };

    static bool hqDecode(const vector<uint8_t>& in, vector<vector<float>>& out, int& sr, int& origSr, int* bits = nullptr) {
        if (bits) *bits = 16;
        HqDecoder d;
        if (!d.open(in)) return false;
        sr = d.sr; origSr = d.origSr;
        out.assign(d.nch, vector<float>());
        vector<vector<float>> part;
        while (d.next(part)) for (int ch = 0; ch < d.nch; ch++) out[ch].insert(out[ch].end(), part[ch].begin(), part[ch].end());
        return true;
    }

    // ---- encoder
    struct HqAnalysis {  // the transform and the choices that do not depend on the bitrate
        HqOpts o; HqLayout L; int nch = 1; long blocks = 0;
        vector<float> X[2];        // blocks * N coefficients (L/R)
        vector<uint8_t> glen;      // per block: blocks in the group that starts here (0 inside a group)
    };

    static void hqAnalyse(HqAnalysis& a, const vector<vector<float>>& pcm, const HqOpts& o) {
        a.o = o; a.nch = (int)std::min<size_t>(2, pcm.size());
        a.L.build(o.sr, o.log2N, o.bwCode);
        const int N = a.L.N;
        const long len = (long)pcm[0].size();
        const int nBlk = hqBlocks(o.log2N);
        a.blocks = ((len + N + N - 1) / N + nBlk - 1) / nBlk * nBlk;
        MDCT mdct; mdct.init(N);
        const vector<float> win = hqWindow(N);
        vector<float> t(2 * N);
        for (int ch = 0; ch < a.nch; ch++) {
            a.X[ch].assign((size_t)a.blocks * N, 0.f);
            for (long s = 0; s < a.blocks; s++) {
                for (int i = 0; i < 2 * N; i++) { const long p = (s - 1) * N + i; t[i] = (p >= 0 && p < len) ? pcm[ch][p] * win[i] : 0.f; }
                mdct.forward(t.data(), &a.X[ch][(size_t)s * N]);
            }
        }
        // grouping: the longest tree nodes whose energies stay close to their common level. 256 and 512 look at
        // every band; the tiny blocks look at a few wide bands, because single narrow bands flutter from block to block.
        a.glen.assign((size_t)a.blocks, 0);
        const int nb = a.L.nb;
        vector<int> edge(a.L.e);
        if (o.log2N < 8) {
            const double hz[] = { 1500, 3000, 6000, 10000, 15000 }, binHz = o.sr / (2.0 * N);
            edge.assign(1, 0);
            for (double h : hz) { const int k = (int)std::lround(h / binHz); if (k > edge.back() && k < a.L.bins) edge.push_back(k); }
            edge.push_back(a.L.bins);
        }
        const int ne = (int)edge.size() - 1;
        vector<float> E((size_t)nBlk * a.nch * ne);
        for (long F = 0; F < a.blocks / nBlk; F++) {
            for (int s = 0; s < nBlk; s++) for (int ch = 0; ch < a.nch; ch++) for (int b = 0; b < ne; b++) {
                double v = 0; for (int i = edge[b]; i < edge[b + 1]; i++) { const float x = a.X[ch][(size_t)(nBlk * F + s) * N + i]; v += x * x; }
                E[(size_t)(s * a.nch + ch) * ne + b] = (float)(v / (edge[b + 1] - edge[b]) + 1e-9);
            }
            const double devMax = o.log2N >= 8 ? 2.6 : 5.0, riseMax = o.log2N >= 8 ? 6.0 : 10.0;
            for (int s0 = 0; s0 < nBlk;) {
                int gl = nBlk;
                for (; gl > 1; gl /= 2) {
                    if (s0 % gl) continue;
                    double dev = 0, rise = 0; int cnt = 0;
                    for (int ch = 0; ch < a.nch; ch++) for (int b = 0; b < ne; b++) {
                        double mean = 0; for (int s = s0; s < s0 + gl; s++) mean += E[(size_t)(s * a.nch + ch) * ne + b];
                        mean /= gl;
                        double hi = 0;
                        for (int s = s0; s < s0 + gl; s++) {
                            const double d = 10 * std::log10(E[(size_t)(s * a.nch + ch) * ne + b] / mean);
                            dev += std::fabs(d); cnt++; hi = std::max(hi, -d);
                        }
                        rise += hi;
                    }
                    if (dev / cnt <= devMax && rise / (a.nch * ne) <= riseMax) break;  // no level step would be smeared
                }
                a.glen[(size_t)(F * nBlk + s0)] = (uint8_t)gl;
                s0 += gl;
            }
        }
        (void)nb;
    }

    // encodes everything at one quality: `off` is the quantiser step in dB (lower = more bits)
    static vector<uint8_t> hqEncodeAt(const HqAnalysis& a, double off, long len, int origSr) {
        const HqOpts& o = a.o; const HqLayout& L = a.L;
        const int N = L.N, nb = L.nb, nch = a.nch;
        const int floorQ = hqFloorQ(o.envStep), topQ = hqTopQ(o.envStep);
        const double step = kHqStep[o.envStep], binHz = o.sr / (2.0 * N);
        HqModel m;
        HqCoder c; c.encoding = true;
        HqFrame f;
        vector<float> C[2];  // one group-band, after the stereo choice
        const int nBlk = hqBlocks(o.log2N);
        for (long F = 0; F < a.blocks / nBlk; F++) {
            f.ng = 0;
            for (int s = 0; s < nBlk; s += f.len[f.ng++]) f.len[f.ng] = a.glen[(size_t)(F * nBlk + s)];
            for (int ch = 0; ch < nch; ch++) for (int s = 0; s < nBlk; s++) f.y[ch][s].assign(N, 0);
            int blk = 0;
            for (int g = 0; g < f.ng; g++) {
                const int gl = f.len[g];
                for (int ch = 0; ch < nch; ch++) { f.q[g][ch].assign(nb, floorQ); f.fine[g][ch].assign(nb, 0.f); }
                f.ms[g].assign(nb, 0);
                vector<double> lvl[2];
                for (int ch = 0; ch < nch; ch++) lvl[ch].assign(nb, -120);
                // energies and stereo choice
                for (int b = 0; b < nb; b++) {
                    const int w = L.e[b + 1] - L.e[b], n = w * gl;
                    double El = 0, Er = 0, Em = 0, Es = 0;
                    for (int s = 0; s < gl; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++) {
                        const double l = a.X[0][(size_t)(nBlk * F + blk + s) * N + i], r = nch == 2 ? a.X[1][(size_t)(nBlk * F + blk + s) * N + i] : 0;
                        El += l * l; Er += r * r; Em += (l + r) * (l + r) / 2; Es += (l - r) * (l - r) / 2;
                    }
                    const bool ms = nch == 2 && (o.stereo == 2 || (o.stereo == 0 && (Em + 1e-12) * (Es + 1e-12) < 2.0 * (El + 1e-12) * (Er + 1e-12)));
                    f.ms[g][b] = ms;
                    const double v[2] = { ms ? Em : El, ms ? Es : Er };
                    for (int ch = 0; ch < nch; ch++) {
                        lvl[ch][b] = 10 * std::log10(v[ch] / n + 1e-13);
                        f.q[g][ch][b] = std::min(topQ, std::max(floorQ, (int)std::lround(lvl[ch][b] / step)));
                        f.fine[g][ch][b] = (float)std::max(-0.5, std::min(0.5, lvl[ch][b] / step - f.q[g][ch][b]));
                    }
                }
                // quantiser step per band: follows half of the spread level, less noise where hearing is keen
                vector<double> sp[2];
                for (int ch = 0; ch < nch; ch++) {
                    sp[ch] = lvl[ch];
                    for (int b = 1; b < nb; b++) sp[ch][b] = std::max(sp[ch][b], sp[ch][b - 1] - 10);
                    for (int b = nb - 2; b >= 0; b--) sp[ch][b] = std::max(sp[ch][b], sp[ch][b + 1] - 18);
                }
                double zE[2][3] = {};  // energy (relative to its band) and count of the coefficients left empty
                long zN[2][3] = {};
                for (int b = 0; b < nb; b++) {
                    const int w = L.e[b + 1] - L.e[b], n = w * gl;
                    const double fHz = 0.5 * (L.e[b] + L.e[b + 1]) * binHz;
                    const double wf = fHz < 250 ? -3 : fHz < 5000 ? -1.5 : fHz < 10000 ? 0 : std::min(12.0, (fHz - 10000) * 0.0008);
                    for (int ch = 0; ch < nch; ch++) {
                        if (f.q[g][ch][b] <= floorQ) continue;
                        double mask = sp[ch][b];
                        const int rg = hqRegion(fHz);
                        if (nch == 2 && f.ms[g][b]) mask = std::max(mask, sp[ch ^ 1][b] - 12);  // a weak Side need not be finer than Mid allows
                        const double db = off + 0.5 * (mask + 40) + wf;
                        const double inv = std::pow(10.0, -db / 20);
                        vector<float>& v = C[ch]; v.resize(n);
                        int k = 0, sum = 0;
                        vector<int> mg(n);
                        for (int s = 0; s < gl; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++, k++) {
                            double x = a.X[0][(size_t)(nBlk * F + blk + s) * N + i];
                            if (nch == 2 && f.ms[g][b]) x = (x + (ch ? -1.0 : 1.0) * a.X[1][(size_t)(nBlk * F + blk + s) * N + i]) * 0.70710678118654752;
                            else if (ch == 1) x = a.X[1][(size_t)(nBlk * F + blk + s) * N + i];
                            const double u = std::min(std::fabs(x) * inv, 1e6);
                            v[k] = (float)(x < 0 ? -u : u);
                            mg[k] = (int)(u + 0.35); sum += mg[k];
                        }
                        if (o.spread) {  // quantise the rotated band; the strength depends on the pulse count, so settle it in two passes
                            sum = 0;
                            for (int bs = 0; bs < gl; bs++) {
                                float* p = v.data() + bs * w;
                                const vector<float> org(p, p + w);
                                long long kk = 0;
                                for (int j = 0; j < w; j++) kk += (int)(std::fabs(p[j]) + 0.35f);
                                for (int it = 0; it < 2; it++) {
                                    std::copy(org.begin(), org.end(), p);
                                    hqRot(p, w, std::max<long long>(1, kk), +1);
                                    kk = 0;
                                    for (int j = 0; j < w; j++) kk += (int)(std::fabs(p[j]) + 0.35f);
                                }
                                for (int j = 0; j < w; j++) { mg[bs * w + j] = (int)(std::fabs(p[j]) + 0.35f); sum += mg[bs * w + j]; }
                            }
                        }
                        // never leave a band (nearly) empty: add pulses where the shape is most under-served
                        while (sum < hqMinPulses(n)) {
                            int best = 0; double bv = -1e30;
                            for (int j = 0; j < n; j++) { const double s = std::fabs(v[j]) / (2 * mg[j] + 1); if (s > bv) { bv = s; best = j; } }
                            mg[best]++; sum++;
                        }
                        // the same minimum inside every block, so the pulses of a group cannot all gather in a few of them
                        if (o.pulses && fHz > 8000) for (int bs = 0; bs < gl; bs++) {  // treble only: lower down bands are rarely empty and it costs more
                            int have = 0; for (int j = bs * w; j < (bs + 1)* w; j++) have += mg[j];
                            const int need = std::max(1, o.pulses == 2 && fHz > 12000 ? w * 3 / 16 : w / 16);
                            for (; have < need; have++, sum++) {
                                int best = bs * w; double bv = -1e30;
                                for (int j = bs * w; j < (bs + 1) * w; j++) { const double s = std::fabs(v[j]) / (2 * mg[j] + 1); if (s > bv) { bv = s; best = j; } }
                                mg[best]++;
                            }
                        }
                        k = 0;
                        const double bandE = std::pow(10.0, lvl[ch][b] / 10);
                        for (int s = 0; s < gl; s++) for (int i = L.e[b]; i < L.e[b + 1]; i++, k++) {
                            f.y[ch][blk + s][i] = v[k] < 0 ? -mg[k] : mg[k];
                            if (!mg[k]) { const double x = v[k] / inv; zE[ch][rg] += x * x / bandE; zN[ch][rg]++; }
                        }
                    }
                }
                for (int ch = 0; ch < nch; ch++) for (int r = 0; r < 3; r++) {
                    int lv = 0;
                    if (o.fill && r > 0 && zN[ch][r]) {  // above 5 kHz only: lower down it costs much and hides little
                        const double db = 10 * std::log10(zE[ch][r] / zN[ch][r] + 1e-12) - (o.fill == 1 ? 3.0 : 0.0);
                        lv = std::max(0, std::min(7, (int)std::lround((db + 21) / 3)));
                    }
                    f.nf[g][ch][r] = (uint8_t)lv;
                }
                blk += gl;
            }
            hqCodeFrame(c, m, L, o, nch, o.sr, f);
        }
        c.e.finish();
        vector<uint8_t> out = { 'N', 'E', 'C', 'H' };
        hqPut32(out, 2); hqPut32(out, (u32)o.sr); hqPut32(out, (u32)nch); hqPut32(out, (u32)len); hqPut32(out, (u32)origSr);
        out.push_back((uint8_t)o.log2N); out.push_back((uint8_t)o.envStep); out.push_back((uint8_t)(o.stereo | (o.fill ? 0x10 : 0) | (o.spread ? 0x20 : 0))); out.push_back((uint8_t)o.bwCode);
        out.insert(out.end(), c.e.buf.begin() + 1, c.e.buf.end());  // the first byte is always 0
        return out;
    }

    // constant quality over the whole file (a variable bitrate that averages the target)
    static vector<uint8_t> hqEncode(const vector<vector<float>>& pcm, const HqOpts& o, int origSr) {
        HqAnalysis a;
        hqAnalyse(a, pcm, o);
        const long len = (long)pcm[0].size();
        const double target = o.bitrate / 8.0 * len / o.sr;
        // search on excerpts for long files, then correct on the whole file
        HqAnalysis probe;
        const int nBlk = hqBlocks(o.log2N);
        const long F = a.blocks / nBlk, per = std::max<long>(1, (long)(o.sr * 0.5) / (nBlk * a.L.N));
        if (F > per * 40) {
            probe.o = a.o; probe.L = a.L; probe.nch = a.nch;
            for (int k = 0; k < 16; k++) {
                const long at = (F - per) * k / 15;
                for (int ch = 0; ch < a.nch; ch++) probe.X[ch].insert(probe.X[ch].end(), a.X[ch].begin() + (size_t)at * nBlk * a.L.N, a.X[ch].begin() + (size_t)(at + per) * nBlk * a.L.N);
                probe.glen.insert(probe.glen.end(), a.glen.begin() + at * nBlk, a.glen.begin() + (at + per) * nBlk);
                probe.blocks += per * nBlk;
            }
        }
        const HqAnalysis& s = probe.blocks ? probe : a;
        const double sTarget = target * (double)s.blocks / a.blocks;
        double lo = -130, hi = 10, lr = 0;
        for (int it = 0; it < 11; it++) {
            const double mid = 0.5 * (lo + hi);
            const double r = (double)hqEncodeAt(s, mid, len, origSr).size() / sTarget;
            if (r > 1) lo = mid; else hi = mid;
            lr = r;
            if (std::fabs(r - 1) < 0.01) { lo = hi = mid; break; }
        }
        (void)lr;
        double off = 0.5 * (lo + hi);
        vector<uint8_t> best = hqEncodeAt(a, off, len, origSr);
        for (int it = 0; it < 3 && std::fabs(best.size() / target - 1) > 0.02 && off > -129; it++) {
            off += 6.0 * std::log2(best.size() / target) * 1.3;
            off = std::max(-130.0, std::min(10.0, off));
            best = hqEncodeAt(a, off, len, origSr);
        }
        return best;
    }
    //==HQ-END

    static bool parseHeader(const vector<uint8_t>& in, Params& p, u32& len) {
        if (in.size() < (size_t)HDR || std::memcmp(in.data(), "NEC1", 4) != 0) return false;
        p.nch = in[4]; p.log2N = in[5]; p.eres = in[6] & 7; p.envMix = (in[6] >> 3) & 3; p.mfShare = (in[6] >> 5) & 3; p.pitch = in[7] & 1; p.tilt = in[7] >> 3;
        p.sr = get32(&in[8]); p.origSr = get32(&in[12]); p.bitrate = get32(&in[16]);
        len = get32(&in[20]);
        p.tfOpus = in[40] & 1; p.bwHz = in[24] | (in[25] << 8); p.pulse100 = in[26]; p.tns = (in[27] >> 2) & 1; p.mask = ((in[6] >> 7) & 1) | (((in[27] >> 4) & 1) << 1); { const int hv = (in[27] >> 5) & 3; if (hv == 3) return false; p.vbrMode = hv == 0 ? 1 : hv == 1 ? 0 : 2; }  /* scalar-quantiser streams are no longer supported */ p.floorQ3 = in[31]; p.pnMix = in[32] & 3; p.sbr = (in[32] >> 4) & 3; p.sbrSrc = (in[32] >> 6) & 3; if (p.sbr > 3) return false; p.floorFrac16 = in[33] & 31; p.floorHz100 = in[34]; p.capQ3 = in[35]; p.fold = in[36] & 3; p.qboost = (in[36] >> 4) & 3; p.hfDetail = (in[36] >> 6) & 3; p.slope16 = (in[37] & 63) ? (in[37] & 63) : 24; p.presence = in[37] >> 6; p.psBias = (in[28] >> 5) & 7; p.hfSteady = std::min(4, (int)in[29]); p.minDenTo = std::min(4, (int)in[30]); p.midFloor = std::min(48, in[38] & 63); p.minDen = (in[38] >> 6) & 3; p.bandPrio = in[39] & 3; p.midFloorHi = ((in[39] >> 2) & 3) | ((in[33] >> 7) << 2); p.mfCover = (in[39] >> 4) & 1; p.envAdapt = (in[39] >> 6) & 3;
        if (p.nch < 1 || p.nch > 2 || p.log2N < 8 || p.log2N > 13) return false;
        return true;
    }

    bool decodeStream(
        const vector<uint8_t>& in,
        vector<vector<float>>& out,
        Params& p,
        vector<unsigned>* frameBitratesKbps) {
        if (in.size() >= 4 && std::memcmp(in.data(), "NECL", 4) == 0) {
            vector<int16_t> pcm; uint32_t rate = 0;
            if (!nec_lossless::decode(in, pcm, rate)) return false;
            out.assign(2, vector<float>(pcm.size() / 2));
            for (size_t i = 0; i < pcm.size(); i++) out[i & 1][i / 2] = pcm[i] / 32768.0f;
            p = Params(); p.sr = p.origSr = (int)rate; p.nch = 2; p.bits = 16; p.hq = 1;  // hq: no playback post-processing
            return true;
        }
        if (in.size() >= 4 && std::memcmp(in.data(), "NECH", 4) == 0) {  // HQ mode
            int sr = 0, osr = 0, bits = 16;
            if (!hqDecode(in, out, sr, osr, &bits)) return false;
            p = Params(); p.sr = sr; p.origSr = osr; p.nch = (int)out.size(); p.hq = 1; p.bits = bits;
            return true;
        }
        if (in.size() >= 20 && std::memcmp(in.data(), "NECM", 4) == 0) {  // chunked container: independently coded segments with overlap, cross-faded on decode
            const u32 ver = get32(&in[4]), cnt = get32(&in[8]), inSr = get32(&in[12]);
            if (ver != 1 || cnt < 1 || cnt > 4096 || inSr < 4000 || inSr > 192000 || in.size() < 20 + (size_t)cnt * 8) return false;
            size_t off = 20 + (size_t)cnt * 8;
            vector<vector<float>> acc; long prevEnd = 0; bool first = true; int sr0 = 0;
            for (u32 i = 0; i < cnt; i++) {
                const u32 start = get32(&in[20 + i * 8]), blen = get32(&in[24 + i * 8]);
                if (blen > in.size() || off + blen > in.size()) return false;
                vector<uint8_t> sub(in.begin() + off, in.begin() + off + blen); off += blen;
                vector<vector<float>> d; Params q;
                if (!decodeStream(sub, d, q) || d.empty()) return false;
                if (first) { acc.assign(d.size(), vector<float>()); sr0 = q.sr; p = q; }
                else if (d.size() != acc.size() || q.sr != sr0) return false;
                const long pos = (long)std::llround((double)start * sr0 / inSr), len = (long)d[0].size();
                if (pos < 0 || pos >(long)acc[0].size() + 1 || len > (1L << 31)) return false;
                for (size_t c = 0; c < acc.size(); c++) {
                    if ((long)acc[c].size() < pos + len) acc[c].resize((size_t)(pos + len), 0.f);
                    const long ovl = std::max(0L, std::min(len, prevEnd - pos));  // samples shared with the previous segment
                    for (long j = 0; j < len; j++) {
                        if (j < ovl) { const float w = (float)((j + 0.5) / ovl); acc[c][(size_t)(pos + j)] = acc[c][(size_t)(pos + j)] * (1.f - w) + d[c][(size_t)j] * w; }
                        else acc[c][(size_t)(pos + j)] = d[c][(size_t)j];
                    }
                }
                prevEnd = pos + len; first = false;
            }
            out = std::move(acc);
            return true;
        }
        if (in.size() >= 20 && std::memcmp(in.data(), "NECP", 4) == 0) {  // parametric stereo: mono stream (MDCT + BWE or music mode), IID/ICC/IPD/prediction parameters and an optional low-band residual
            const u32 al = get32(&in[8]), bl = get32(&in[12]), rl = get32(&in[16]), ver = get32(&in[4]);
            if (ver != 5 || al < 24 || bl < 3 || (size_t)20 + al + bl + rl != in.size()) return false;
            vector<vector<float>> md; if (!decodeStream(vector<uint8_t>(in.begin() + 20, in.begin() + 20 + al), md, p) || md.size() != 1) return false;
            const uint8_t* pd = in.data() + 20 + al;
            const ps::Cfg c = ps::cfgFor(p.sr, ps::hdrMode(pd, bl, (int)ver), ps::hdrFres(pd, bl, (int)ver), ps::hdrIpdHz(pd, bl)); ps::Q q; if (!ps::unpack(pd, bl, (long)md[0].size(), c, q, (int)ver)) return false;
            vector<float> rs; if (rl) rs = bweLow(vector<uint8_t>(in.begin() + 20 + al + bl, in.end()), p.sr, (long)md[0].size(), false);
            if (gBweDbg) { double e = 0; for (float v : rs) e += (double)v * v; std::fprintf(stderr, "decoder: p.sr %d, md %zu, rs %zu rms %.5f, ib0 %d fres %d, K %ld per %d\n", p.sr, md[0].size(), rs.size(), std::sqrt(e / std::max<size_t>(1, rs.size())), c.ib0, c.fresHz, q.K, q.per); }
            out.assign(2, vector<float>()); ps::upmix(md[0], q, c, out[0], out[1], rl ? &rs : nullptr); p.nch = 2; return true;
        }
        if (in.size() >= 16 && std::memcmp(in.data(), "NECT", 4) == 0) {  // stereo MDCT + BWE: Mid and Side streams
            const u32 al = get32(&in[8]), bl = get32(&in[12]);
            if (get32(&in[4]) != 1 || al < 28 || (size_t)16 + al + bl != in.size() || (bl != 0 && bl < 28)) return false;
            vector<float> m, sd; Params q;
            if (!bweDecode(vector<uint8_t>(in.begin() + 16, in.begin() + 16 + al), m, p)) return false;
            if (bl) { if (!bweDecode(vector<uint8_t>(in.begin() + 16 + al, in.end()), sd, q) || sd.size() != m.size()) return false; }
            else sd.assign(m.size(), 0.f);
            out.assign(2, vector<float>(m.size()));
            for (size_t i = 0; i < m.size(); i++) { out[0][i] = m[i] + sd[i]; out[1][i] = m[i] - sd[i]; }
            p.nch = 2; return true;
        }
        if (in.size() >= 24 && std::memcmp(in.data(), "NECB", 4) == 0) { out.assign(1, vector<float>()); return bweDecode(in, out[0], p); }
        if (in.size() < (size_t)HDR || std::memcmp(in.data(), "NEC1", 4) != 0) return false;
        u32 len = 0;
        if (!parseHeader(in, p, len)) return false;
        Core core(p);
        const int N = core.N, nch = p.nch;
        int F = (int)((len + N - 1) / N) + 1;
        const size_t hdrEnd = HDR;
        vector<uint8_t> body(1, 0);
        body.insert(body.end(), in.begin() + hdrEnd, in.end());
        RC rc; rc.encoding = false;
        rc.d.init(body.data(), body.size());
        vector<vector<float>> acc(nch, vector<float>((size_t)(F + 1) * N, 0.f)), accN = acc, spec(nch, vector<float>(N)), nspec = spec;
        float* sp[2] = { spec[0].data(), nch > 1 ? spec[1].data() : nullptr };
        float* nsp[2] = { nspec[0].data(), nch > 1 ? nspec[1].data() : nullptr };
        struct TesInfo { int flag = 0; int q[32] = {}; };
        vector<TesInfo> tesInfo(F);
        vector<PitchParams> pfp(F);
        const int tN = core.tesN;
        int prevS = 0;
        vector<size_t> frameBytes(F, 0);
        size_t previousConsumed = 0;

        const size_t payloadSize = in.size() - hdrEnd;
        for (int f = 0; f < F; f++) {
            int curS = core.curType, next = 0, ms = 0;

            core.codeFrame(rc, sp, nsp, next, ms);

            size_t consumed = 0;

            {   // range decoder: body has one dummy byte before the payload
                const uint8_t* actualPayloadStart = body.data() + 1;
                if (rc.d.p >= actualPayloadStart) consumed = static_cast<size_t>(rc.d.p - actualPayloadStart);
            }

            consumed = (std::min)(consumed, payloadSize);

            if (consumed >= previousConsumed) {
                frameBytes[f] = consumed - previousConsumed;
            }

            previousConsumed = consumed;
            if ((f & 7) == 0) gProgress.store((int)(100.0 * f / F), std::memory_order_relaxed);
            if (ms) {
                const float r2 = 0.70710678f;
                for (int i = 0; i < N; i++) {
                    float m = spec[0][i], s = spec[1][i]; spec[0][i] = (m + s) * r2; spec[1][i] = (m - s) * r2;
                    m = nspec[0][i]; s = nspec[1][i]; nspec[0][i] = (m + s) * r2; nspec[1][i] = (m - s) * r2;
                }
            }
            pfp[f].on = core.pfOn; pfp[f].lag = core.pfLag; pfp[f].gq = core.pfGq;
            tesInfo[f].flag = core.tesFlag;
            for (int k = 0; k < tN; k++) tesInfo[f].q[k] = core.tesQ[k];
            for (int c = 0; c < nch; c++) {
                core.synth(spec[c].data(), prevS, curS, next, acc[c].data() + (size_t)f * N);
                if (curS == 0) core.synth(nspec[c].data(), prevS, curS, next, accN[c].data() + (size_t)f * N);
            }
            prevS = curS;
        }
        if (frameBitratesKbps != nullptr) {
            frameBitratesKbps->assign(F, 0);

            // Include unread final coder bytes in the last frame.
            if (F > 0 && previousConsumed <= payloadSize) {
                frameBytes[F - 1] += payloadSize - previousConsumed;
            }

            // Frame 0 is decoder pre-roll. Its bytes contribute
            // to the first audible output interval.
            if (F > 1) {
                frameBytes[1] += frameBytes[0];
                frameBytes[0] = 0;
            }

            for (int f = 1; f < F; ++f) {
                const size_t outputStart =
                    static_cast<size_t>(f - 1) * N;

                if (outputStart >= len) break;

                const size_t durationSamples =
                    (std::min)(
                        static_cast<size_t>(N),
                        static_cast<size_t>(len) - outputStart
                        );

                const double duration =
                    static_cast<double>(durationSamples) / p.sr;

                if (duration <= 0.0) continue;

                const double kbps =
                    (static_cast<double>(frameBytes[f]) * 8.0) /
                    (duration * 1000.0);

                (*frameBitratesKbps)[f] =
                    static_cast<unsigned>(
                        (std::min)(kbps + 0.5, 1000000.0)
                        );
            }
        }
        // Shape the noise-filled treble of each flagged region (region f = first half of frame f's window).
        // Gains are relative to the decoder's own smooth level model and are interpolated across region
        // boundaries (an unflagged neighbour counts as gain 1), so there are no steps at frame rate.
        for (int f = 0; f < F; f++) {
            if (!tesInfo[f].flag) continue;
            const int S = 128;
            float amp[34];
            auto gAt = [&](int g, int k) { return (g >= 0 && g < F && tesInfo[g].flag) ? std::exp2(0.5f * tesInfo[g].q[k]) : 1.0f; };
            amp[0] = gAt(f - 1, tN - 1);
            for (int k = 0; k < tN; k++) amp[k + 1] = gAt(f, k);
            amp[tN + 1] = gAt(f + 1, 0);
            for (int i = 0; i < N; i++) {
                float pos = (i + 0.5f) / S - 0.5f;
                int k0 = (int)std::floor(pos);
                float fr = pos - k0, g = amp[k0 + 1] * (1 - fr) + amp[k0 + 2] * fr;
                for (int c = 0; c < nch; c++) accN[c][(size_t)f * N + i] *= g;
            }
        }
        for (int c = 0; c < nch; c++) for (size_t i = 0; i < acc[c].size(); i++) acc[c][i] += accN[c][i];
        if (p.pitch) for (int c = 0; c < nch; c++) pitchFilter(acc[c], pfp, N, true);
        out.assign(nch, vector<float>(len));
        for (int a = 0; a < nch; a++)
            for (size_t i = 0; i < len; i++) { const size_t j = (size_t)N + i; out[a][i] = j < acc[a].size() ? acc[a][j] : 0.f; }
        return true;
    }

#ifdef LBC_FOOBAR_COMPONENT
#include "component/lbc_stream.inc"  // streaming, seekable decoders for every stream type
#endif

    // ============================================================ WAV + resampler
    struct Wav { int sr = 0; vector<vector<float>> ch; int bits = 0; };  // bits: integer PCM sample size, 0 = float

    // parse a RIFF/WAVE image (PCM 8/16/24/32-bit or float32) from memory; all reads are bounds-checked
    bool parseWav(const uint8_t* d, size_t dn, Wav& w) {
        if (dn < 44 || std::memcmp(d, "RIFF", 4) || std::memcmp(d + 8, "WAVE", 4)) return false;
        size_t pos = 12; int fmt = 0, nch = 0, bits = 0;
        while (pos + 8 <= dn) {
            u32 sz = get32(d + pos + 4);
            if (!std::memcmp(d + pos, "fmt ", 4)) {
                if (sz < 16 || pos + 8 + 16 > dn) return false;
                fmt = d[pos + 8] | (d[pos + 9] << 8); nch = d[pos + 10] | (d[pos + 11] << 8);
                w.sr = (int)get32(d + pos + 12); bits = d[pos + 22] | (d[pos + 23] << 8);
                if (fmt == 0xFFFE && sz >= 26 && pos + 8 + 26 <= dn) fmt = d[pos + 32] | (d[pos + 33] << 8);
            }
            else if (!std::memcmp(d + pos, "data", 4)) {
                size_t n = std::min<size_t>(sz, dn - pos - 8);
                int bps = bits / 8;
                if (nch < 1 || nch > 64 || bps < 1 || bps > 4 || w.sr < 1000) return false;
                if (!(bits == 8 || bits == 16 || bits == 24 || bits == 32)) return false;
                size_t frames = n / ((size_t)bps * nch);
                w.bits = fmt == 1 ? bits : 0;
                w.ch.assign(nch, vector<float>(frames));
                const uint8_t* p = d + pos + 8;
                for (size_t i = 0; i < frames; i++)
                    for (int c = 0; c < nch; c++, p += bps) {
                        float v;
                        if (fmt == 3 && bits == 32) { float x; std::memcpy(&x, p, 4); v = x; }
                        else if (bits == 16) v = (int16_t)(p[0] | (p[1] << 8)) / 32768.0f;
                        else if (bits == 24) v = ((int32_t)((p[0] << 8) | (p[1] << 16) | ((u32)p[2] << 24)) >> 8) / 8388608.0f;
                        else if (bits == 32) v = (int32_t)get32(p) / 2147483648.0f;
                        else v = (p[0] - 128) / 128.0f;
                        w.ch[c][i] = v;
                    }
                return true;
            }
            pos += 8 + (size_t)sz + (sz & 1);
        }
        return false;
    }
    bool readWav(const char* fn, Wav& w) {
        FILE* f = fopen(fn, "rb");
        if (!f) return false;
        vector<uint8_t> d;
        uint8_t tmp[65536]; size_t r;
        while ((r = fread(tmp, 1, sizeof tmp, f)) > 0) d.insert(d.end(), tmp, tmp + r);
        fclose(f);
        return parseWav(d.data(), d.size(), w);
    }
    // 16-bit PCM WAV image (24-bit on request)
    vector<uint8_t> wavBytes(const vector<vector<float>>& ch, int sr, int bits = 16) {
        const u32 bps = bits == 24 ? 3 : 2;
        u32 nch = (u32)ch.size(), n = nch ? (u32)ch[0].size() : 0, dsz = n * nch * bps;
        vector<uint8_t> h;
        auto p32 = [&](u32 x) { put32(h, x); };
        auto p16 = [&](int x) { h.push_back(x & 255); h.push_back((x >> 8) & 255); };
        h.insert(h.end(), { 'R', 'I', 'F', 'F' }); p32(36 + dsz);
        h.insert(h.end(), { 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ' }); p32(16); p16(1); p16(nch); p32(sr); p32(sr * nch * bps); p16(nch * bps); p16(8 * bps);
        h.insert(h.end(), { 'd', 'a', 't', 'a' }); p32(dsz);
        size_t o = h.size();
        h.resize(o + dsz);
        for (u32 i = 0; i < n; i++)
            for (u32 c = 0; c < nch; c++) {
                if (bps == 3) {
                    const float x = ch[c][i] * 8388608.0f;
                    const int32_t q = (int32_t)std::max(-8388608.0f, std::min(8388607.0f, std::nearbyint(x)));
                    h[o++] = (uint8_t)(q & 255); h[o++] = (uint8_t)((q >> 8) & 255); h[o++] = (uint8_t)((q >> 16) & 255);
                    continue;
                }
                float v = ch[c][i] * 32768.0f;
                int16_t q = (int16_t)std::max(-32768.0f, std::min(32767.0f, std::nearbyint(v)));
                h[o++] = (uint8_t)(q & 255); h[o++] = (uint8_t)((q >> 8) & 255);
            }
        return h;
    }
    bool writeWav(const char* fn, const vector<vector<float>>& ch, int sr, int bits = 16) {
        FILE* f = fopen(fn, "wb");
        if (!f) return false;
        vector<uint8_t> b = wavBytes(ch, sr, bits);
        fwrite(b.data(), 1, b.size(), f);
        fclose(f);
        return true;
    }

    // Blackman-Harris windowed-sinc resampler. For rational ratios (44.1k->32k, 48k->32k, ...) the filter
    // phases repeat, so they are precomputed once and every output sample is a plain dot product.
#ifndef LBC_RS_CUT
#define LBC_RS_CUT 0.998     // resampler cutoff, fraction of the lower Nyquist (was 0.96)
#endif
#ifndef LBC_RS_LOBES
#define LBC_RS_LOBES 250.0   // half-length of the windowed sinc in zero crossings (was 12; longer = sharper transition)
#endif
    static double bhSinc(double x, double fc, double W) {
        double u = std::fabs(x) / W;
        if (u >= 1) return 0;
        double sinc = std::fabs(x) < 1e-9 ? 1.0 : std::sin(kPi * fc * x) / (kPi * fc * x);
        double win = 0.35875 + 0.48829 * std::cos(kPi * u) + 0.14128 * std::cos(2 * kPi * u) + 0.01168 * std::cos(3 * kPi * u);
        return fc * sinc * win;
    }
    static u64 gcd64(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }

    vector<float> resample(const vector<float>& in, double inSr, double outSr) {
        if (inSr == outSr) return in;
        const double ratio = outSr / inSr, fc = std::min(1.0, ratio) * LBC_RS_CUT, W = LBC_RS_LOBES / fc;
        const size_t nout = (size_t)std::floor(in.size() * ratio);
        vector<float> out(nout);
        const int Wi = (int)std::ceil(W), taps = 2 * Wi;
        const long n = (long)in.size();
        const float* x = in.data();
        const u64 ui = (u64)std::llround(inSr), uo = (u64)std::llround(outSr);
        if (std::fabs(inSr - (double)ui) < 1e-9 && std::fabs(outSr - (double)uo) < 1e-9) {
            const u64 g = gcd64(ui, uo), L = uo / g, Mst = ui / g;  // output j sits at input time j*Mst/L
            if (L <= 4096) {
                vector<float> tab((size_t)L * taps);
                for (u64 p = 0; p < L; p++) {
                    double frac = (double)p / (double)L, sum = 0;
                    vector<double> w(taps);
                    for (int k = 0; k < taps; k++) { w[k] = bhSinc((k - Wi + 1) - frac, fc, W); sum += w[k]; }
                    for (int k = 0; k < taps; k++) tab[(size_t)p * taps + k] = (float)(sum > 1e-9 ? w[k] / sum : 0);
                }
                for (size_t j = 0; j < nout; j++) {
                    u64 pos = (u64)j * Mst;
                    long i0 = (long)(pos / L);
                    const float* h = &tab[(size_t)(pos % L) * taps];
                    long m0 = i0 - Wi + 1;
                    float acc = 0;
                    if (m0 >= 0 && m0 + taps <= n) {
                        const float* xp = x + m0; float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0; int k = 0;
                        for (; k + 8 <= taps; k += 8) { a0 += h[k] * xp[k]; a1 += h[k + 1] * xp[k + 1]; a2 += h[k + 2] * xp[k + 2]; a3 += h[k + 3] * xp[k + 3]; a4 += h[k + 4] * xp[k + 4]; a5 += h[k + 5] * xp[k + 5]; a6 += h[k + 6] * xp[k + 6]; a7 += h[k + 7] * xp[k + 7]; }
                        for (; k < taps; k++) a0 += h[k] * xp[k];
                        acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
                    }
                    else for (int k = 0; k < taps; k++) { long m = m0 + k; if (m >= 0 && m < n) acc += h[k] * x[m]; }
                    out[j] = acc;
                }
                return out;
            }
        }
        // generic path (irrational / awkward ratios)
        const int TS = 512;
        int tl = (int)(W * TS) + 2;
        vector<float> tab(tl + 1);
        for (int i = 0; i <= tl; i++) tab[i] = (float)bhSinc((double)i / TS, fc, W);
        const float* tb = tab.data();
        for (size_t j = 0; j < nout; j++) {
            double t = j / ratio;
            long i0 = (long)std::floor(t);
            double acc = 0, ws = 0;
            for (long m = i0 - Wi + 1; m <= i0 + Wi; m++) {
                double xx = std::fabs(m - t) * TS;
                int xi = (int)xx;
                if (xi >= tl) continue;
                float wgt = tb[xi] + (tb[xi + 1] - tb[xi]) * (float)(xx - xi);
                ws += wgt;
                if (m >= 0 && m < n) acc += wgt * x[m];
            }
            out[j] = (float)(ws > 1e-9 ? acc / ws : 0);
        }
        return out;
    }

    // ============================================================ tools
    double snrDb(const vector<vector<float>>& a, const vector<vector<float>>& b) {
        double s = 0, e = 0;
        for (size_t c = 0; c < a.size(); c++)
            for (size_t i = 0; i < a[c].size() && i < b[c].size(); i++) { double d = a[c][i] - b[c][i]; s += (double)a[c][i] * a[c][i]; e += d * d; }
        return 10 * std::log10((s + 1e-20) / (e + 1e-20));
    }

    Wav genTest(int sr, double secs) {
        Wav w; w.sr = sr;
        size_t n = (size_t)(sr * secs);
        w.ch.assign(2, vector<float>(n, 0.f));
        u32 rng = 1;
        auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (int32_t)rng / 2147483648.0f; };
        const double chords[4][3] = { { 220, 277.2, 329.6 },{ 196, 246.9, 293.7 },{ 174.6, 220, 261.6 },{ 196, 246.9, 311.1 } };
        float prevN = 0;
        for (size_t i = 0; i < n; i++) {
            double t = (double)i / sr;
            int ci = ((int)(t / 1.5)) % 4;
            double tc = std::fmod(t, 1.5);
            float l = 0, r = 0;
            for (int k = 0; k < 3; k++) {
                double f0 = chords[ci][k], env = std::exp(-tc * 1.8) * (tc < 0.01 ? tc / 0.01 : 1.0);
                float s = 0;
                for (int h = 1; h <= 8; h++) s += (float)(std::sin(2 * kPi * f0 * h * t) / (h * h));
                s *= (float)(0.12 * env);
                float pan = 0.3f + 0.2f * k;
                l += s * (1 - pan); r += s * pan;
            }
            double bf = 55.0 * (ci == 1 ? 0.89 : 1.0);
            float bass = (float)(0.2 * std::sin(2 * kPi * bf * t + 0.5 * std::sin(2 * kPi * 5 * t)) * std::exp(-std::fmod(t, 0.75) * 2));
            l += bass; r += bass;
            double th = std::fmod(t, 0.25);
            float nz = rnd();
            float hp = nz - prevN; prevN = nz;
            float hat = (float)(hp * 0.25 * std::exp(-th * 150));
            l += hat * 0.7f; r += hat * 1.1f;
            double tk = std::fmod(t, 0.75);
            float kick = (float)(0.5 * std::sin(2 * kPi * (50 * tk + 70 * (1 - std::exp(-tk * 30)) / 30)) * std::exp(-tk * 18));
            l += kick; r += kick;
            double ts = std::fmod(t + 0.375, 0.75);  // snare: noise burst + 190 Hz body
            float sn = (float)((0.30 * rnd() + 0.20 * std::sin(2 * kPi * 190 * t)) * std::exp(-ts * 28));
            l += sn * 0.9f; r += sn * 0.6f;
            l += 0.002f * rnd(); r += 0.002f * rnd();
            w.ch[0][i] = l; w.ch[1][i] = r;
        }
        return w;
    }

    bool selftest() {
        bool ok = true;
        // range coder + uniform + models
        {
            RC e; e.encoding = true;
            AModel<25> m; BitModel bm;
            u32 rng = 7; auto rn = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
            vector<u64> vals, fts; vector<int> syms, bits;
            for (int i = 0; i < 20000; i++) {
                u64 ft = 1 + (((u64)rn() << 24 | rn()) % ((i % 3 == 0) ? 3000000000000ull : 1000));
                u64 v = (((u64)rn() << 24) | rn()) % ft;
                int s = rn() % 25, b = rn() & 1;
                vals.push_back(v); fts.push_back(ft); syms.push_back(s); bits.push_back(b);
                e.uni(v, ft); e.sym(m, s); e.bit(bm, b);
            }
            e.e.finish();
            vector<uint8_t> body(e.e.buf.begin(), e.e.buf.end());
            RC d; d.encoding = false; d.d.init(body.data(), body.size());
            AModel<25> m2; BitModel bm2; bool good = true;
            for (size_t i = 0; i < vals.size() && good; i++) {
                if (d.uni(0, fts[i]) != vals[i]) good = false;
                if (d.sym(m2, 0) != syms[i]) good = false;
                if (d.bit(bm2, 0) != bits[i]) good = false;
            }
            printf("range coder roundtrip : %s\n", good ? "ok" : "FAIL"); ok &= good;
        }
        // PVQ search places exactly k pulses
        {
            pvqInit(); bool good = true; u32 rng = 3;
            for (int it = 0; it < 3000 && good; it++) {
                rng = rng * 1664525u + 1013904223u; int n = 1 + (rng >> 8) % 32;
                rng = rng * 1664525u + 1013904223u; int k = 1 + (rng >> 8) % gKmax[n];
                float x[32]; for (int i = 0; i < n; i++) { rng = rng * 1664525u + 1013904223u; x[i] = ((int32_t)rng) / 2147483648.0f; }
                int y[32]; pvqSearch(x, n, k, y);
                int sum = 0; for (int i = 0; i < n; i++) sum += std::abs(y[i]);
                if (sum != k) good = false;
            }
            printf("PVQ search            : %s\n", good ? "ok" : "FAIL"); ok &= good;
        }
        // spreading rotation must be exactly invertible
        {
            bool good = true; u32 rng = 5;
            for (int it = 0; it < 500 && good; it++) {
                int n = 4 * (1 + it % 8), k = 1 + it % (n / 2 > 1 ? n / 2 : 1);
                float x[32], y[32];
                for (int i = 0; i < n; i++) { rng = rng * 1664525u + 1013904223u; x[i] = y[i] = (int32_t)rng / 2147483648.0f; }
                spreadRot(y, n, k, +1); spreadRot(y, n, k, -1);
                for (int i = 0; i < n; i++) if (std::fabs(x[i] - y[i]) > 1e-5f) good = false;
            }
            printf("spreading rotation    : %s\n", good ? "ok" : "FAIL"); ok &= good;
        }
        // merge transform: orthonormal and self-inverse for every block count
        {
            bool good = true; u32 rng = 4;
            for (int lg : {9, 10, 11, 12}) {
                Params p; p.log2N = lg; p.nch = 1; p.bwHz = 12000;
                Core core(p);
                for (int t = 1; t < 4; t++) {
                    int n = core.N / core.nblk[t], nbk = core.nblk[t];
                    if (nbk < 2) continue;
                    vector<float> x((size_t)core.N), y;
                    double e0 = 0, e1 = 0;
                    for (auto& v : x) { rng = rng * 1664525u + 1013904223u; v = (int32_t)rng / 2147483648.0f; e0 += v * v; }
                    y = x;
                    core.mergeBand(y.data(), n, nbk, 0, std::min(n, 32));
                    for (float v : y) e1 += v * v;
                    core.mergeBand(y.data(), n, nbk, 0, std::min(n, 32));
                    if (std::fabs(e0 - e1) > 1e-4 * e0) good = false;
                    for (size_t i = 0; i < x.size(); i++) if (std::fabs(x[i] - y[i]) > 1e-5f) good = false;
                }
            }
            printf("merge transform       : %s\n", good ? "ok" : "FAIL"); ok &= good;
        }
        // pitch pre/post-filter: exact inverse for arbitrary region parameters
        {
            bool good = true; u32 rng = 6;
            const int N = 512, F = 12;
            vector<float> x((size_t)(F + 1) * N, 0.f);
            for (size_t i = N; i < x.size(); i++) { rng = rng * 1664525u + 1013904223u; x[i] = (int32_t)rng / 2147483648.0f; }
            vector<PitchParams> pp(F);
            for (int j = 1; j < F; j++) { rng = rng * 1664525u + 1013904223u; pp[j].on = (rng >> 20) % 4 != 0; pp[j].lag = 32 + (rng >> 8) % 250; pp[j].gq = 1 + (rng >> 4) % 7; }
            vector<float> y = x;
            pitchFilter(y, pp, N, false);
            double d0 = 0; for (size_t i = 0; i < x.size(); i++) d0 += std::fabs(x[i] - y[i]);
            pitchFilter(y, pp, N, true);
            double err = 0; for (size_t i = 0; i < x.size(); i++) err = std::max(err, (double)std::fabs(x[i] - y[i]));
            good = err < 1e-4 && d0 > 1.0;
            printf("pitch filter inverse  : %s (max err %.2e)\n", good ? "ok" : "FAIL", err); ok &= good;
        }
        // end-to-end: rate accuracy + sane SNR at several operating points (also catches enc/dec desync)
        {
            Wav w = genTest(32000, 6.0);
            bool good = true;
            for (int br : {8000, 16000, 32000}) {
                Params p; p.sr = 32000; p.bitrate = br; p.log2N = br < 24000 ? 11 : 10; p.eres = br < 24000;
                vector<uint8_t> bs = encodeStream(w.ch, p);
                vector<vector<float>> d; Params q;
                bool dec = decodeStream(bs, d, q);
                double kbps = bs.size() * 8.0 / 6.0 / 1000.0, snr = dec ? snrDb(w.ch, d) : -99;
                bool g = dec && std::fabs(kbps / (br / 1000.0) - 1) < 0.03 && snr > 3.0;
                printf("end-to-end %2d kbps    : %s (%.2f kbps, SNR %.1f dB)\n", br / 1000, g ? "ok" : "FAIL", kbps, snr);
                good &= g;
            }
            ok &= good;
        }
        // MDCT perfect reconstruction with random block switching
        for (int lg : {9, 10, 11, 13}) {
            Params p; p.log2N = lg; p.nch = 1; p.bwHz = 16000;
            Core core(p);
            int N = core.N, F = 24;
            vector<float> x((size_t)(F + 1) * N + 8, 0.f);
            u32 rng = 11;
            for (size_t i = N; i < (size_t)F * N; i++) { rng = rng * 1664525u + 1013904223u; x[i] = ((int32_t)rng) / 2147483648.0f; }
            vector<char> sh(F, 0);
            for (int f = 1; f < F - 1; f++) { rng = rng * 1664525u + 1013904223u; sh[f] = (char)((rng >> 20) % 3); }
            vector<float> acc((size_t)(F + 1) * N, 0.f), spec(N);
            for (int f = 0; f < F; f++) {
                int ps = f ? sh[f - 1] : 0, cs = sh[f], ns = f + 1 < F ? sh[f + 1] : 0;
                core.analyze(x.data() + (size_t)f * N, ps, cs, ns, spec.data());
                core.synth(spec.data(), ps, cs, ns, acc.data() + (size_t)f * N);
            }
            double err = 0;
            for (size_t i = N; i < (size_t)(F - 1) * N; i++) err = std::max(err, (double)std::fabs(acc[i] - x[i]));
            bool good = err < 1e-4;
            printf("MDCT PR (N=%4d)      : %s (max err %.2e)\n", N, good ? "ok" : "FAIL", err); ok &= good;
        }
        return ok;
    }

    // ============================================================ one encode(+decode) job, shared by CLI and GUI
    struct JobOpts { Params p; bool mono = false, noPitch = false, bwe = false, srSet = false, hq = false, lossless = false; HqOpts hqo; };
    struct JobResult {
        vector<uint8_t> lbc;
        vector<vector<float>> ref, dec;  // codec-rate input / decoded output
        Params used;
        double encSec = 0, decSec = 0, secs = 0, snr = 0;
        int inSr = 0, inCh = 0;
        EncStats st; vector<BitRow> bits;
        std::string err;
    };

    static bool runLosslessJob(Wav& w, bool doDecode, JobResult& r) {
        if (w.bits != 16 || w.ch.size() != 2 || w.ch[0].empty()) { r.err = "lossless needs a 16-bit stereo WAV"; gStage = 0; return false; }
        vector<int16_t> pcm(w.ch[0].size() * 2), back; uint32_t rate = 0;
        for (size_t i = 0; i < pcm.size(); i++) pcm[i] = (int16_t)std::lrint(w.ch[i & 1][i / 2] * 32768.0f);
        r.secs = (double)w.ch[0].size() / w.sr; gStage = 2; gProgress = 0;
        auto t0 = std::chrono::steady_clock::now();
        r.lbc = nec_lossless::encode(pcm, (uint32_t)w.sr, [](int p) { gProgress = p; });
        auto t1 = std::chrono::steady_clock::now(); gStage = 3; gProgress = 0;
        if (!nec_lossless::decode(r.lbc, back, rate, [](int p) { gProgress = p; }) || back != pcm) { r.err = "lossless check failed"; gStage = 0; return false; }
        r.encSec = std::chrono::duration<double>(t1 - t0).count(); r.decSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        r.used = Params(); r.used.sr = r.used.origSr = w.sr; r.used.nch = 2; r.used.hq = 1; r.used.bits = 16; r.used.bwHz = w.sr / 2; r.inSr = w.sr; r.snr = 999;
        r.st = EncStats(); r.bits.clear();
        if (doDecode) r.dec = w.ch;
        r.ref = std::move(w.ch); gStage = 4; gProgress = 100;
        return true;
    }

    static bool runHqJob(Wav& w, const JobOpts& o, bool doDecode, JobResult& r) {
        HqOpts h = o.hqo;
        h.bitrate = o.p.bitrate;
        if (w.ch.size() > 2) w.ch.resize(2);  // surround is not supported yet
        if (o.mono && w.ch.size() == 2) { for (size_t i = 0; i < w.ch[0].size(); i++) w.ch[0][i] = 0.5f * (w.ch[0][i] + w.ch[1][i]); w.ch.resize(1); }
        if (h.sr == 0) h.sr = std::max(40000, std::min(96000, w.sr));  // as source, within HQ's range
        const int minRate = w.ch.size() == 2 ? 96000 : 48000;
        if (h.sr < 40000 || h.sr > 96000) { r.err = "HQ mode: codec sample rate must be 40000..96000"; gStage = 0; return false; }
        if (h.bitrate < minRate * 0.9 || h.bitrate > 512000)  // (long files aim each piece slightly lower)
        {
            r.err = w.ch.size() == 2 ? "HQ mode: stereo needs 96..512 kbps" : "HQ mode: mono needs 48..512 kbps"; gStage = 0; return false;
        }
        vector<vector<float>> pcm; for (auto& c : w.ch) pcm.push_back(resample(c, w.sr, h.sr));
        if (pcm[0].empty()) { r.err = "no audio"; gStage = 0; return false; }
        r.secs = (double)pcm[0].size() / h.sr;
        gStage = 2; gProgress = 0;
        auto t0 = std::chrono::steady_clock::now();
        r.lbc = hqEncode(pcm, h, w.sr);
        r.encSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        r.used = o.p; r.used.sr = h.sr; r.used.origSr = w.sr; r.used.nch = (int)pcm.size(); r.used.hq = 1; r.used.log2N = h.log2N; r.used.bwHz = h.bwCode == 0 ? 20000 : h.bwCode == 1 ? 24000 : h.bwCode == 3 ? 16000 : h.sr / 2; r.used.eres = 0;
        r.st = EncStats(); r.bits.clear();
        {
            BitRow a; a.name = "HQ stream (envelope and pulses)"; a.bits = ((double)r.lbc.size() - kHqHeader) * 8.0; r.bits.push_back(a);
            BitRow b; b.name = "Stream header"; b.bits = kHqHeader * 8.0; r.bits.push_back(b);
        }
        if (doDecode) {
            gStage = 3; gProgress = 0;
            Params q; auto t2 = std::chrono::steady_clock::now();
            if (!decodeStream(r.lbc, r.dec, q)) { r.err = "decode failed"; gStage = 0; return false; }
            r.decSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
            r.snr = snrDb(pcm, r.dec);
        }
        r.ref = std::move(pcm);
        gStage = 4; gProgress = 100;
        return true;
    }

    bool runJob(Wav w, JobOpts o, bool doDecode, JobResult& r) {
        if (o.lossless) return runLosslessJob(w, doDecode, r);
        gStage = 1; gProgress = 0;
        if (w.ch.empty() || w.sr < 1000) { r.err = "no audio"; gStage = 0; return false; }
        r.inSr = w.sr; r.inCh = (int)w.ch.size();
        if (o.hq) return runHqJob(w, o, doDecode, r);
        Params p = o.p;
        if (o.bwe) { p.sr = p.sr <= 16000 ? 16000 : p.sr <= 24000 ? 24000 : p.sr <= 32000 ? 32000 : 40000; }  // MDCT low band + parametric high band up to sr/2
        if (p.sr < 4000 || p.sr > 48000) { r.err = "codec sample rate must be 4000..48000"; gStage = 0; return false; }
        if (p.bitrate < 1000 || p.bitrate > 512000) { r.err = "bitrate must be 1..512 kbps"; gStage = 0; return false; }
        if (w.ch.size() > 2) w.ch.resize(2);
        if (o.mono && w.ch.size() == 2) { for (size_t i = 0; i < w.ch[0].size(); i++) w.ch[0][i] = 0.5f * (w.ch[0][i] + w.ch[1][i]); w.ch.resize(1); }
        p.origSr = w.sr;
        if (o.noPitch) p.pitch = 0;
        if (o.bwe) {
            p.origSr = w.sr;
            vector<vector<float>> pc; for (auto& c : w.ch) pc.push_back(resample(c, w.sr, p.sr));
            r.secs = (double)pc[0].size() / p.sr;
            gStage = 2; gProgress = 0;
            auto c0 = std::chrono::steady_clock::now();
            int cb = 0, bb = 0;
            // cv (BWE): bits 0-2 = high-band level trim in dB, bit 6-7 = 3 selects gain control on the MDCT core, bits 8-9 level precision, bits 10-11 band count (3 = auto), 18-19 high-band detail (1 fine, 2 finest), 20-21 music-mode treble envelope detail, 22 Opus CELT core, bits 12-13 stereo (0 auto, 1 off, 2 more Side, 3 parametric stereo; also in music mode), bits 14-15 parametric stereo data (0 normal, 1 less, 2 least), bits 16-17 stereo residual (0 off, 1 low 2 kHz, 2 normal 3 kHz, 3 high 5 kHz)
            gPsBytes = 0; gResBytes = 0; gTransDet = p.transDet; gTransDetSens = p.transSens; gTfOpus = p.tfOpus;
            if (pc.size() == 2 && ((p.bweOpts >> 12) & 3) == 3) { ps::setDetail((p.bweOpts >> 14) & 3); ps::gSide = p.psSide; ps::gDecor = p.psDec2; ps::gIpdSel = p.psIpd; gResMul = p.resBits; gResBlk = p.resBlk; gResEdge = p.sideEdge; gResFloor = p.midFloor; gResFloorShare = p.mfShare; }
            if (pc.size() == 2 && ((p.bweOpts >> 12) & 3) == 3) r.lbc = bweEncodePs(pc[0], pc[1], p.sr, p.origSr, p.bitrate, -1.0f, ((p.bweOpts >> 6) & 3) == 3, p.log2N, (p.bweOpts >> 8) & 3, (((p.bweOpts >> 10) & 3) | (((p.bweOpts >> 18) & 3) << 2)), p.bweFc, (p.bweOpts >> 16) & 3, cb, bb);
            else            r.lbc = pc.size() == 2 ? bweEncodeStereo(pc[0], pc[1], p.sr, p.origSr, p.bitrate, -1.0f, ((p.bweOpts >> 6) & 3) == 3, p.log2N, (p.bweOpts >> 8) & 3, (((p.bweOpts >> 10) & 3) | (((p.bweOpts >> 18) & 3) << 2)), p.bweFc, (p.bweOpts >> 12) & 3, cb, bb) : bweEncode(pc[0], p.sr, p.origSr, p.bitrate, -1.0f, ((p.bweOpts >> 6) & 3) == 3, p.log2N, (p.bweOpts >> 8) & 3, (((p.bweOpts >> 10) & 3) | (((p.bweOpts >> 18) & 3) << 2)), p.bweFc, cb, bb);
            r.st = EncStats(); r.bits.clear();
            {
                const int fcE = std::max(3000, std::min(std::min(10000, p.sr / 2 - 1000), (p.bweFc > 0 ? p.bweFc : 4000) / 100 * 100));
                const std::string ff = fcE % 1000 ? std::to_string(fcE / 1000) + "." + std::to_string(fcE % 1000 / 100) : std::to_string(fcE / 1000);
                static std::string gBn[2]; gBn[0] = "MDCT low band, 0-" + ff + " kHz (all core bits)"; gBn[1] = "High band " + ff + " kHz and up (levels + modulation depth)";
                BitRow a; a.name = gBn[0].c_str(); a.bits = cb * 8.0; r.bits.push_back(a);
                BitRow b; b.name = gBn[1].c_str(); b.bits = bb * 8.0; r.bits.push_back(b);
                if (gPsBytes > 0) { BitRow q2; q2.name = "Parametric stereo (level difference, coherence, phase, prediction)"; q2.bits = gPsBytes * 8.0; r.bits.push_back(q2); }
                if (gResBytes > 0) { BitRow q3; q3.name = "Stereo residual (low band, coded)"; q3.bits = gResBytes * 8.0; r.bits.push_back(q3); }
                BitRow h; h.name = "Stream header"; h.bits = ((double)r.lbc.size() - cb - bb - gPsBytes - gResBytes) * 8.0; r.bits.push_back(h);
            }
            r.encSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
            r.used = p;
            if (doDecode) {
                gStage = 3; gProgress = 0;
                Params q; auto t2 = std::chrono::steady_clock::now();
                if (!decodeStream(r.lbc, r.dec, q)) { r.err = "decode failed"; gStage = 0; return false; }
                r.decSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
                r.snr = snrDb(pc, r.dec); r.used = q; sharpenTransients(r.dec, q.sr);
            }
            r.ref = std::move(pc); gStage = 4; gProgress = 100;
            return true;
        }
        gTransDet = p.transDet; gTransDetSens = p.transSens; gTfOpus = p.tfOpus;
        const bool searchN = p.log2N < 0;
        const bool psSt = (p.stPs || ((p.bweOpts >> 12) & 3) == 3) && w.ch.size() == 2;  // from the stereo select (cv bits 12-13 = 3) or -pst
        if (psSt) { ps::setDetail((p.bweOpts >> 14) & 3); ps::gSide = p.psSide; ps::gDecor = p.psDec2; ps::gIpdSel = p.psIpd; gResMul = p.resBits; gResBlk = p.resBlk; gResEdge = p.sideEdge; gResFloor = p.midFloor; gResFloorShare = p.mfShare; }  // parametric stereo: one mono channel is coded
        const int nEff = psSt ? 1 : (int)w.ch.size();
        if (p.log2N <= 0) p.log2N = (p.bitrate / nEff < 12000) ? 11 : 10;  // longer frames at very low rates
        if (p.envQ4 >= 0) { p.eres = p.envQ4 >> 2; p.envMix = p.envQ4 & 3; }  // explicit envelope precision
        else if (p.eres == 0 && p.bitrate / nEff < 12000) p.eres = 1;
        vector<vector<float>> pcm;
        for (auto& c : w.ch) pcm.push_back(resample(c, w.sr, p.sr));
        r.secs = (double)pcm[0].size() / p.sr;
        gStage = 2; gProgress = 0;
        auto t0 = std::chrono::steady_clock::now();
        int psExtra = 0;
        if (psSt) {
            Params p1 = p; p1.nch = 1; gPsBytes = 0; gResBytes = 0;
            r.lbc = psEncodeAll(pcm[0], pcm[1], p.sr, p.origSr, p.bitrate, (p.bweOpts >> 16) & 3,
                [&](const vector<float>& m, int rate) { Params p2 = p1; p2.bitrate = rate; return encodeStream(vector<vector<float>>(1, m), p2); },
                [&](const vector<uint8_t>& a) { vector<vector<float>> o; Params q; decodeStream(a, o, q); return o.empty() ? vector<float>() : o[0]; });
            psExtra = gPsBytes + gResBytes + 20; p = p1; p.nch = 2;
        }
        else r.lbc = encodeStream(pcm, p);
        if (searchN && p.log2N < 12 && !psSt) {
            EncStats st0 = gStats; double cat0[CAT_MAX]; std::memcpy(cat0, gCat, sizeof cat0);  // per-file search: take the next longer frame size when it wins clearly (SNR proxy)
            Params q1 = p, q2; q1.log2N = p.log2N + 1;
            vector<uint8_t> alt = encodeStream(pcm, q1);
            vector<vector<float>> d0, d1;
            if (decodeStream(r.lbc, d0, q2) && decodeStream(alt, d1, q2) && snrDb(pcm, d1) > snrDb(pcm, d0) + 0.4) { r.lbc = std::move(alt); p = q1; }
            else { gStats = st0; std::memcpy(gCat, cat0, sizeof cat0); }
        }
        auto t1 = std::chrono::steady_clock::now();
        r.encSec = std::chrono::duration<double>(t1 - t0).count();
        r.st = gStats;
        r.bits = catRows(r.lbc.size() - psExtra);
        if (psExtra) {
            BitRow q2; q2.name = "Parametric stereo (level difference, coherence, phase, prediction)"; q2.bits = (psExtra - gResBytes) * 8.0; r.bits.insert(r.bits.begin() + (r.bits.size() > 0 ? 1 : 0), q2);
            if (gResBytes > 0) { BitRow q3; q3.name = "Stereo residual (low band, coded)"; q3.bits = gResBytes * 8.0; r.bits.insert(r.bits.begin() + (r.bits.size() > 1 ? 2 : r.bits.size()), q3); }
        }
        r.used = p;
        if (doDecode) {
            gStage = 3; gProgress = 0;
            Params q;
            auto t2 = std::chrono::steady_clock::now();
            if (!decodeStream(r.lbc, r.dec, q)) { r.err = "decode failed"; gStage = 0; return false; }
            auto t3 = std::chrono::steady_clock::now();
            r.decSec = std::chrono::duration<double>(t3 - t2).count();
            r.snr = snrDb(pcm, r.dec);  // the SNR is of the codec itself, before the playback post-process
            r.used = q;
            sharpenTransients(r.dec, q.sr);
        }
        r.ref = std::move(pcm);
        gStage = 4; gProgress = 100;
        return true;
    }

    // LBC_SERVER_BEGIN
#ifndef LBC_NO_GUI
// ============================================================ GUI: tiny local web server (127.0.0.1 only)
// `nec gui` serves one embedded page and a few JSON/WAV endpoints; the browser does the decoding of
// arbitrary audio files, the A/B playback and the spectrograms. The server runs the codec.

    static const char* const kUiChunks[] = {
    R"LBCUI(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NEC - Nilla's Efficient Codec</title>
<style>
:root{--bg:#14161a;--panel:#1c1f25;--line:#2b3039;--fg:#e6e8eb;--dim:#98a1ad;--acc:#5aa9ff;--ok:#4cc38a;--warn:#ffb454;--bad:#ff6b6b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:14px;padding:10px 18px;border-bottom:1px solid var(--line)}
header h1{font-size:17px;margin:0;font-weight:650}
header small{color:var(--dim);font-weight:400}
header .sp{flex:1}
main{max-width:1180px;margin:0 auto;padding:14px 18px 40px;display:grid;gap:14px}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
h2{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim);margin:0 0 10px;font-weight:600}
button,select,input{font:inherit;color:var(--fg)}
button{background:#262b34;border:1px solid #38404c;border-radius:7px;padding:6px 14px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc)}
button:disabled{opacity:.4;cursor:default}
button.primary{background:var(--acc);color:#07121f;border-color:var(--acc);font-weight:650}
button.on{background:#27456b;border-color:var(--acc)}
select,input[type=number]{background:#11141a;border:1px solid #38404c;border-radius:6px;padding:5px 8px}
input[type=range]{accent-color:var(--acc);vertical-align:middle}
#drop{border:2px dashed #3a4350;border-radius:10px;padding:20px;text-align:center;color:var(--dim);cursor:pointer}
#drop.over{border-color:var(--acc);color:var(--fg)}
#drop b{color:var(--fg)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px 18px;align-items:end}
.grid label{display:grid;gap:4px;color:var(--dim);font-size:12px}
.grid label > *:not(span){color:var(--fg)}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.seg{display:inline-flex;border:1px solid #38404c;border-radius:8px;overflow:hidden}
.seg label{padding:6px 14px;cursor:pointer;color:var(--dim)}
.seg input{display:none}
.seg input:checked+span{color:#07121f}
.seg label:has(input:checked){background:var(--acc);color:#07121f;font-weight:650}
#barwrap{height:8px;background:#11141a;border-radius:4px;overflow:hidden;flex:1;min-width:160px}
#bar{height:100%;width:0;background:var(--acc);transition:width .12s}
#stage{color:var(--dim);min-width:120px}
#bitsel{margin-top:10px}.bitsel{display:flex;gap:10px;align-items:center;margin:12px 0 6px}.brow{display:grid;grid-template-columns:minmax(120px,240px) 1fr 84px 52px;gap:10px;align-items:center;font-size:13px;padding:3px 0}.brow .bar{height:10px;border-radius:5px;background:rgba(127,127,127,.18);overflow:hidden}.brow .bar i{display:block;height:100%;background:var(--accent,#4a8cf0)}.brow b{text-align:right;font-weight:600}.brow em{text-align:right;font-style:normal;opacity:.7}#stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.stat{background:#11141a;border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.stat span{display:block;color:var(--dim);font-size:11px}
.stat b{font-size:17px;font-weight:600}
.stat.good b{color:var(--ok)}
#log{font:12px/1.5 ui-monospace,Consolas,monospace;color:var(--dim);max-height:110px;overflow:auto;white-space:pre-wrap}
#log .err{color:var(--bad)}
#wrap{position:relative;user-select:none;cursor:crosshair;border-radius:6px;overflow:hidden;background:#000}
#wrap canvas{display:block;width:100%;height:150px}
#wrap .lab{position:absolute;left:6px;top:4px;font-size:11px;color:#fff;text-shadow:0 0 3px #000;pointer-events:none}
#head{position:absolute;top:0;bottom:0;width:1px;background:#fff;pointer-events:none;display:none}
#sel{position:absolute;top:0;bottom:0;background:rgba(90,169,255,.22);border-left:1px solid var(--acc);border-right:1px solid var(--acc);pointer-events:none;display:none}
#ruler{position:relative;height:16px;color:var(--dim);font-size:11px}
#ruler span{position:absolute;top:0;transform:translateX(-50%)}
.hint{color:var(--dim);font-size:12px}
a.btn{display:inline-block;background:#262b34;border:1px solid #38404c;border-radius:7px;padding:6px 14px;color:var(--fg);text-decoration:none}
a.btn.disabled{opacity:.4;pointer-events:none}
</style>
</head>
<body>
<header>
  <h1>NEC <small>Nilla's Efficient Codec</small></h1>
  <span class="sp"></span>
  <span id="srv" class="hint"></span>
  <button id="quit" title="Stop the local server">Quit server</button>
</header>
<main>

<section>
  <h2>1. Audio</h2>
  <div id="drop"><b>Drop an audio file here</b> or click to choose (wav, mp3, flac, ogg, m4a &mdash; anything your browser can decode)
    <input id="file" type="file" accept="audio/*,.wav,.flac,.mp3,.ogg,.m4a,.aac,.opus" hidden></div>
  <div id="fileinfo" class="hint" style="margin-top:8px"></div>
</section>

<section>
  <h2>2. Settings</h2>
  <div class="row" style="margin-bottom:12px">
    <div class="seg" id="modeseg">
      <label><input type="radio" name="mode" value="music" checked><span>Music</span></label>
      <label><input type="radio" name="mode" value="bwe"><span>MDCT + BWE</span></label>
      <label><input type="radio" name="mode" value="hq"><span>HQ</span></label>
      <label><input type="radio" name="mode" value="lossless"><span>Lossless</span></label>
    </div>
    <span class="hint" id="modehint"></span>
  </div>
  <div class="grid">
    <label><span>Bitrate: <b id="kbpsv">16</b> kbps</span><input id="kbps" type="range" min="2" max="192" step="0.5" value="16"></label>
    <label><span>Codec sample rate</span><select id="sr"><option value="8000">8 kHz</option><option value="16000">16 kHz</option><option value="24000">24 kHz</option><option value="32000" selected>32 kHz</option><option value="40000">40 kHz</option></select></label>
    <label><span>Channels</span><select id="chan"><option value="auto">As source</option><option value="mono">Mono (downmix)</option></select></label>
    <label><span>Frame size (samples)</span><select id="frame"><option value="0">Auto</option><option value="-1">Auto, per-file search (tries 1x and 2x length, keeps the clearly better one; slower)</option><option value="256">256</option><option value="512">512</option><option value="768">768</option><option value="1024">1024</option><option value="2048">2048</option><option value="4096">4096</option></select></label>
    <label><span>Pitch filter</span><select id="pitch"><option value="auto">Auto</option><option value="on">On</option><option value="off">Off</option></select></label>
    <label><span>Output</span><span class="row"><input id="back" type="checkbox" checked> resample to source rate</span></label>
  </div>
  <div class="grid" id="hqbox" style="display:none;margin-top:12px">
    <label><span>HQ bitrate (stereo 96-512; mono from 48). A variable bitrate that averages this</span><select id="hqb"><option value="96">96 kbps</option><option value="128">128 kbps</option><option value="160">160 kbps</option><option value="192" selected>192 kbps</option><option value="224">224 kbps</option><option value="256">256 kbps</option><option value="320">320 kbps</option><option value="384">384 kbps</option><option value="448">448 kbps</option><option value="512">512 kbps</option></select></label>
    <label><span>HQ sample rate</span><select id="hqsr"><option value="0" selected>As source (40-96 kHz)</option><option value="40000">40 kHz</option><option value="44100">44.1 kHz</option><option value="48000">48 kHz</option><option value="88200">88.2 kHz</option><option value="96000">96 kHz</option></select></label>
    <label><span>Block size (always short, never switched)</span><select id="hqbl"><option value="6">64 samples (sharpest attacks, needs the most bitrate)</option><option value="7">128 samples</option><option value="8" selected>256 samples</option><option value="9">512 samples (most efficient)</option></select></label>
    <label><span>Envelope step</span><select id="hqen"><option value="0">0.3 dB</option><option value="1">0.4 dB</option><option value="2" selected>0.5 dB</option><option value="3">1.0 dB</option><option value="4">1.5 dB</option></select></label>
    <label><span>HQ stereo</span><select id="hqst"><option value="0" selected>Auto (Left/Right or Mid/Side per band)</option><option value="1">Left/Right</option><option value="2">Mid/Side</option></select></label>
    <label><span>Coded bandwidth (every band up to here gets pulses; nothing above it is kept)</span><select id="hqbw"><option value="3">16 kHz (denser at low bitrates, drops the top)</option><option value="0" selected>20 kHz</option><option value="1">24 kHz</option><option value="2">Full (to half the sample rate)</option></select></label>
    <label><span>Guaranteed pulses (every band has some even when bits are short)</span><select id="hqpu"><option value="0">Per group of blocks (some blocks can be empty)</option><option value="1" selected>In every block</option><option value="2">In every block, denser above 12 kHz</option></select></label>
    <label><span>Pulse spreading (smears each pulse over its neighbours)</span><select id="hqsp"><option value="0" selected>Off</option><option value="1">On (less sparse, can sound hazier)</option></select></label>
    <label><span>Treble noise fill (above 5 kHz, where no pulse landed)</span><select id="hqnf"><option value="0">Off (pulses only)</option><option value="1" selected>Light</option><option value="2">Full (matches the original level)</option></select></label>
  </div>
  <details id="adv" style="margin-top:14px"><summary style="cursor:pointer;color:var(--dim);font-size:13px">Advanced options</summary>
  <div class="grid" style="margin-top:12px">
    <label><span>Per-band block size</span><select id="tfb"><option value="0" selected>Off (all blocks or none)</option><option value="1">On (per band)</option></select></label>
    <label><span>Per-band time resolution (Opus adds CELT-style time splitting of long blocks band by band, and CELT-style choosing of the block length per band in switched frames. NEC core)</span><select id="tfo"><option value="0" selected>NEC</option><option value="1">Opus</option></select></label>
    <label><span>Transient detector (decides when the NEC core switches to short blocks. Opus is the detector from the CELT core; only the decision is borrowed, not CELT's per-band handling. Sensitivity below applies to both)</span><select id="td"><option value="0" selected>NEC</option><option value="1">Opus</option></select></label>
    <label><span>Transient sensitivity</span><select id="ts"><option value="0">Off (no short blocks)</option><option value="25">25%</option><option value="50">50%</option><option value="100" selected>100% (default)</option><option value="200">200%</option><option value="400">400%</option></select></label>
    <label><span>Maximum short-block split (a frame that switches is cut into at most this many blocks; fewer, longer blocks keep more frequency resolution for the low mids at a cost in time resolution)</span><select id="tmx"><option value="0">8 blocks (as before)</option><option value="1">4 blocks</option><option value="2" selected>2 blocks</option></select></label>
    <label><span>Pulse bandwidth (Hz, 0 = auto)</span><input id="bw" type="number" min="0" max="24000" step="100" value="0"></label>
    <label><span>Steady high bands (like CELT, gives quiet bands above 4 kHz a share that depends less on their level, so their pulses flicker less and reach higher; more = fewer bits for everything else)</span><select id="hs"><option value="0" selected>Off</option><option value="1">25%</option><option value="2">50%</option><option value="3">75%</option><option value="4">100%</option></select></label>
    <label><span>Pulse allocation tilt (bigger = brighter)</span><select id="tilt"><option value="0" selected>Auto (slight treble cut by bitrate)</option><option value="2">+1.3 dB/kHz (brightest)</option><option value="4">+1.1 dB/kHz</option><option value="8">+0.75 dB/kHz</option><option value="12">+0.38 dB/kHz</option><option value="16">Flat</option><option value="20">-0.38 dB/kHz</option><option value="24">-0.75 dB/kHz</option><option value="28">-1.1 dB/kHz (darkest)</option></select></label>
    <label><span>Pulse limit (highest pulse-coded frequency; above it noise only)</span><select id="pulse"><option value="0" selected>Auto (5 kHz + half the rate above 8 kbps)</option><option value="6000">6 kHz</option><option value="8000">8 kHz</option><option value="10000">10 kHz</option><option value="12000">12 kHz</option><option value="14000">14 kHz</option><option value="16000">16 kHz</option><option value="18000">18 kHz</option><option value="20000">20 kHz (full)</option></select></label>
    <label><span>Pulse search</span><select id="rdoq"><option value="0" selected>Nearest codeword</option><option value="-1">CELT (Opus)</option><option value="100">Rate-distortion optimised (slower)</option></select></label>
    <label><span>Temporal noise shaping (long frames)</span><select id="tns"><option value="0" selected>Off</option><option value="14">On (gain 1.4)</option><option value="12">On, sensitive (gain 1.2)</option></select></label>
    <label><span>Floor strength (minimum pulses in quiet high bands; paid for by the mids, so raise Allocation tilt toward mids if they suffer)</span><select id="fl"><option value="0" selected>Off (SNR-optimal)</option><option value="52">Light</option><option value="68">Medium</option><option value="100">Strong</option></select></label>
    <label><span>Floor starts at</span><select id="pn"><option value="4000">4 kHz</option><option value="6000" selected>6 kHz</option><option value="8000">8 kHz</option><option value="10000">10 kHz</option></select></label>
)LBCUI",
R"LBCUI(
    <label><span>Cap over-coded bands (bits above the cap count a quarter; the saving goes to the other bands, e.g. the treble)</span><select id="cp"><option value="0" selected>Off</option><option value="32">Mild (4 bits/coef)</option><option value="24">Medium (3 bits/coef)</option><option value="16">Strong (2 bits/coef)</option></select></label>
    <label><span>Spectral fold-in (noise-filled bands copy the decoded low spectrum instead of pure noise)</span><select id="fd"><option value="0" selected>Off</option><option value="1">Adaptive (tonal sources only)</option><option value="2">Strong</option></select></label>
    <label><span>Stereo coding (Auto switches Mid/Side per frame)</span><select id="sm"><option value="0" selected>Auto (Mid/Side or Left/Right)</option><option value="1">Left/Right only</option><option value="2">Mid/Side only</option></select></label>
    <label><span>Quiet-band boost (bands below the frame average are treated as louder when sharing bits: Light 25%, Medium 50%, Strong 100% of the way to the average; fewer are left to noise filling)</span><select id="qb"><option value="0" selected>Off</option><option value="1">Light</option><option value="2">Medium</option><option value="3">Strong</option></select></label>
    <label><span>MDCT + BWE: low-band core (gain control lowers pre-echo before attacks at no SNR cost)</span><select id="bc"><option value="0">MDCT</option><option value="3" selected>MDCT + gain control</option></select></label>
    <label><span>MDCT + BWE: high-band level precision (smoother level track = fewer bits for the high band, more for the core)</span><select id="bl"><option value="0">Normal</option><option value="1" selected>Reduced (about -25% high-band bits)</option><option value="2">Low (about -45%)</option></select></label>
    <label><span>MDCT + BWE: high-band detail (finer bands and level steps = a more accurate high band, more bits; overrides the band count)</span><select id="bd"><option value="0" selected>Normal</option><option value="1">Fine (about 20 bands)</option><option value="2">Finest (about 35 bands, 1.5 dB steps)</option></select></label>
    <label><span>MDCT + BWE: high-band band count (fewer bands = fewer bits, coarser spectral tilt)</span><select id="bn"><option value="3" selected>Auto (fewer bands below 4.5 kbps total)</option><option value="0">Normal (8 bands at 40 kHz)</option><option value="1">Fewer (about 6)</option><option value="2">Fewest (about 4)</option></select></label>
    <label><span>Stereo: parametric stereo (all modes) sends a mono downmix plus per-band level difference, coherence and phase difference, like HE-AAC v2. The other choices apply to MDCT + BWE only: Auto codes Mid and Side as two streams (Side gets bits by its energy, a near-mono Side is dropped)</span><select id="st"><option value="0" selected>Auto (MDCT + BWE: Mid/Side; music mode: the stereo coding mode above)</option><option value="1">MDCT + BWE: off (left = right)</option><option value="2">MDCT + BWE: more Side bits</option><option value="3">Parametric stereo</option></select></label>
    <label><span>Parametric stereo residual blocks (long blocks smear the coding noise of the side channel in time, which sounds like reverb)</span><select id="rk"><option value="0" selected>Short</option><option value="1">Very short</option><option value="2">Long (old behaviour)</option></select></label>
    <label><span>Parametric stereo side floor (mid floor coverage for the side channel: the residual codes real side signal up to this edge. Needs the residual switched on, and takes its bit share from that setting; does nothing when the residual is Off. A higher edge spreads the same bits thinner)</span><select id="se"><option value="0" selected>Off</option><option value="1">6.5 kHz</option><option value="2">8 kHz</option><option value="3">10 kHz</option><option value="4">13 kHz</option><option value="5">16 kHz</option></select></label>
    <label><span>Parametric stereo residual bits (the residual is the coded part of the side channel; more bits make it cleaner and leave fewer for the main signal. Capped at half the bitrate)</span><select id="rb"><option value="0" selected>Normal</option><option value="1">More (x1.5)</option><option value="2">Most (x2)</option></select></label>
    <label><span>Parametric stereo phase difference (the left/right phase shift it recreates. High in the spectrum it can land near 180 degrees, which sounds bad on speakers and cancels in mono)</span><select id="pi"><option value="0" selected>Up to 2 kHz</option><option value="1">Up to 6 kHz (as before)</option><option value="2">Off (channels never shifted)</option></select></label>
    <label><span>Parametric stereo width effect (how the invented part of the side is made; Diffuse can sound like reverb. Costs no bits)</span><select id="dc"><option value="0" selected>Diffuse (all-pass)</option><option value="1">Short (less reverb)</option><option value="2">Phase only (no reverb)</option></select></label>
    <label><span>Parametric stereo side fill above 2 kHz (parametric stereo invents part of the side channel to keep the width; lower it if that sounds like noise. Narrows the stereo image, costs no bits. Off and Mono work only with Stereo set to Parametric stereo)</span><select id="sdw"><option value="0" selected>Full</option><option value="1">Reduced (70%)</option><option value="2">Low (45%)</option><option value="3">Very low (25%)</option><option value="4">Off (nothing invented)</option><option value="5">Mono above 2 kHz (test: no side channel at all up there)</option></select></label>
    <label><span>Parametric stereo data (less data = longer parameter period, fewer bands and steadier values)</span><select id="psd"><option value="0" selected>Normal</option><option value="1">Less</option><option value="2">Least</option></select></label>
    <label><span>Parametric stereo residual (xHE-AAC style: below the edge the side channel is predicted from the downmix and what the prediction misses is coded as a waveform, so low frequencies keep their true stereo image instead of a synthetic one. Takes bits from the downmix: Low 0-2 kHz 11.5%, Normal 0-3 kHz 20%, High 0-5 kHz 32% of the bitrate)</span><select id="psr"><option value="0">Off</option><option value="1">Low</option><option value="2" selected>Normal</option><option value="3">High</option></select></label>
    <label><span>MDCT + BWE: crossover between the core and the high-band extension (Hz, 3000-10000; above 4000 the core is always MDCT; limited by the sample rate)</span><input id="fx" type="number" min="3000" max="10000" step="100" value="4000"></label>
    <label><span>Side channel allocation (bits given to the Side / second channel in Mid/Side frames. More bits means fewer noise-filled Side bands but a thinner Mid)</span><select id="pb"><option value="3">Much less (-15 dB)</option><option value="2">Less (-9 dB)</option><option value="1">Slightly less (-4.5 dB)</option><option value="0" selected>Default</option><option value="4">Slightly more (+3 dB)</option><option value="5">More (+6 dB)</option><option value="6">Much more (+9 dB)</option><option value="7">Maximum (+12 dB)</option></select></label>
    <label><span>Rate control (Off: every frame stays close to the target bitrate. Constrained: a bit reservoir lets frames borrow, the file averages the target. On: variable bitrate, hard frames get more bits and easy ones fewer, still averaging the target)</span><select id="vb"><option value="0">Off (constant bitrate)</option><option value="1" selected>Constrained</option><option value="2">On (variable bitrate)</option></select></label>
    <label><span>VBR intensity (1 = gentle, 10 = frames follow their difficulty strongly)</span><select id="vi"><option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option><option value="5" selected>5</option><option value="6">6</option><option value="7">7</option><option value="8">8</option><option value="9">9</option><option value="10">10</option></select></label>
    <label><span>VBR transient boost (extra bits for frames with attacks, which are coded as short blocks; only with Rate control On)</span><select id="vt"><option value="0">Off</option><option value="1">Low (+25%)</option><option value="2" selected>Medium (+50%)</option><option value="3">High (+100%)</option></select></label>
    <label><span>Mid-frequency floor (minimum bits per coefficient for the 300 Hz - 5 kHz bands, so mids are coded rather than noise-filled; limited to 3/4 of the frame budget, so at low bitrates the floor is lowered automatically)</span><select id="mf"><option value="0" selected>Off</option><option value="2">1/4 bit</option><option value="4">1/2 bit</option><option value="6">3/4 bit</option><option value="8">1 bit</option><option value="16">2 bits</option><option value="24">3 bits</option><option value="32">4 bits</option><option value="40">5 bits</option><option value="48">6 bits</option></select></label>
    <label><span>Mid floor upper edge (the mid-frequency floor covers 300 Hz up to this frequency; a higher edge keeps more treble bands coded with real pulses instead of noise, at the cost of the bass and low mids; to get past about 12 kHz also raise the pulse bandwidth)</span><select id="mh"><option value="0" selected>5 kHz</option><option value="1">8 kHz</option><option value="2">10 kHz</option><option value="3">12 kHz</option><option value="4">14 kHz</option><option value="5">16 kHz</option><option value="6">18 kHz</option><option value="7">20 kHz</option></select></label>
    <label><span>Mid floor coverage (when the budget is too small for the floor in every band up to the upper edge, lower the floor instead of dropping the upper bands, so real pulses reach the edge for the band replication)</span><select id="mc"><option value="0" selected>Off (drop upper bands)</option><option value="1">On (taper the floor)</option></select></label>
    <label><span>Mid floor budget (the most of each frame the floor may take. A smaller budget lowers the floor evenly across its range and leaves more bits for the loud bass and low mids; use with coverage on, so it stays up to the upper edge)</span><select id="mx"><option value="0" selected>3/4 of the frame</option><option value="1">1/2 (lower floor, fuller bass / low mids)</option><option value="2">1/3 (lowest floor)</option></select></label>
    <label><span>Minimum pulse density (a pulse band with only a handful of pulses, e.g. 4 in 32 bins, has loud spikes that jump from frame to frame and toggle on and off, heard as warble in the mids; this rounds such bands to none or up to a minimum, so they are either noise-filled or properly coded; the bits move to other bands)</span><select id="mn"><option value="0" selected>Off</option><option value="1">Light (1 pulse per 7 bins)</option><option value="2">Normal (1 per 6 bins)</option><option value="3">Strong (1 per 4 bins)</option></select></label>
    <label><span>Minimum pulse density applies up to (with density on, limiting it to the mids keeps them full while the bands above may take just a few pulses, so the top is still reached)</span><select id="mdt"><option value="0" selected>Everywhere</option><option value="1">4 kHz</option><option value="2">5 kHz</option><option value="3">6 kHz</option><option value="4">8 kHz</option></select></label>
    <label><span>Multithreading (browser version: files of 30 s or more are cut into segments that encode / decode in parallel; the joins cost a little efficiency and are cross-faded)</span><select id="th"><option value="auto" selected>Auto (up to 4 threads)</option><option value="1">Off</option><option value="2">2 threads</option><option value="4">4 threads</option><option value="8">8 threads</option></select></label>
)LBCUI",
R"LBCUI(    <label><span>Segment overlap (multithreading and long files: audio coded twice around every cut and cross-faded; shorter overlaps waste fewer bits, none gives hard joins and is for testing)</span><select id="ov"><option value="250" selected>0.25 s (default)</option><option value="0">None (testing: hard joins)</option><option value="100">0.1 s</option><option value="500">0.5 s</option><option value="1000">1 s</option></select></label>
    <label><span>Envelope precision (bits between the band-level envelope and the pulses: a finer level step costs more envelope bits and leaves fewer pulses; the steps in between use the coarser step in a quarter, half or three quarters of the bands. Auto = 1.5 dB steps, 3 dB below 12 kbps per channel)</span><select id="eq"><option value="0" selected>Auto</option><option value="1">1.5 dB (finest)</option><option value="2">1.5 dB, 1/4 of the bands 3 dB</option><option value="3">1.5 dB, 1/2 of the bands 3 dB</option><option value="4">1.5 dB, 3/4 of the bands 3 dB</option><option value="5">3 dB</option><option value="7">3 dB, 1/2 of the bands 6 dB</option><option value="9">6 dB (coarsest)</option></select></label>
    <label><span>Masking model (experimental, NEC core: loud or partly hidden frequency areas accept more noise, and their bits go to quieter, exposed bands. Lowers SNR and can add noise to the lows and mids, so compare by ear)</span><select id="mk"><option value="0" selected>Off</option><option value="1">Mild</option><option value="2">Medium</option><option value="3">Strong</option></select></label>
    <label><span>Presence region weight (2-6 kHz: the allocator treats these bands as louder, so they get more pulses and less of the noisy, filled-in sound between harmonics; the bits come from the bass and low mids)</span><select id="pr"><option value="0" selected>Off</option><option value="1">Mild (+3 dB)</option><option value="2">Medium (+6 dB)</option><option value="3">Strong (+12 dB)</option></select></label>
    <label><span>Band priority (allocation order when bits are short: mids 300 Hz-2 kHz first, then bass below 300 Hz, then presence 2-5 kHz, then treble above 5 kHz; strength is how much extra weight the higher-priority bands get)</span><select id="bp"><option value="0" selected>Off (flat)</option><option value="1">Mild</option><option value="2">Medium</option><option value="3">Strong</option></select></label>
    )LBCUI",
R"LBCUI(    <label><span>Bandwidth extension (copies the whitened decoded low band into the noise-only treble; the crossover is the Pulse bandwidth above, 0 = auto)</span><select id="sbr"><option value="0" selected>Off</option><option value="1">Fixed mix</option><option value="2">Signalled per band</option><option value="3">Signalled + harmonic transposition (eSBR)</option></select></label>
    <label><span>Treble envelope detail above the pulse bandwidth (finer level steps, then narrower bands, for the noise-filled / eSBR treble; costs bits: roughly +0.2 / +0.5 / +1 kbps)</span><select id="hd"><option value="0">Normal (wide bands, coarse level steps, as before)</option><option value="1">Fine (finer level steps)</option><option value="2" selected>Finer (finer steps + narrower bands)</option><option value="3">Finest (finer steps + narrowest bands)</option></select></label>
    <label><span>Bandwidth extension source start</span><select id="ss"><option value="0">1 kHz</option><option value="1" selected>2 kHz</option><option value="2">3 kHz</option><option value="3">4 kHz</option></select></label>
    <label><span>Transient sharpening (playback only, costs no bits: where the treble is a train of short clicks, as in a distorted kick, turns down the coding noise between them)</span><select id="tsh"><option value="1" selected>Normal</option><option value="2">Strong (cuts deeper between the clicks)</option><option value="0">Off</option></select></label>
    <label style="grid-column:1/-1"><span>Noise fill (decoder test: switch regions off to hear what each contributes)</span><span class="row" style="flex-wrap:wrap;gap:6px 18px"><span class="row"><input id="nfall" type="checkbox" checked> all noise fill</span><span class="row"><input id="nf0" type="checkbox" checked> below 2 kHz</span><span class="row"><input id="nf1" type="checkbox" checked> 2-6 kHz</span><span class="row"><input id="nf2" type="checkbox" checked> 6-12 kHz</span><span class="row"><input id="nf3" type="checkbox" checked> above 12 kHz</span><span class="row"><input id="nf4" type="checkbox" checked> bands above the pulse bandwidth</span><span class="row"><input id="nf5" type="checkbox" checked> parametric stereo fill</span></span></label>
  </div>
  </details>
  <div class="row" style="margin-top:14px">
    <button id="encode" class="primary" disabled>Encode &amp; decode</button>
    <div id="barwrap"><div id="bar"></div></div>
    <span id="stage"></span>
  </div>
</section>

<section id="ressec" style="display:none">
  <h2>3. Result</h2>
  <div id="stats"></div>
  <div id="segsec" style="display:none"><label class="bitsel"><span>Segments (multithreaded encode)</span></label><div id="segs"></div></div>
  <div id="bitsec"><label class="bitsel"><span>Bit usage breakdown</span><select id="bu"><option value="0">Off</option><option value="5" selected>Top 5</option><option value="99">Everything</option></select></label><div id="bits"></div></div>
  <div class="row" style="margin-top:12px">
    <a id="dlLbc" class="btn disabled" download>Download .lbc</a>
    <a id="dlWav" class="btn disabled" download>Download decoded .wav</a>
    <button id="openBtn">Open a .lbc file&hellip;</button>
    <input id="openLbc" type="file" accept=".lbc" hidden>
  </div>
</section>

<section>
  <h2>4. Listen &amp; compare</h2>
  <div class="row" style="margin-bottom:10px">
    <button id="play" disabled>Play</button>
    <span class="seg">
      <button id="btnA" disabled>A &middot; original</button><button id="btnB" disabled class="on">B &middot; decoded</button>
    </span>
    <label class="row"><input id="loopChk" type="checkbox"> loop selection</label>
    <label class="row"><input id="match" type="checkbox" checked> match loudness</label>
    <span id="time" class="hint">0:00.0 / 0:00.0</span>
    <span class="sp" style="flex:1"></span>
    <button id="zin" disabled>+</button><button id="zout" disabled>&minus;</button><button id="zfit" disabled>Fit</button>
  </div>
  <div id="ruler"></div>
  <div id="wrap">
    <canvas id="cvA"></canvas><canvas id="cvB"></canvas><canvas id="cvE"></canvas>
    <div style="margin:6px 0;font-size:12px">Spectrogram frequency axis: <select id="sc"><option value="lin" selected>Linear</option><option value="log">Exponential (log)</option><option value="bark">Bark</option><option value="erb">ERB</option></select></div>
    <div id="sel"></div><div id="head"></div>
  </div>
  <div class="hint" style="margin-top:6px">Spectrograms: <b>original</b>, <b>decoded</b>, <b>error</b> (original &minus; decoded, same colour scale). Click = seek, drag = select a loop region, wheel = zoom, double-click = fit. Keys: space = play/pause, A / B = switch, L = loop.</div>
</section>

<section>
  <h2>Log</h2>
  <div id="log"></div>
</section>
</main>
<script>
'use strict';
/* ---------- pure helpers (unit-tested under node) ---------- */
function encodeWav16(chans, sr) {
  var nch = chans.length, n = chans[0].length, dsz = n * nch * 2;
  var buf = new ArrayBuffer(44 + dsz), v = new DataView(buf);
  function wr(o, s) { for (var i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); }
  wr(0, 'RIFF'); v.setUint32(4, 36 + dsz, true); wr(8, 'WAVE'); wr(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, nch, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * nch * 2, true); v.setUint16(32, nch * 2, true); v.setUint16(34, 16, true);
  wr(36, 'data'); v.setUint32(40, dsz, true);
  var o = 44;
  for (var i = 0; i < n; i++) for (var c = 0; c < nch; c++) {
    var x = chans[c][i]; x = x < -1 ? -1 : (x > 1 ? 1 : x);
    v.setInt16(o, Math.round(x < 0 ? x * 32768 : x * 32767), true); o += 2;
  }
  return buf;
}
function fft(re, im) {                       /* in-place radix-2, forward */
  var n = re.length, i, j, k, m;
  for (i = 1, j = 0; i < n; i++) {
    var bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { var t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (var len = 2; len <= n; len <<= 1) {
    var ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), half = len >> 1;
    for (i = 0; i < n; i += len) {
      var cr = 1, ci = 0;
      for (k = 0; k < half; k++) {
        var a = i + k, b = a + half;
        var xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        var nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}
var FFTN = 1024;
var HANN = (function () { var w = new Float32Array(FFTN); for (var i = 0; i < FFTN; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (FFTN - 1)); return w; })();
/* dB (re. a full-scale sine) of the FFTN/2 bins of a window centred on sample `center` */
function specColumn(x, center, out, re, im) {
  var s = center - FFTN / 2, i;
  for (i = 0; i < FFTN; i++) { var k = s + i; re[i] = (k >= 0 && k < x.length ? x[k] : 0) * HANN[i]; im[i] = 0; }
  fft(re, im);
  for (i = 0; i < FFTN / 2; i++) out[i] = 20 * Math.log10(Math.sqrt(re[i] * re[i] + im[i] * im[i]) / (FFTN / 4) + 1e-9);
}
var LUT = (function () {                     /* inferno-like colour map */
  var stops = [[0, 0, 0, 4], [.25, 60, 15, 110], [.5, 170, 45, 95], [.75, 240, 120, 30], [1, 252, 255, 164]];
  var t = new Uint8Array(256 * 3);
  for (var i = 0; i < 256; i++) {
    var f = i / 255, s = 0; while (s < stops.length - 2 && f > stops[s + 1][0]) s++;
    var a = stops[s], b = stops[s + 1], u = (f - a[0]) / (b[0] - a[0]);
)LBCUI",
R"LBCUI(    for (var c = 0; c < 3; c++) t[i * 3 + c] = Math.round(a[c + 1] + (b[c + 1] - a[c + 1]) * u);
  }
  return t;
})();
function fmtTime(t) { if (!isFinite(t) || t < 0) t = 0; var m = Math.floor(t / 60); return m + ':' + (t - m * 60).toFixed(1).padStart(4, '0'); }
function rmsOf(x) { var s = 0; for (var i = 0; i < x.length; i++) s += x[i] * x[i]; return Math.sqrt(s / Math.max(1, x.length)); }
function monoOf(buf) {
  var n = buf.length, nc = buf.numberOfChannels, m = new Float32Array(n);
  for (var c = 0; c < nc; c++) { var d = buf.getChannelData(c); for (var i = 0; i < n; i++) m[i] += d[i] / nc; }
  return m;
}
if (typeof module !== 'undefined') module.exports = { encodeWav16: encodeWav16, fft: fft, specColumn: specColumn, fmtTime: fmtTime, rmsOf: rmsOf, monoOf: monoOf, LUT: LUT, FFTN: FFTN };

/* ---------- application ---------- */
(function () {
  if (typeof document === 'undefined') return;
  var $ = function (id) { return document.getElementById(id); };
  var S = { name: 'audio', A: null, B: null, mA: null, mB: null, mE: null, lastId: 0, busy: false, mode: 'music' };
  var P = { ctx: null, which: 'B', playing: false, t0: 0, off: 0, src: [], loop: false, la: 0, lb: 0, gB: 1 };
  var V = { t0: 0, t1: 1 };

  function log(msg, err) {
    var d = document.createElement('div'); d.textContent = msg; if (err) d.className = 'err';
    $('log').appendChild(d); $('log').scrollTop = 1e9;
  }
  function ctx() { if (!P.ctx) P.ctx = new (window.AudioContext || window.webkitAudioContext)(); return P.ctx; }
  function dur() { return Math.max(S.A ? S.A.duration : 0, S.B ? S.B.duration : 0); }

  /* ----- settings ----- */
  function nfMask() { return $('nfall').checked ? (($('nf0').checked ? 1 : 0) | ($('nf1').checked ? 2 : 0) | ($('nf2').checked ? 4 : 0) | ($('nf3').checked ? 8 : 0) | ($('nf4').checked ? 16 : 0) | ($('nf5').checked ? 32 : 0)) : 0; }
  var KEYS = ['hqb', 'hqsr', 'hqbl', 'hqen', 'hqst', 'hqbw', 'hqnf', 'hqpu', 'hqsp', 'kbps', 'bc', 'bl', 'bn', 'bd', 'st', 'psd', 'psr', 'fx', 'bu', 'th', 'ov', 'sr', 'chan', 'frame', 'pitch', 'ts', 'td', 'tmx', 'bw', 'back', 'tfb', 'eq', 'pr', 'mx', 'mk', 'sdw', 'rb', 'dc', 'rk', 'se', 'tfo', 'pi', 'tsh', 'nfall', 'nf0', 'nf1', 'nf2', 'nf3', 'nf4', 'nf5', 'tilt', 'pulse', 'rdoq', 'tns', 'fl', 'pn', 'cp', 'fd', 'sm', 'sc', 'qb', 'pb', 'vb', 'vi', 'vt', 'mf', 'bp', 'mh', 'mc', 'sbr', 'hd', 'mn', 'ss', 'hs', 'mdt'];
  function save() {
    try {
      var o = { mode: S.mode };
      KEYS.forEach(function (k) { o[k] = $(k).type === 'checkbox' ? $(k).checked : $(k).value; });
      localStorage.setItem('lbc-ui', JSON.stringify(o));
    } catch (e) { /* storage may be unavailable */ }
  }
  function load() {
    try {
      var o = JSON.parse(localStorage.getItem('lbc-ui') || 'null'); if (!o) return;
      KEYS.forEach(function (k) { if (o[k] !== undefined) { if ($(k).type === 'checkbox') $(k).checked = !!o[k]; else $(k).value = o[k]; } });
      if (o.mode) { S.mode = o.mode; var r = document.querySelector('input[name=mode][value=' + o.mode + ']'); if (r) r.checked = true; }
    } catch (e) { /* ignore */ }
  }
  function applyMode(m, preset) {
    S.mode = m;
    var hq = m === 'hq';  // HQ has its own few settings; the low-bitrate ones do not apply
    $('hqbox').style.display = hq ? '' : 'none'; $('adv').style.display = hq || m === 'lossless' ? 'none' : '';
    ['kbps', 'sr', 'frame', 'pitch'].forEach(function (id) { $(id).closest('label').style.display = hq || m === 'lossless' ? 'none' : ''; });
    if (m === 'lossless') { $('modehint').textContent = 'Bit-exact lossless coding of 16-bit stereo WAV files. No settings.'; return; }
    if (hq) { $('modehint').textContent = 'Transparent-leaning quality at 96-512 kbps: short blocks, fine envelope, real pulses up to the coded bandwidth, no noise filling or bandwidth extension. Upload WAV to keep sample rates above the browser\'s own.'; return; }
    $('modehint').textContent = m === 'bwe'
      ? 'The MDCT codec codes everything below the crossover (default 4 kHz) at a reduced sample rate. Everything above it, up to half the codec sample rate, is a parametric high band: a few band levels per frame, noise shaped to them and modulated by the pitch pulsing of the decoded low band. Pick the codec sample rate: 16 kHz = up to 8 kHz, 24 = 12, 32 = 16, 40 = 20.'
      : '32/40 kHz, block switching, noise filling. Aimed at music at 5-32 kbps.';
    if (!preset) return;
    if (m === 'bwe') { $('sr').value = '32000'; $('chan').value = 'auto'; $('frame').value = '0'; $('kbps').value = '6'; }
    else { $('sr').value = '32000'; $('chan').value = 'auto'; $('frame').value = '0'; $('kbps').value = '16'; }
    $('kbpsv').textContent = $('kbps').value;
  }

  /* ----- very long files: handled a segment at a time, so only about two minutes of audio is in memory -----
     The browser's own decoder cannot load hours of audio into one buffer. Above LONG_SEC a WAV or MP3 file is read in pieces,
     each piece is coded on its own, and the results are joined into the same NECM container the codec uses for long clips.
     There is no A/B player or spectrogram in this mode, only the two downloads. */
  var LONG_SEC = 3600, LONG_CHUNK = 120, LONG_OV = 0.25;
  async function bytesOf(blob) { return new Uint8Array(await blob.arrayBuffer()); }
  function tagAt(b, o) { return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]); }
  async function wavSource(file) {
    var fmt = null, o = 12;
    while (o + 8 <= file.size) {
      var h = await bytesOf(file.slice(o, o + 8)), id = tagAt(h, 0), sz = new DataView(h.buffer).getUint32(4, true);
      if (id === 'fmt ') fmt = await bytesOf(file.slice(o, o + 8 + sz + (sz & 1)));
      if (id === 'data') {
        if (!fmt) return null;
        var f = new DataView(fmt.buffer), ch = f.getUint16(10, true), sr = f.getUint32(12, true), align = f.getUint16(20, true), off = o + 8;
        if (!ch || !sr || !align) return null;
        if (sz === 0xFFFFFFFF || off + sz > file.size) sz = file.size - off;
        var frames = Math.floor(sz / align);
        return { sr: sr, ch: ch, frames: frames, read: async function (a, b) {
          var n = (b - a) * align, hd = new Uint8Array(12 + fmt.length + 8), v = new DataView(hd.buffer);
          hd.set([82, 73, 70, 70], 0); v.setUint32(4, hd.length - 8 + n, true); hd.set([87, 65, 86, 69], 8); hd.set(fmt, 12);
          hd.set([100, 97, 116, 97], 12 + fmt.length); v.setUint32(16 + fmt.length, n, true);
          return new Blob([hd, file.slice(off + a * align, off + b * align)]);
        } };
      }
      o += 8 + sz + (sz & 1);
    }
    return null;
  }
  function mp3Header(b, o) {  // MPEG layer III frame header -> {len, sr, spf, ch} or null
    if (b[o] !== 255 || (b[o + 1] & 224) !== 224) return null;
    var ver = (b[o + 1] >> 3) & 3, layer = (b[o + 1] >> 1) & 3, bi = b[o + 2] >> 4, si = (b[o + 2] >> 2) & 3;
    if (ver === 1 || layer !== 1 || bi === 0 || bi === 15 || si === 3) return null;
    var br = (ver === 3 ? [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320] : [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160])[bi];
    var sr = [44100, 48000, 32000][si] / (ver === 3 ? 1 : ver === 2 ? 2 : 4), spf = ver === 3 ? 1152 : 576;
    return { len: Math.floor(spf / 8 * br * 1000 / sr) + ((b[o + 2] >> 1) & 1), sr: sr, spf: spf, ch: (b[o + 3] >> 6) === 3 ? 1 : 2 };
  }
  async function mp3Source(file) {
    var h = await bytesOf(file.slice(0, 10)), start = 0;
    if (h[0] === 73 && h[1] === 68 && h[2] === 51) start = 10 + ((h[6] << 21) | (h[7] << 14) | (h[8] << 7) | h[9]) + ((h[5] & 16) ? 10 : 0);
    var offs = [], first = null, lead = 0, trail = 0, BLOCK = 4194304, pos = start, buf = new Uint8Array(0), base = start, end = start;
    while (pos + 4 <= file.size) {
      if (pos + 4096 > base + buf.length && base + buf.length < file.size) { base = pos; buf = await bytesOf(file.slice(pos, pos + BLOCK)); }
      var o = pos - base, m = mp3Header(buf, o);
      if (m && first && (m.sr !== first.sr || m.spf !== first.spf)) m = null;
      if (m && !first) { var nx = mp3Header(buf, o + m.len); if (!nx || nx.sr !== m.sr) m = null; }  // the first frame must be followed by another one
      if (!m) { if (!first && pos - start > 65536) return null; pos++; continue; }
      if (!first) {
        first = m;
        var s = String.fromCharCode.apply(null, buf.subarray(o, o + Math.min(m.len, 64)));
        if (s.indexOf('Xing') >= 0 || s.indexOf('Info') >= 0) {  // a header-only frame, no audio; a LAME / Lavc tag in it gives the encoder delay and padding
          var all = String.fromCharCode.apply(null, buf.subarray(o, o + m.len)), t = all.search(/LAME|Lavc|Lavf/);
          if (t >= 0 && t + 24 <= m.len) { lead = ((buf[o + t + 21] << 4) | (buf[o + t + 22] >> 4)) + 529; trail = Math.max(0, (((buf[o + t + 22] & 15) << 8) | buf[o + t + 23]) - 529); }
          pos += m.len; continue;
        }
      }
      offs.push(pos); pos += m.len; end = Math.min(pos, file.size);
    }
    if (!first || offs.length < 20) return null;
    var spf = first.spf, sr = first.sr, ch = first.ch, frames = offs.length * spf - lead - trail;
    return { sr: sr, ch: ch, frames: frames, read: async function (a, b) {
      // ten frames of run-in cover the bit reservoir and the filter bank; they are decoded and dropped
      var k = Math.max(0, Math.floor((a + lead) / spf) - 10), k1 = Math.min(offs.length, Math.ceil((b + lead) / spf) + 1);
      var data = await file.slice(offs[k], k1 < offs.length ? offs[k1] : end).arrayBuffer();
      var d = await new OfflineAudioContext(ch, 1, sr).decodeAudioData(data), skip = a + lead - k * spf, chans = [];
      for (var c = 0; c < ch; c++) { var x = new Float32Array(b - a); x.set(d.getChannelData(Math.min(c, d.numberOfChannels - 1)).subarray(skip, skip + (b - a))); chans.push(x); }
      return new Blob([encodeWav16(chans, sr)]);
    } };
  }
  async function longSource(file) {  // a source read in pieces, or null when the file is short enough (or of a kind) for the ordinary path
    var h = await bytesOf(file.slice(0, 12)), src = null;
    if (tagAt(h, 0) === 'RIFF' && tagAt(h, 8) === 'WAVE') src = await wavSource(file);
    else if (file.size > LONG_SEC * 4000 && (/\.mp3$/i.test(file.name) || file.type === 'audio/mpeg')) src = await mp3Source(file);
    return src && src.frames / src.sr > LONG_SEC ? src : null;
  }
  function longPlan(src) {
    var N = src.frames, cf = Math.round(LONG_CHUNK * src.sr), ov = Math.round(LONG_OV * src.sr), plan = [];
    for (var s = 0; s < N; s += cf) plan.push({ s: s, e: Math.min(N, s + cf) });
    if (plan.length > 1 && plan[plan.length - 1].e - plan[plan.length - 1].s < 2 * src.sr) { var l = plan.pop(); plan[plan.length - 1].e = l.e; }
    plan.forEach(function (p) { p.a = Math.max(0, p.s - ov); p.b = Math.min(N, p.e + ov); });
    return plan;
  }
  // joins decoded segments (16-bit WAV, in order) with the same cross-fade as the codec's own joiner, keeping only the overlap in memory
  function wavJoiner(inSr) {
    var parts = [], tail = null, total = 0, ch = 0, sr = 0;
    return {
      add: function (ab, start, nextStart) {
        var v = new DataView(ab); ch = v.getUint16(22, true); sr = v.getUint32(24, true);
        var pcm = new Int16Array(ab, 44, (ab.byteLength - 44) >> 1), n = Math.floor(pcm.length / ch), g = Math.round(start * sr / inSr);
        if (tail) { var ovl = Math.min(n, tail.length / ch); for (var j = 0; j < ovl; j++) for (var c = 0; c < ch; c++) { var w = (j + 0.5) / ovl, k = j * ch + c; pcm[k] = Math.round(tail[k] * (1 - w) + pcm[k] * w); } }
        var keep = nextStart == null ? n : Math.max(0, Math.min(n, Math.round(nextStart * sr / inSr) - g));
        parts.push(new Blob([pcm.slice(0, keep * ch)])); total += keep * ch * 2;
        tail = keep < n ? pcm.slice(keep * ch, n * ch) : null;
      },
      blob: function () {
        var hd = new Uint8Array(44), v = new DataView(hd.buffer);
        hd.set([82, 73, 70, 70], 0); v.setUint32(4, 36 + total, true); hd.set([87, 65, 86, 69, 102, 109, 116, 32], 8);
        v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, ch, true); v.setUint32(24, sr, true); v.setUint32(28, sr * ch * 2, true); v.setUint16(32, ch * 2, true); v.setUint16(34, 16, true);
        hd.set([100, 97, 116, 97], 36); v.setUint32(40, total, true);
        return new Blob([hd].concat(parts), { type: 'audio/wav' });
      }
    };
  }
  function offer(id, blob, name) {
    var a = $(id); if (a.href.indexOf('blob:') === 0) URL.revokeObjectURL(a.href);
    a.href = URL.createObjectURL(blob); a.download = name; a.className = 'btn';
  }
  function showLongResult() {  // the result section holds the download buttons; its statistics do not apply to a long file
    $('ressec').style.display = ''; $('stats').innerHTML = ''; $('segsec').style.display = 'none'; $('bitsec').style.display = 'none';
  }
  async function doEncodeLong() {
    var src = S.long, plan = longPlan(src), join = wavJoiner(src.sr), segs = [], bytes = 0, snr = 0, secs = 0;
    setBusy(true); stopPlay(); $('dlLbc').className = $('dlWav').className = 'btn disabled'; $('ressec').style.display = 'none';
    var t0 = Date.now();
    try {
      for (var i = 0; i < plan.length; i++) {
        var p = plan[i], q = encodeParams(), f = (p.e - p.s) / (p.b - p.a);
        q.set('b', Math.max(1000, Math.round(+q.get('b') * f))); q.set('th', '1');  // the overlap is coded twice, so each piece aims a little lower
        $('stage').textContent = 'segment ' + (i + 1) + ' of ' + plan.length; $('bar').style.width = (100 * i / plan.length) + '%';
        var r = await fetch('/api/encode?' + q.toString(), { method: 'POST', body: await src.read(p.a, p.b) });
        var j = await r.json();
        if (j.error) throw new Error('segment ' + (i + 1) + ': ' + j.error);
        var lbc = await (await fetch('/api/result?id=' + j.id + '&kind=lbc')).blob();
        join.add(await (await fetch('/api/result?id=' + j.id + '&kind=wav')).arrayBuffer(), p.a, i + 1 < plan.length ? plan[i + 1].a : null);
        segs.push({ start: p.a, data: lbc }); bytes += lbc.size;
        var d = (p.e - p.s) / src.sr; snr += d * Math.pow(10, -j.snr / 10); secs += d;
      }
      var hd = new Uint8Array(20 + 8 * segs.length), v = new DataView(hd.buffer);
      hd.set([78, 69, 67, 77], 0); v.setUint32(4, 1, true); v.setUint32(8, segs.length, true); v.setUint32(12, src.sr, true); v.setUint32(16, src.frames, true);
      segs.forEach(function (g, k) { v.setUint32(20 + 8 * k, g.start, true); v.setUint32(24 + 8 * k, g.data.size, true); });
      offer('dlLbc', new Blob([hd].concat(segs.map(function (g) { return g.data; }))), S.name + '.lbc');
      offer('dlWav', join.blob(), S.name + '.decoded.wav');
      showLongResult();
)LBCUI",
R"LBCUI(      log('done: ' + ((bytes + hd.length) * 8 / (src.frames / src.sr) / 1000).toFixed(2) + ' kbps, SNR about ' + (-10 * Math.log10(snr / secs)).toFixed(1) + ' dB, ' + Math.round((Date.now() - t0) / 1000) + ' s. Use the two download buttons.');
    } catch (e) { log('encode failed: ' + e.message, true); }
    $('bar').style.width = '0'; $('stage').textContent = ''; setBusy(false);
  }
  async function openLongLbc(file) {  // a long segmented .lbc: decoded a segment at a time, offered as a download. false = not one of those
    var h = await bytesOf(file.slice(0, 20));
    if (h.length < 20 || tagAt(h, 0) !== 'NECM') return false;
    var v = new DataView(h.buffer), count = v.getUint32(8, true), inSr = v.getUint32(12, true);
    if (!inSr || v.getUint32(16, true) / inSr <= LONG_SEC || count < 2 || count > 4096) return false;
    var t = new DataView(await file.slice(20, 20 + 8 * count).arrayBuffer()), off = 20 + 8 * count, join = wavJoiner(inSr);
    for (var i = 0; i < count; i++) {
      var len = t.getUint32(8 * i + 4, true);
      $('stage').textContent = 'segment ' + (i + 1) + ' of ' + count; $('bar').style.width = (100 * i / count) + '%';
      var r = await fetch('/api/decode?r=1&th=1&nf=' + nfMask() + '&sh=' + $('tsh').value, { method: 'POST', body: await file.slice(off, off + len).arrayBuffer() });
      if (!r.ok) throw new Error((await r.json()).error || r.statusText);
      join.add(await r.arrayBuffer(), t.getUint32(8 * i, true), i + 1 < count ? t.getUint32(8 * i + 8, true) : null); off += len;
    }
    $('dlLbc').className = 'btn disabled'; offer('dlWav', join.blob(), file.name.replace(/\.[^.]+$/, '') + '.decoded.wav'); showLongResult();
    $('bar').style.width = '0'; $('stage').textContent = '';
    log('decoded ' + file.name + '. It is too long to play here: use Download decoded .wav.');
    return true;
  }

  /* ----- loading audio ----- */
  async function loadFile(file) {
    if (!file) return;
    try {
      log('decoding ' + file.name + ' ...');
      var src = await longSource(file);
      if (src) {
        S.long = src; S.A = S.B = null; S.mA = S.mB = S.mE = null; S.name = file.name.replace(/\.[^.]+$/, '');
        $('fileinfo').textContent = file.name + ' \u2014 ' + fmtTime(src.frames / src.sr) + ', ' + src.ch + ' ch, ' + src.sr + ' Hz';
        $('encode').disabled = false; $('ressec').style.display = 'none';
        resetPlayer(); log('loaded as a long file: it is coded piece by piece, with downloads but no player.'); return;
      }
      S.long = null;
      var ab = await file.arrayBuffer();
      S.wavFile = /\.wav$/i.test(file.name) && file.size < 250e6 ? file : null;
      var buf = await ctx().decodeAudioData(ab);
      S.A = buf; S.B = null; S.mB = null; S.mE = null; S.name = file.name.replace(/\.[^.]+$/, '');
      S.mA = monoOf(buf);
      $('fileinfo').textContent = file.name + ' \u2014 ' + fmtTime(buf.duration) + ', ' + buf.numberOfChannels + ' ch, ' + buf.sampleRate + ' Hz';
      $('encode').disabled = false; $('ressec').style.display = 'none';
      resetPlayer(); log('loaded.');
    } catch (e) { log('could not decode this file: ' + e.message, true); }
  }

  /* ----- encode ----- */
  function setBusy(b) { S.busy = b; $('encode').disabled = b || !(S.A || S.long); }
  function encodeParams() {
    if (S.mode === 'lossless') return new URLSearchParams({ mode: 'lossless', back: '0' });
    if (S.mode === 'hq') return new URLSearchParams({ mode: 'hq', b: String(1000 * +$('hqb').value), ch: $('chan').value, back: $('back').checked ? '1' : '0',
      hsr: $('hqsr').value, hbl: $('hqbl').value, hen: $('hqen').value, hst: $('hqst').value, hbw: $('hqbw').value, hnf: $('hqnf').value, hpu: $('hqpu').value, hsp: $('hqsp').value });
    return new URLSearchParams({
      b: Math.round(parseFloat($('kbps').value) * 1000), mode: S.mode, sr: $('sr').value, ch: $('chan').value,
      cv: String(1 + 64 * +$('bc').value + 256 * +$('bl').value + 1024 * +$('bn').value + 4096 * +$('st').value + 16384 * +$('psd').value + 65536 * +$('psr').value + 262144 * +$('bd').value + 1048576 * +$('hd').value), fx: $('fx').value, th: $('th').value, ov: $('ov').value, n: $('frame').value, bw: $('bw').value || '0', ts: String(+$('ts').value + 10000 * +$('tmx').value + 100000 * +$('td').value), pitch: $('pitch').value, tfb: String(+$('tfb').value + 16 * +$('eq').value), nf: nfMask(), sh: $('tsh').value, tilt: $('tilt').value, pulse: $('pulse').value, rdoq: $('rdoq').value, tns: $('tns').value, fl: $('fl').value, pn: $('pn').value, cp: $('cp').value, fd: $('fd').value, sm: $('sm').value, qb: $('qb').value, pb: $('pb').value, vb: $('vb').value, vi: $('vi').value, vt: $('vt').value, mf: $('mf').value, bp: $('bp').value, mh: $('mh').value, mc: String(+$('mc').value + 2 * +$('mn').value + 8 * +$('pr').value + 32 * +$('mx').value + 128 * +$('mk').value + 512 * +$('sdw').value + 4096 * +$('rb').value + 16384 * +$('dc').value + 65536 * +$('rk').value + 262144 * +$('se').value + 2097152 * +$('tfo').value + 8388608 * +$('pi').value + 16777216 * +$('hs').value + 134217728 * +$('mdt').value), sbr: $('sbr').value, hd: $('hd').value, ss: $('ss').value, back: $('back').checked ? '1' : '0'
    });
  }
  async function doEncode() {
    if (S.mode === 'lossless' && (S.long || !S.wavFile)) { log('lossless needs a 16-bit stereo .wav file, short enough to load whole (under 250 MB).', true); return; }
    if (S.long && !S.busy) return doEncodeLong();
    if (!S.A || S.busy) return;
    setBusy(true); stopPlay();
    var nch = Math.min(2, S.A.numberOfChannels), ch = [];
    for (var c = 0; c < nch; c++) ch.push(S.A.getChannelData(c));
    var wav = (S.mode === 'hq' || S.mode === 'lossless') && S.wavFile ? await S.wavFile.arrayBuffer() : encodeWav16(ch, S.A.sampleRate);  // HQ: the file itself keeps its rate and bit depth
    var q = encodeParams();
    var timer = setInterval(poll, 150);
    try {
      log('uploading ' + (wav.byteLength / 1048576).toFixed(1) + ' MB ...');
      var r = await fetch('/api/encode?' + q.toString(), { method: 'POST', body: wav });
      var j = await r.json();
      if (j.error) throw new Error(j.error);
      S.lastId = j.id; showStats(j);
      var w = await fetch('/api/result?id=' + j.id + '&kind=wav');
      S.B = await ctx().decodeAudioData(await w.arrayBuffer());
      afterB();
      log('done: ' + j.kbps.toFixed(2) + ' kbps, ' + (j.snr >= 999 ? 'lossless (checked bit-exact)' : 'SNR ' + j.snr.toFixed(1) + ' dB') + ', encode ' + j.encX.toFixed(0) + 'x realtime.');
    } catch (e) { log('encode failed: ' + e.message, true); }
    clearInterval(timer); $('bar').style.width = '0'; $('stage').textContent = ''; setBusy(false);
  }
  var STAGES = ['', 'preparing', 'encoding', 'decoding', 'finishing'];
  async function poll() {
    try { var j = await (await fetch('/api/progress')).json(); $('bar').style.width = j.p + '%'; $('stage').textContent = (STAGES[j.stage] || '') + ' ' + j.p + '%'; } catch (e) { /* ignore */ }
  }
  function stat(label, val, good) { return '<div class="stat' + (good ? ' good' : '') + '"><span>' + label + '</span><b>' + val + '</b></div>'; }
  function showSegs(j) {
    var el = $('segs'), sec = $('segsec');
    if (!j.segs || j.segs.length < 2) { sec.style.display = 'none'; el.innerHTML = ''; return; }
    var h = '<div class="brow"><b style="text-align:left">segment</b><b style="text-align:left">time</b><b>joined SNR</b><em>kbps</em></div>';
    j.segs.forEach(function (g, i) {
      h += '<div class="brow"><span>' + (i + 1) + '</span><span>' + g.t0.toFixed(1) + ' - ' + g.t1.toFixed(1) + ' s</span><b>' + (g.snr != null ? g.snr.toFixed(1) + ' dB' : g.own != null ? g.own.toFixed(1) + ' dB (own)' : '-') + '</b><em>' + (g.bytes * 8 / (g.t1 - g.t0) / 1000).toFixed(1) + '</em></div>';
    });
    el.innerHTML = h; sec.style.display = '';
  }
  function showBits() {
    var j = S.lastJ, el = $('bits'), n = parseInt($('bu').value, 10) || 0;
    if (!j || !j.bits || !j.bits.length || !n) { el.innerHTML = ''; return; }
    var rows = j.bits.slice().sort(function (a, b) { return b[1] - a[1]; }), tot = j.bytes * 8, secs = j.secs || 1, mx = rows[0][1] || 1, h = '';
    rows.slice(0, n).forEach(function (r) {
      h += '<div class="brow"><span>' + r[0] + '</span><span class="bar"><i style="width:' + (100 * r[1] / mx).toFixed(1) + '%"></i></span><b>' + (r[1] / secs / 1000).toFixed(2) + ' kbps</b><em>' + (100 * r[1] / tot).toFixed(1) + '%</em></div>';
    });
    if (rows.length > n) { var rest = 0; rows.slice(n).forEach(function (r) { rest += r[1]; }); h += '<div class="brow"><span>other (' + (rows.length - n) + ')</span><span class="bar"></span><b>' + (rest / secs / 1000).toFixed(2) + ' kbps</b><em>' + (100 * rest / tot).toFixed(1) + '%</em></div>'; }
    el.innerHTML = h;
  }
  $('bu').addEventListener('change', showBits);
  function showStats(j) {
    $('bitsec').style.display = '';
    var h = '';
    h += stat('actual bitrate', j.kbps.toFixed(2) + ' kbps');
    h += stat('file size', (j.bytes / 1024).toFixed(1) + ' KB');
    h += stat('compression', (j.origBytes / j.bytes).toFixed(0) + ' : 1');
    h += stat('SNR', j.snr >= 999 ? 'lossless' : j.snr.toFixed(1) + ' dB' + (j.segments > 1 ? (j.snrExact ? ' (joined output vs input)' : ' (energy-weighted segments' + (j.snrWhy ? ': ' + j.snrWhy : '') + ')') : ''));
    if (j.segments > 1) h += stat('segments', j.segments + ' segments, ' + (j.threads || 1) + ' thread' + ((j.threads || 1) > 1 ? 's' : '') + ', ' + (j.overlapMs == null ? '?' : j.overlapMs) + ' ms overlap');
    h += stat('encode speed', j.encX.toFixed(0) + 'x realtime', j.encX >= 20);
    h += stat('decode speed', j.decX.toFixed(0) + 'x realtime', j.decX >= 20);
    h += stat('codec', (j.sr / 1000) + ' kHz, ' + j.ch + ' ch, N=' + j.N);
    h += stat('pulse bandwidth', (j.bw / 1000).toFixed(1) + ' kHz');
    h += stat('block switching', j.switchedPct.toFixed(0) + '% of frames');
    h += stat('treble envelope', j.tesPct.toFixed(0) + '% of frames');
    h += stat('band merging', j.mergedPct.toFixed(0) + '% of eligible bands');
    if (j.pitch) h += stat('pitch filter', j.pitchPct.toFixed(0) + '% of frames');
    $('stats').innerHTML = h; $('ressec').style.display = ''; S.lastJ = j; showBits(); showSegs(j);
    var a = $('dlLbc'), b = $('dlWav');
    a.href = '/api/result?id=' + j.id + '&kind=lbc'; a.download = S.name + '.lbc'; a.className = 'btn';
    b.href = '/api/result?id=' + j.id + '&kind=wav'; b.download = S.name + '.decoded.wav'; b.className = 'btn';
  }
  async function openLbc(file) {
    if (!file) return;
    try {
      log('decoding ' + file.name + ' ...');
      if (await openLongLbc(file)) return;
      var r = await fetch('/api/decode?r=1&th=' + $('th').value + '&nf=' + nfMask() + '&sh=' + $('tsh').value, { method: 'POST', body: await file.arrayBuffer() });
      if (!r.ok) throw new Error((await r.json()).error || r.statusText);
      S.B = await ctx().decodeAudioData(await r.arrayBuffer());
      if (!S.A) S.name = file.name.replace(/\.[^.]+$/, '');
      afterB(); log('decoded ' + file.name + '.');
    } catch (e) { log('could not open: ' + e.message, true); }
  }
  function afterB() {
    S.mB = monoOf(S.B);
    if (S.mA) {
      var n = Math.min(S.mA.length, S.mB.length); S.mE = new Float32Array(n);
      for (var i = 0; i < n; i++) S.mE[i] = S.mA[i] - S.mB[i];
      var rb = rmsOf(S.mB), ra = rmsOf(S.mA); P.gB = (rb > 1e-6 && ra > 1e-6) ? Math.max(0.5, Math.min(2, ra / rb)) : 1;
    } else { S.mE = null; P.gB = 1; }
    P.which = 'B'; resetPlayer();
  }

  /* ----- player ----- */
  function pos() {
    if (!P.playing) return P.off;
    var t = P.off + (P.ctx.currentTime - P.t0);
    if (P.loop && P.lb > P.la && t >= P.lb) t = P.la + ((t - P.la) % (P.lb - P.la));
    return Math.min(t, dur());
  }
  function stopSrc() { P.src.forEach(function (x) { if (x) { x.s.onended = null; try { x.s.stop(); } catch (e) { /* already stopped */ } } }); P.src = []; }
  function startPlay() {
    var c = ctx(); c.resume(); stopSrc();
    var off = P.off, useLoop = P.loop && P.lb > P.la;
    if (useLoop && (off < P.la || off >= P.lb)) off = P.la;
    if (off >= dur() - 0.01) off = 0;
    var when = c.currentTime + 0.03;
    function mk(buf, gain) {
      if (!buf) return null;
      var s = c.createBufferSource(); s.buffer = buf;
      var g = c.createGain(); g.gain.value = gain; s.connect(g); g.connect(c.destination);
      if (useLoop) { s.loop = true; s.loopStart = P.la; s.loopEnd = P.lb; }
      s.start(when, off); return { s: s, g: g };
    }
    P.src = [mk(S.A, P.which === 'A' ? 1 : 0), mk(S.B, P.which === 'B' ? ($('match').checked ? P.gB : 1) : 0)];
    P.t0 = when; P.off = off; P.playing = true;
    P.src.forEach(function (x) { if (x) x.s.onended = function () { if (P.playing && !useLoop) { P.playing = false; P.off = 0; ui(); } }; });
    ui(); tick();
  }
  function stopPlay() { if (P.playing) { P.off = pos(); P.playing = false; } stopSrc(); ui(); }
  function togglePlay() { if (!S.A && !S.B) return; if (P.playing) stopPlay(); else startPlay(); }
  function setWhich(w) {
    if (w === 'A' && !S.A) return; if (w === 'B' && !S.B) return;
    P.which = w;
    if (P.playing && P.ctx) {
      var t = P.ctx.currentTime;
      if (P.src[0]) P.src[0].g.gain.setTargetAtTime(w === 'A' ? 1 : 0, t, 0.005);
      if (P.src[1]) P.src[1].g.gain.setTargetAtTime(w === 'B' ? ($('match').checked ? P.gB : 1) : 0, t, 0.005);
    }
    ui();
  }
  function seek(t) { P.off = Math.max(0, Math.min(t, dur())); if (P.playing) startPlay(); else ui(); }
  function resetPlayer() {
    stopPlay(); P.off = 0; P.loop = false; P.la = P.lb = 0; $('loopChk').checked = false;
    V.t0 = 0; V.t1 = Math.max(0.1, dur()); ui(); render();
  }
  function ui() {
    var have = !!(S.A || S.B);
    $('play').disabled = !have; $('play').textContent = P.playing ? 'Pause' : 'Play';
    $('btnA').disabled = !S.A; $('btnB').disabled = !S.B;
    $('btnA').className = P.which === 'A' ? 'on' : ''; $('btnB').className = P.which === 'B' ? 'on' : '';
    ['zin', 'zout', 'zfit'].forEach(function (k) { $(k).disabled = !have; });
    var t = pos();
    $('time').textContent = fmtTime(t) + ' / ' + fmtTime(dur());
    var W = $('wrap').clientWidth || 1, x = (t - V.t0) / (V.t1 - V.t0) * W, h = $('head');
    h.style.display = (have && x >= 0 && x <= W) ? 'block' : 'none'; h.style.left = x + 'px';
    var s = $('sel');
    if (P.lb > P.la) { s.style.display = 'block'; s.style.left = ((P.la - V.t0) / (V.t1 - V.t0) * W) + 'px'; s.style.width = ((P.lb - P.la) / (V.t1 - V.t0) * W) + 'px'; } else s.style.display = 'none';
  }
  function tick() { if (!P.playing) return; ui(); requestAnimationFrame(tick); }

  /* ----- spectrogram rendering ----- */
)LBCUI",
R"LBCUI(  var re = new Float32Array(FFTN), im = new Float32Array(FFTN), col = new Float32Array(FFTN / 2);
  var DBMIN = -100, DBMAX = -10;
  /* frequency axis warps: linear, exponential (log frequency, from 50 Hz), Bark (Traunmuller), ERB-rate (Glasberg & Moore) */
  function axFwd(k, f) { return k === 'log' ? Math.log(Math.max(f, 50)) : k === 'bark' ? 26.81 * f / (1960 + f) - 0.53 : k === 'erb' ? 21.4 * Math.log10(1 + 0.00437 * f) : f; }
  function axInv(k, v) { return k === 'log' ? Math.exp(v) : k === 'bark' ? 1960 * (v + 0.53) / (26.28 - v) : k === 'erb' ? (Math.pow(10, v / 21.4) - 1) / 0.00437 : v; }
  function drawSpec(cv, x, sr, label) {
    var W = cv.clientWidth || 800, H = 150;
    if (cv.width !== W) cv.width = W; if (cv.height !== H) cv.height = H;
    var g = cv.getContext('2d');
    if (!x) { g.fillStyle = '#000'; g.fillRect(0, 0, W, H); return; }
    var img = g.createImageData(W, H), d = img.data, fmax = Math.min(sr / 2, 20000), bins = FFTN / 2, nyq = sr / 2;
    var kind = $('sc') ? $('sc').value : 'lin', ax0 = axFwd(kind, kind === 'log' ? 50 : 0), ax1 = axFwd(kind, fmax), rowB = new Int32Array(H);
    for (var ry = 0; ry < H; ry++) { var rf = axInv(kind, ax0 + (ax1 - ax0) * (1 - (ry + 0.5) / H)); rowB[ry] = Math.max(0, Math.min(bins - 1, Math.floor(rf / nyq * bins))); }
    for (var px = 0; px < W; px++) {
      var t = V.t0 + (px + 0.5) / W * (V.t1 - V.t0);
      specColumn(x, Math.floor(t * sr), col, re, im);
      for (var py = 0; py < H; py++) {
        var b = rowB[py];
        var u = (col[b] - DBMIN) / (DBMAX - DBMIN); u = u < 0 ? 0 : (u > 1 ? 1 : u);
        var k = Math.round(u * 255) * 3, o = (py * W + px) * 4;
        d[o] = LUT[k]; d[o + 1] = LUT[k + 1]; d[o + 2] = LUT[k + 2]; d[o + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    g.fillStyle = 'rgba(255,255,255,.55)'; g.font = '10px sans-serif';
    var ticks = kind === 'lin' ? [0, 4000, 8000, 12000, 16000, 20000] : [100, 200, 500, 1000, 2000, 4000, 8000, 16000];
    for (var ti = 0; ti < ticks.length; ti++) {
      var tf = ticks[ti]; if (tf > fmax) continue;
      var ty = H - (axFwd(kind, tf) - ax0) / (ax1 - ax0) * H;
      g.fillText(tf >= 1000 ? (tf / 1000) + 'k' : String(tf), W - 26, Math.max(10, Math.min(H - 2, ty - 2)));
    }
  }
  var rafPending = false;
  function render() {
    if (rafPending) return; rafPending = true;
    requestAnimationFrame(function () {
      rafPending = false;
      var srA = S.A ? S.A.sampleRate : (S.B ? S.B.sampleRate : 44100);
      drawSpec($('cvA'), S.mA, srA); drawSpec($('cvB'), S.mB, S.B ? S.B.sampleRate : srA); drawSpec($('cvE'), S.mE, srA);
      var r = $('ruler'); r.innerHTML = '';
      var span = V.t1 - V.t0, step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120].find(function (s) { return span / s <= 10; }) || 120;
      for (var t = Math.ceil(V.t0 / step) * step; t <= V.t1; t += step) {
        var sp = document.createElement('span'); sp.style.left = ((t - V.t0) / span * 100) + '%'; sp.textContent = fmtTime(t); r.appendChild(sp);
      }
      ui();
    });
  }
  function zoom(f, cx) {
    var d = dur(); if (!d) return;
    var c = cx === undefined ? (V.t0 + V.t1) / 2 : cx, a = c - (c - V.t0) * f, b = c + (V.t1 - c) * f;
    if (b - a < 0.2) { var m = (a + b) / 2; a = m - 0.1; b = m + 0.1; }
    if (b - a > d) { a = 0; b = d; }
    if (a < 0) { b -= a; a = 0; } if (b > d) { a -= b - d; b = d; }
    V.t0 = Math.max(0, a); V.t1 = b; render();
  }

  /* ----- wiring ----- */
  var drop = $('drop');
  drop.addEventListener('click', function () { $('file').click(); });
  $('file').addEventListener('change', function (e) { loadFile(e.target.files[0]); });
  ['dragenter', 'dragover'].forEach(function (n) { drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.add('over'); }); });
  ['dragleave', 'drop'].forEach(function (n) { drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.remove('over'); }); });
  drop.addEventListener('drop', function (e) { if (e.dataTransfer && e.dataTransfer.files.length) loadFile(e.dataTransfer.files[0]); });
  document.querySelectorAll('input[name=mode]').forEach(function (r) { r.addEventListener('change', function () { applyMode(r.value, true); save(); }); });
  KEYS.forEach(function (k) { $(k).addEventListener('change', save); });
  $('kbps').addEventListener('input', function () { $('kbpsv').textContent = $('kbps').value; });
  $('sc').addEventListener('change', render);
  $('encode').addEventListener('click', doEncode);
  $('openBtn').addEventListener('click', function () { $('openLbc').click(); });
  $('openLbc').addEventListener('change', function (e) { openLbc(e.target.files[0]); });
  $('play').addEventListener('click', togglePlay);
  $('btnA').addEventListener('click', function () { setWhich('A'); });
  $('btnB').addEventListener('click', function () { setWhich('B'); });
  $('loopChk').addEventListener('change', function () { P.loop = $('loopChk').checked; if (P.playing) startPlay(); ui(); });
  $('match').addEventListener('change', function () { if (P.playing) setWhich(P.which); });
  $('zin').addEventListener('click', function () { zoom(0.5); });
  $('zout').addEventListener('click', function () { zoom(2); });
  $('zfit').addEventListener('click', function () { V.t0 = 0; V.t1 = Math.max(0.1, dur()); render(); });
  $('quit').addEventListener('click', async function () {
    try { await fetch('/api/quit'); } catch (e) { /* server closes the connection */ }
    document.body.innerHTML = '<p style="padding:30px;color:#98a1ad">Server stopped. You can close this tab.</p>';
  });
  var wrap = $('wrap'), drag = null;
  function tAt(e) { var r = wrap.getBoundingClientRect(); return V.t0 + (e.clientX - r.left) / (r.width || 1) * (V.t1 - V.t0); }
  wrap.addEventListener('mousedown', function (e) { if (!dur()) return; drag = { x: e.clientX, t: tAt(e), moved: false }; });
  window.addEventListener('mousemove', function (e) {
    if (!drag) return;
    if (Math.abs(e.clientX - drag.x) > 3) drag.moved = true;
    if (drag.moved) { var a = drag.t, b = tAt(e); P.la = Math.max(0, Math.min(a, b)); P.lb = Math.min(dur(), Math.max(a, b)); ui(); }
  });
  window.addEventListener('mouseup', function (e) {
    if (!drag) return;
    if (!drag.moved) { P.la = P.lb = 0; seek(drag.t); }
    else { $('loopChk').checked = true; P.loop = true; if (P.playing) startPlay(); }
    drag = null; ui();
  });
  wrap.addEventListener('wheel', function (e) { if (!dur()) return; e.preventDefault(); zoom(e.deltaY < 0 ? 0.7 : 1.4, tAt(e)); }, { passive: false });
  wrap.addEventListener('dblclick', function () { V.t0 = 0; V.t1 = Math.max(0.1, dur()); render(); });
  window.addEventListener('keydown', function (e) {
    var tg = (e.target && e.target.tagName) || '';
    if (tg === 'INPUT' || tg === 'SELECT' || tg === 'TEXTAREA') return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    else if (e.key === 'a' || e.key === 'A') setWhich('A');
    else if (e.key === 'b' || e.key === 'B') setWhich('B');
    else if (e.key === 'l' || e.key === 'L') { $('loopChk').checked = !$('loopChk').checked; P.loop = $('loopChk').checked; if (P.playing) startPlay(); }
  });
  window.addEventListener('resize', render);

  load(); applyMode(S.mode, false); $('kbpsv').textContent = $('kbps').value;
  ui(); render();
  fetch('/api/ping').then(function (r) { return r.json(); }).then(function (j) { $('srv').textContent = 'local server ' + j.version; }).catch(function () {});
})();
</script>
</body>
</html>

)LBCUI"
    };

#ifdef _WIN32
    typedef SOCKET sock_t;
    static const sock_t kBadSock = INVALID_SOCKET;
    static void closeSock(sock_t s) { closesocket(s); }
#else
    typedef int sock_t;
    static const sock_t kBadSock = -1;
    static void closeSock(sock_t s) { close(s); }
#endif

    static const char* const kVersion = "1.0";
    static bool gPublic = false;  // "web" command: listening on the network
    std::atomic<bool> gStop{ false };
    std::atomic<int> gActive{ 0 };  // connection threads still running
    std::mutex gJobMutex, gStoreMutex;
    struct StoredJob { int id = 0; vector<uint8_t> lbc, wav; };
    std::deque<StoredJob> gStore;
    int gNextId = 1, gPortUsed = 0;

    static bool sendAll(sock_t s, const char* d, size_t n) {
        while (n) {
            size_t chunk = std::min<size_t>(n, 1 << 20);
#ifdef _WIN32
            int k = send(s, d, (int)chunk, 0);
#else
            ssize_t k = send(s, d, chunk, MSG_NOSIGNAL);
#endif
            if (k <= 0) return false;
            d += k; n -= (size_t)k;
        }
        return true;
    }
    static void respond(sock_t s, int code, const char* ctype, const void* body, size_t n) {
        const char* st = code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" : "Error";
        char h[256];
        int hl = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %lu\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", code, st, ctype, (unsigned long)n);
        if (sendAll(s, h, (size_t)hl) && n) sendAll(s, (const char*)body, n);
    }
    static void respondJson(sock_t s, int code, const std::string& j) { respond(s, code, "application/json", j.data(), j.size()); }
    static std::string errJson(const std::string& m) {
        std::string o = "{\"error\":\"";
        for (char c : m) { if (c == '"' || c == '\\') o += '\\'; if ((unsigned char)c >= 32) o += c; }
        return o + "\"}";
    }
    static std::map<std::string, std::string> parseQuery(const std::string& q) {
        std::map<std::string, std::string> m;
        size_t i = 0;
        while (i < q.size()) {
            size_t e = q.find('&', i);
            if (e == std::string::npos) e = q.size();
            std::string kv = q.substr(i, e - i);
            size_t eq = kv.find('=');
            if (eq != std::string::npos) m[kv.substr(0, eq)] = kv.substr(eq + 1);
            i = e + 1;
        }
        return m;
    }
    static int qInt(const std::map<std::string, std::string>& m, const char* k, int def) {
        auto it = m.find(k);
        return it == m.end() || it->second.empty() ? def : atoi(it->second.c_str());
    }
    static std::string qStr(const std::map<std::string, std::string>& m, const char* k, const char* def) {
        auto it = m.find(k);
        return it == m.end() ? std::string(def) : it->second;
    }

    static JobOpts optsFromQuery(const std::map<std::string, std::string>& q) {
        JobOpts o;
        o.p.bitrate = qInt(q, "b", 16000);
        o.bwe = qStr(q, "mode", "music") == "bwe";
        o.hq = qStr(q, "mode", "music") == "hq";
        o.hqo.sr = qInt(q, "hsr", 0); o.hqo.log2N = std::max(6, std::min(9, qInt(q, "hbl", 8))); o.hqo.envStep = std::max(0, std::min(4, qInt(q, "hen", 2)));
        o.hqo.stereo = std::max(0, std::min(2, qInt(q, "hst", 0))); o.hqo.bwCode = std::max(0, std::min(3, qInt(q, "hbw", 0))); o.hqo.spread = qInt(q, "hsp", 0) ? 1 : 0;
        o.hqo.fill = std::max(0, std::min(2, qInt(q, "hnf", 1)));
        o.hqo.pulses = std::max(0, std::min(2, qInt(q, "hpu", 1)));
        o.lossless = qStr(q, "mode", "music") == "lossless";
        o.p.bweFc = std::min(10000, std::max(3000, qInt(q, "fx", 4000)));
        int sr = qInt(q, "sr", 0);
        if (sr > 0) { o.p.sr = sr; o.srSet = true; }
        else o.p.sr = 32000;
        o.mono = qStr(q, "ch", "auto") == "mono";
        int n = qInt(q, "n", 0);
        o.p.log2N = 0;
        if (n != 0) o.p.log2N = n > 0 ? frameCode(n) : -1;
        o.p.bwHz = qInt(q, "bw", 0);
        o.p.tfOpus = (qInt(q, "mc", 0) >> 21) & 1; o.p.psIpd = std::min(2, (qInt(q, "mc", 0) >> 23) & 3); o.p.transSens = qInt(q, "ts", 100) % 100000; o.p.transDet = qInt(q, "ts", 100) / 100000;
        std::string pit = qStr(q, "pitch", "auto");
        if (pit == "on") o.p.pitch = 1; else if (pit == "off") o.noPitch = true;
        o.p.tfBand = qInt(q, "tfb", 0) & 1; o.p.mergeFlat = (qInt(q, "tfb", 0) >> 1) & 3; o.p.envQ4 = (qInt(q, "tfb", 0) >> 4) - 1;
        o.p.sbr = std::min(3, std::max(0, qInt(q, "sbr", 0)));
        o.p.sbrSrc = std::min(3, std::max(0, qInt(q, "ss", 1)));
        o.p.tilt = std::min(31, std::max(0, qInt(q, "tilt", 0)));
        o.p.rdoq = qInt(q, "rdoq", 0);
        o.p.qboost = std::min(3, std::max(0, qInt(q, "qb", 0)));
        o.p.stPs = qInt(q, "pst", 0) ? 1 : 0; o.p.bweOpts = std::min(2147483647, std::max(0, qInt(q, "cv", o.bwe ? 3521 : 0))); if (!o.p.hfDetail) o.p.hfDetail = (o.p.bweOpts >> 20) & 3;  // BWE default: trim -1 dB, gain control on the core, reduced level precision, auto band count
        o.p.midFloor = std::min(48, std::max(0, qInt(q, "mf", 0)));
        o.p.bandPrio = std::min(3, std::max(0, qInt(q, "bp", 0)));
        o.p.midFloorHi = std::min(7, std::max(0, qInt(q, "mh", 0)));
        o.p.mfCover = (qInt(q, "mc", 0) & 1) != 0; o.p.minDen = (qInt(q, "mc", 0) >> 1) & 3; o.p.presence = (qInt(q, "mc", 0) >> 3) & 3; o.p.mfShare = (qInt(q, "mc", 0) >> 5) & 3; o.p.mask = (qInt(q, "mc", 0) >> 7) & 3; o.p.psSide = std::min(5, (qInt(q, "mc", 0) >> 9) & 7); o.p.resBits = std::min(2, (qInt(q, "mc", 0) >> 12) & 3); o.p.psDec2 = std::min(2, (qInt(q, "mc", 0) >> 14) & 3); o.p.resBlk = std::min(2, (qInt(q, "mc", 0) >> 16) & 3); o.p.sideEdge = std::min(5, (qInt(q, "mc", 0) >> 18) & 7); o.p.hfSteady = std::min(4, (qInt(q, "mc", 0) >> 24) & 7); o.p.minDenTo = std::min(4, (qInt(q, "mc", 0) >> 27) & 7);  /* mc bit 0 = coverage, bits 1-2 = minimum pulse density */ o.p.hfDetail = std::min(3, std::max(0, qInt(q, "hd", 0)));
        o.p.vbrMode = std::min(2, std::max(0, qInt(q, "vb", 1)));
        o.p.vbrInt = std::min(10, std::max(1, qInt(q, "vi", 5)));
        o.p.vbrTb = std::min(3, std::max(0, qInt(q, "vt", 2)));
        o.p.psBias = std::min(7, std::max(0, qInt(q, "pb", 0)));
        o.p.stereo = std::min(2, std::max(0, qInt(q, "sm", 0)));
        o.p.capQ3 = std::min(255, std::max(0, qInt(q, "cp", 0))); o.p.fold = std::min(2, std::max(0, qInt(q, "fd", 0)));
        { const int fv = std::max(0, qInt(q, "fl", 0)); o.p.floorQ3 = fv & 15; o.p.floorFrac16 = std::min(16, fv >> 4); o.p.floorHz100 = std::min(255, std::max(0, (qInt(q, "pn", 6000) + 50) / 100)); }
        o.p.tnsThr = qInt(q, "tns", 0); o.p.tns = o.p.tnsThr > 0;
        o.p.pulse100 = std::min(255, std::max(0, (qInt(q, "pulse", 0) + 50) / 100));
        gNoiseMask = qInt(q, "nf", 63); gSharpen = qInt(q, "sh", 1);
        return o;
    }

    static void handleEncode(sock_t s, const std::map<std::string, std::string>& q, const vector<uint8_t>& body) {
        Wav w;
        if (!parseWav(body.data(), body.size(), w)) { respondJson(s, 400, errJson("could not read the uploaded WAV")); return; }
        JobOpts o = optsFromQuery(q);
        const bool back = qInt(q, "back", 1) != 0;

        std::lock_guard<std::mutex> lk(gJobMutex);
        JobResult r;
        if (!runJob(std::move(w), o, true, r)) { respondJson(s, 500, errJson(r.err)); return; }
        vector<vector<float>> out = r.dec;
        int outSr = r.used.sr;
        if (back && r.inSr != outSr) { for (auto& c : out) c = resample(c, r.used.sr, r.inSr); outSr = r.inSr; }
        StoredJob job;
        job.lbc = r.lbc;
        job.wav = wavBytes(out, outSr, r.used.bits);
        {
            std::lock_guard<std::mutex> sl(gStoreMutex);
            do { job.id = (int)(std::random_device{}() & 0x7fffffff); } while (!job.id);  // unguessable: users cannot fetch each other's results
            gStore.push_back(job);
            size_t held = 0; for (auto& x : gStore) held += x.wav.size() + x.lbc.size();
            while (gStore.size() > (gPublic ? 16u : 4u) || (gStore.size() > 1 && held > (1ull << 30))) { held -= gStore.front().wav.size() + gStore.front().lbc.size(); gStore.pop_front(); }
        }
        const EncStats& st = r.st;
        const double fr = std::max(1, st.frames);
        char j0[1400];
        snprintf(j0, sizeof j0,
            "{\"id\":%d,\"bytes\":%lu,\"origBytes\":%lu,\"kbps\":%.4f,\"snr\":%.3f,\"encX\":%.2f,\"decX\":%.2f,"
            "\"sr\":%d,\"ch\":%d,\"N\":%d,\"bw\":%d,\"eres\":%d,\"inSr\":%d,\"outSr\":%d,\"secs\":%.3f,"
            "\"switchedPct\":%.2f,\"tesPct\":%.2f,\"mergedPct\":%.2f,\"pitch\":%d,\"pitchPct\":%.2f}",
            job.id, (unsigned long)r.lbc.size(), (unsigned long)body.size(), r.lbc.size() * 8.0 / std::max(1e-9, (double)r.secs) / 1000.0, std::isfinite(r.snr) ? r.snr : 99.0,
            r.secs / std::max(1e-9, r.encSec), r.secs / std::max(1e-9, r.decSec), r.used.sr, (int)r.ref.size(), frameLen(r.used.log2N),
            r.used.bwHz, r.used.eres, r.inSr, outSr, r.secs, 100.0 * (st.mid + st.shortf) / fr, 100.0 * st.tes / fr,
            st.mergeCand ? 100.0 * st.mergeTaken / st.mergeCand : 0.0, r.used.pitch, 100.0 * st.pitchOn / fr);
        std::string j = j0; j.pop_back(); j += bitsJson(r.bits);
        respondJson(s, 200, j);
        gStage = 0;
    }

    static void handleDecode(sock_t s, const std::map<std::string, std::string>& q, const vector<uint8_t>& body) {
        std::lock_guard<std::mutex> lk(gJobMutex);
        vector<vector<float>> dec;
        Params p;
        gStage = 3; gProgress = 0;
        gNoiseMask = qInt(q, "nf", 63); gSharpen = qInt(q, "sh", 1);
        if (!decodeStream(body, dec, p)) { respondJson(s, 400, errJson("not a valid .lbc stream")); gStage = 0; return; }
        int sr = p.sr;
        if (!p.hq) sharpenTransients(dec, p.sr);
        if (qInt(q, "r", 1) && p.origSr && p.origSr != p.sr) { for (auto& c : dec) c = resample(c, p.sr, p.origSr); sr = p.origSr; }
        vector<uint8_t> w = wavBytes(dec, sr, p.bits);
        respond(s, 200, "audio/wav", w.data(), w.size());
        gStage = 0;
    }

    static std::string uiHtml() {
        static std::string html;
        if (html.empty()) for (const char* c : kUiChunks) html += c;
        return html;
    }

    static void handleConn(sock_t s) {
        std::string hdr;
        char buf[16384];
        size_t bodyStart = 0;
        bool got = false;
        while (hdr.size() < 65536) {
            int k = (int)recv(s, buf, sizeof buf, 0);
            if (k <= 0) return;
            hdr.append(buf, (size_t)k);
            size_t p = hdr.find("\r\n\r\n");
            if (p != std::string::npos) { bodyStart = p + 4; got = true; break; }
        }
        if (!got) return;
        std::string head = hdr.substr(0, bodyStart), low = head;
        for (auto& c : low) c = (char)tolower((unsigned char)c);
        auto header = [&](const char* name) {
            std::string key = std::string("\r\n") + name + ":";
            size_t p = low.find(key);
            if (p == std::string::npos) return std::string();
            p += key.size();
            size_t e = low.find("\r\n", p);
            std::string v = head.substr(p, e - p);
            size_t a = v.find_first_not_of(" \t");
            return a == std::string::npos ? std::string() : v.substr(a);
            };
        size_t le = head.find("\r\n");
        std::string line = head.substr(0, le);
        size_t sp1 = line.find(' '), sp2 = line.find(' ', sp1 == std::string::npos ? 0 : sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos) { respondJson(s, 400, errJson("bad request")); return; }
        std::string method = line.substr(0, sp1), target = line.substr(sp1 + 1, sp2 - sp1 - 1);

        // only the local page may talk to this server (blocks other web pages and DNS-rebinding tricks)
        const std::string port = std::to_string(gPortUsed);
        std::string host = header("host"), origin = header("origin");
        for (auto& c : host) c = (char)tolower((unsigned char)c);
        for (auto& ch : origin) ch = (char)tolower((unsigned char)ch);
        if (gPublic) {  // any address or name may be used, but other web sites may not post to this server
            if (!origin.empty() && origin != "http://" + host) { respondJson(s, 403, errJson("forbidden")); return; }
        }
        else {
            if (host != "127.0.0.1:" + port && host != "localhost:" + port) { respondJson(s, 403, errJson("forbidden")); return; }
            if (!origin.empty() && origin != "http://127.0.0.1:" + port && origin != "http://localhost:" + port) { respondJson(s, 403, errJson("forbidden")); return; }
        }

        size_t qpos = target.find('?');
        std::string path = target.substr(0, qpos), query = qpos == std::string::npos ? "" : target.substr(qpos + 1);
        auto q = parseQuery(query);

        vector<uint8_t> body;
        if (method == "POST") {
            std::string cl = header("content-length");
            unsigned long long len = cl.empty() ? 0 : strtoull(cl.c_str(), nullptr, 10);
            if (len > (gPublic ? 300ull << 20 : 1ull << 30)) { respondJson(s, 400, errJson("upload too large")); return; }
            body.assign(hdr.begin() + (long)bodyStart, hdr.end());
            if (body.size() > len) body.resize((size_t)len);
            body.reserve((size_t)len);
            while (body.size() < len) {
                int k = (int)recv(s, buf, (int)std::min<unsigned long long>(sizeof buf, len - body.size()), 0);
                if (k <= 0) return;
                body.insert(body.end(), buf, buf + k);
            }
        }

        if (method == "GET" && (path == "/" || path == "/index.html")) { std::string h = uiHtml(); if (gPublic) h += "<style>#quit{display:none}</style>"; respond(s, 200, "text/html; charset=utf-8", h.data(), h.size()); }
        else if (method == "GET" && path == "/favicon.ico") respond(s, 204, "image/x-icon", "", 0);
        else if (method == "GET" && path == "/api/ping") respondJson(s, 200, std::string("{\"version\":\"") + kVersion + "\"}");
        else if (method == "GET" && path == "/api/progress") {
            char j[64];
            snprintf(j, sizeof j, "{\"stage\":%d,\"p\":%d}", gStage.load(), gProgress.load());
            respondJson(s, 200, j);
        }
        else if (method == "POST" && path == "/api/encode") handleEncode(s, q, body);
        else if (method == "POST" && path == "/api/decode") handleDecode(s, q, body);
        else if (method == "GET" && path == "/api/result") {
            int id = qInt(q, "id", 0);
            std::string kind = qStr(q, "kind", "wav");
            std::lock_guard<std::mutex> sl(gStoreMutex);
            const StoredJob* f = nullptr;
            for (auto& j : gStore) if (j.id == id) f = &j;
            if (!f) respondJson(s, 404, errJson("result expired"));
            else if (kind == "lbc") respond(s, 200, "application/octet-stream", f->lbc.data(), f->lbc.size());
            else respond(s, 200, "audio/wav", f->wav.data(), f->wav.size());
        }
        else if (method == "GET" && path == "/api/quit") {
            if (gPublic) respondJson(s, 403, errJson("disabled on a network server"));
            else { respondJson(s, 200, "{\"ok\":true}"); gStop = true; }
        }
        else respondJson(s, 404, errJson("not found"));
    }

    int runGui(int port, bool openBrowser, std::function<void(int)> ready = {}) {
        gStop = false;
#ifdef _WIN32
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { fprintf(stderr, "WSAStartup failed\n"); return 1; }
#endif
        pvqInit();  // before any worker thread touches the PVQ tables
        sock_t ls = socket(AF_INET, SOCK_STREAM, 0);
        if (ls == kBadSock) { fprintf(stderr, "cannot create socket\n"); return 1; }
#ifndef _WIN32
        int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof one);
#endif
        int used = 0;
        for (int pt = port; pt < port + (gPublic ? 1 : 20) && !used; pt++) {
            sockaddr_in a;
            std::memset(&a, 0, sizeof a);
            a.sin_family = AF_INET;
            a.sin_port = htons((unsigned short)pt);
            a.sin_addr.s_addr = htonl(gPublic ? INADDR_ANY : INADDR_LOOPBACK);
            if (bind(ls, (sockaddr*)&a, sizeof a) == 0) used = pt;
        }
        if (!used || listen(ls, 16) != 0) { fprintf(stderr, "cannot listen on port %d (in use, or ports below 1024 need extra rights)\n", port); if (ready) ready(0); return 1; }
        gPortUsed = used;
        if (gPublic) printf("NEC server on port %d, all network interfaces. Open http://<this computer's IP address>:%d/ (Ctrl+C to stop)\n", used, used);
        else printf("NEC GUI running at http://127.0.0.1:%d/\n", used);
        if (ready) ready(used);
        fflush(stdout);
        if (openBrowser) {
            std::string url = "http://127.0.0.1:" + std::to_string(used) + "/";
#ifdef _WIN32
            std::string cmd = "start \"\" \"" + url + "\"";
#elif defined(__APPLE__)
            std::string cmd = "open \"" + url + "\" >/dev/null 2>&1 &";
#else
            std::string cmd = "xdg-open \"" + url + "\" >/dev/null 2>&1 &";
#endif
            if (std::system(cmd.c_str()) != 0) { /* the URL is printed above */ }
        }
        while (!gStop) {
            fd_set fds;
            FD_ZERO(&fds);
            FD_SET(ls, &fds);
            timeval tv;
            tv.tv_sec = 0; tv.tv_usec = 200000;
            if (select((int)ls + 1, &fds, nullptr, nullptr, &tv) > 0) {
                sock_t c = accept(ls, nullptr, nullptr);
                if (c != kBadSock) {
                    gActive++;
                    if (gPublic) {  // drop stalled clients
#ifdef _WIN32
                        DWORD tv2 = 30000;
#else
                        timeval tv2; tv2.tv_sec = 30; tv2.tv_usec = 0;
#endif
                        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv2, sizeof tv2);
                        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv2, sizeof tv2);
                    }
                    if (gPublic && gActive.load() > 32) { closeSock(c); gActive--; }
                    else std::thread([c] { try { handleConn(c); } catch (...) { /* e.g. out of memory: drop this request only */ } closeSock(c); gActive--; }).detach();
                }
            }
        }
        // let in-flight connections (including the one that asked us to quit) finish before tearing down
        for (int i = 0; i < 500 && gActive.load() > 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        closeSock(ls);
#ifdef _WIN32
        WSACleanup();
#endif
        return 0;
    }
#endif  // LBC_NO_GUI
    // LBC_SERVER_END

}  // namespace


#ifdef LBC_FOOBAR_COMPONENT
#include "component/lbc_stream_bridge.inc"  // the lbc_stream_* API of lbc_decoder_api.h
#endif


#ifndef LBC_FOOBAR_COMPONENT
#ifdef LBC_QT
// Channel count from a WAV header, without loading the audio. 0 = unknown.
static int qtWavChannels(const QString& fn) {
    QFile f(fn);
    if (!f.open(QIODevice::ReadOnly) || f.read(12).size() != 12) return 0;
    for (;;) {
        const QByteArray h = f.read(8);
        if (h.size() != 8) return 0;
        const auto* u = reinterpret_cast<const unsigned char*>(h.constData());
        const qint64 sz = u[4] | (u[5] << 8) | (u[6] << 16) | (qint64(u[7]) << 24);
        if (h.startsWith("fmt ")) { const QByteArray b = f.read(4); return b.size() == 4 ? (unsigned char)b[2] | ((unsigned char)b[3] << 8) : 0; }
        if (!f.seek(f.pos() + sz + (sz & 1))) return 0;
    }
}

// The Qt window's default settings for Music and MDCT + BWE, keyed by option id (the browser page keeps its own).
// Some depend on the total bitrate. Options not listed keep the page's default.
static std::map<QString, QString> qtDefaults(int kbps) {
    const bool above24 = kbps > 24;
    return {
        { "tfb", above24 ? "1" : "0" },   // per-band block size
        { "tfo", above24 ? "1" : "0" },   // per-band time resolution: Opus
        { "td", "1" },                    // transient detector: Opus
        { "ts", above24 ? "100" : "0" },  // transient sensitivity
        { "tmx", "2" },                   // 2 blocks
        { "hs", "4" },                    // steady high bands 100%
        { "tilt", "8" },                  // +0.75 dB/kHz
        { "pulse", "25500" },             // same as pulse bandwidth
        { "rdoq", "100" }, { "tns", "0" }, { "fl", "0" }, { "pn", "8000" },
        { "cp", "32" }, { "fd", "1" }, { "sm", "2" }, { "qb", "1" },
        { "bc", "3" }, { "bl", "1" }, { "bd", "0" }, { "bn", "3" },
        { "st", kbps < 24 ? "3" : "0" },  // parametric stereo below 24 kbps
        { "rk", "1" }, { "se", "4" }, { "rb", "0" }, { "pi", "0" }, { "dc", "1" }, { "sdw", "4" },
        { "psd", "0" }, { "psr", kbps < 24 ? "0" : "2" },  // residual off below 24 kbps
        { "pb", "0" }, { "vi", "4" }, { "vt", "2" },
        { "mf", "0" }, { "mh", "2" }, { "mc", "1" }, { "mx", "1" }, { "mn", "0" }, { "mdt", "0" },
        { "eq", "3" }, { "mk", "1" }, { "pr", "2" }, { "bp", "3" },
        { "sbr", "3" }, { "hd", "2" }, { "ss", "1" }, { "tsh", "1" },
    };
}

static int qtDefaultBandwidth(int kbps, bool stereo) {
    if (kbps <= (stereo ? 10 : 6)) return 4000;
    if (kbps < 24) return 6000;
    if (kbps < 32) return 8000;
    if (kbps < 48) return 10000;
    if (kbps < 64) return 14000;
    if (kbps < 96) return 16000;
    return 20000;
}

// Native window. Coding runs this same program's command line in a child process, so the window never freezes and can cancel.
static int runQt(int argc, char** argv) {
    QApplication app(argc, argv);
    QTemporaryDir tmp;
    QWidget win; win.setWindowTitle("NEC - Nilla's Efficient Codec"); win.resize(760, 560);
    QFormLayout form(&win);
    form.setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    form.setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    auto* mode = new QComboBox; mode->addItem("Music", 0); mode->addItem("HQ", 2); mode->addItem("Lossless", 3);  // data: index into modes[] in query()
    auto* kbps = new QSpinBox; kbps->setSuffix(" kbps"); kbps->setRange(1, 512); kbps->setValue(16);
    auto* more = new QPushButton("Advanced options \u25B8"); more->setCheckable(true);
    auto* panel = new QScrollArea; panel->setWidgetResizable(true); panel->setMinimumHeight(260); panel->hide();
    auto* inner = new QWidget; auto* adv = new QFormLayout(inner); panel->setWidget(inner);
    std::map<QString, QComboBox*> sel; std::vector<std::pair<QString, int>> defaults;
    const QString page = QString::fromStdString(uiHtml());
    auto plain = [](const QString& s) { return QTextDocumentFragment::fromHtml(s).toPlainText(); };
    static const QRegularExpression rxSel("<span>([^<]*)</span>\\s*<select id=\"(\\w+)\"[^>]*>(.*?)</select>", QRegularExpression::DotMatchesEverythingOption);
    static const QRegularExpression rxOpt("<option value=\"([^\"]*)\"([^>]*)>([^<]*)");
    for (auto it = rxSel.globalMatch(page); it.hasNext();) {
        const auto m = it.next(); const QString id = m.captured(2), text = plain(m.captured(1));
        if (id == "hqb" || id == "bu" || id == "th" || id == "ov") continue;  // main bitrate box, or browser-only
        auto* box = new QComboBox; int def = 0;
        for (auto o = rxOpt.globalMatch(m.captured(3)); o.hasNext();) {
            const auto x = o.next(); if (x.captured(2).contains("selected")) def = box->count();
            box->addItem(plain(x.captured(3)), x.captured(1));
        }
        box->setCurrentIndex(def); box->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon); box->setMinimumContentsLength(22);
        auto* label = new QLabel(text.section('(', 0, 0).section(". ", 0, 0).trimmed());
        label->setWordWrap(false);
        label->setMinimumWidth(190);
        label->setMaximumWidth(250);
        label->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Preferred);
        label->setToolTip("<p>" + text.toHtmlEscaped() + "</p>"); box->setToolTip(label->toolTip());
        // The pulse limit is also capped by the pulse bandwidth, so the largest value means "same as the bandwidth".
        if (id == "pulse") box->addItem("Same as pulse bandwidth", "25500");
        adv->addRow(label, box); sel[id] = box; defaults.push_back({ id, def });
    }
    auto* lowBwe = new QCheckBox("Use MDCT + BWE below 5 kbps"); lowBwe->setChecked(true); adv->addRow(lowBwe);
    auto spin = [&](const char* text, int lo, int hi, int def) { auto* s = new QSpinBox; s->setRange(lo, hi); s->setValue(def); adv->addRow(text, s); return s; };
    auto* bw = spin("Pulse bandwidth, Hz (0 = auto)", 0, 24000, 0);
    auto* fx = spin("MDCT + BWE crossover, Hz", 3000, 10000, 4000);
    auto* nf = spin("Noise fill band mask (63 = all, 0 = off)", 0, 63, 63);
    auto* extra = new QLineEdit; extra->setPlaceholderText("e.g. -mono"); adv->addRow("Extra command-line options", extra);
    auto* reset = new QPushButton("Reset to defaults"); adv->addRow(reset);
    auto* open = new QPushButton("Open WAV or .lbc..."); auto* name = new QLabel("No file");
    auto* enc = new QPushButton("Encode"); auto* stop = new QPushButton("Cancel");
    auto* save = new QPushButton("Save compressed..."); auto* saveWav = new QPushButton("Save decoded WAV...");
    auto* bar = new QProgressBar; bar->setTextVisible(false);
    auto* log = new QPlainTextEdit; log->setReadOnly(true);
    auto row = [&](std::initializer_list<QWidget*> w) { auto* h = new QHBoxLayout; for (auto* x : w) h->addWidget(x); form.addRow(h); };
    row({ open }); form.addRow(name); form.addRow("Mode", mode); form.addRow("Bitrate", kbps); form.addRow(more); form.addRow(panel);
    row({ enc, stop }); form.addRow(bar); row({ save, saveWav }); form.addRow(log);

    QProcess proc; proc.setProcessChannelMode(QProcess::MergedChannels);
    QString src, packed, decoded; bool decoding = false;
    auto idle = [&](bool on) {
        bar->setRange(0, on ? 1 : 0); stop->setEnabled(!on); open->setEnabled(on);
        enc->setEnabled(on && src.endsWith(".wav", Qt::CaseInsensitive));
        save->setEnabled(on && !packed.isEmpty()); saveWav->setEnabled(on && !decoded.isEmpty());
        };
    std::function<QString()> query;
    auto start = [&](const QStringList& args) { idle(false); proc.start(QCoreApplication::applicationFilePath(), args); };
    auto forget = [&] { decoded.clear(); };
    auto decode = [&] { decoding = true; start({ "dec", packed, tmp.filePath("decoded.wav"), "-r", "-query", query() }); };

    auto val = [&](const char* id) { auto it = sel.find(id); return it == sel.end() ? QString() : it->second->currentData().toString(); };
    query = [&]() -> QString {
        static const char* const modes[] = { "music", "bwe", "hq", "lossless" };
        int m = mode->currentData().toInt();
        if (m == 0 && lowBwe->isChecked() && kbps->value() < 5) m = 1;  // very low rates: MDCT + BWE
        QStringList q{ QString("mode=") + modes[m], "b=" + QString::number(kbps->value() * 1000) };
        if (m == 3) return q.join('&');
        auto add = [&](const QString& k, const QString& v) { q << k + "=" + v; };
        auto sum = [&](long long base, std::initializer_list<std::pair<const char*, long long>> parts) { for (auto& p : parts) base += p.second * val(p.first).toLongLong(); return QString::number(base); };
        add("ch", val("chan"));
        if (m == 2) { for (const char* k : { "sr", "bl", "en", "st", "bw", "nf", "pu", "sp" }) add(QString("h") + k, val((std::string("hq") + k).c_str())); return q.join('&'); }
        for (const char* k : { "sr", "pitch", "tilt", "pulse", "rdoq", "tns", "fl", "pn", "cp", "fd", "sm", "qb", "pb", "vb", "vi", "vt", "mf", "bp", "mh", "sbr", "hd", "ss" }) add(k, val(k));
        add("n", val("frame")); add("sh", val("tsh")); add("bw", QString::number(bw->value())); add("fx", QString::number(fx->value())); add("nf", QString::number(nf->value()));
        add("cv", sum(1, { {"bc", 64}, {"bl", 256}, {"bn", 1024}, {"st", 4096}, {"psd", 16384}, {"psr", 65536}, {"bd", 262144}, {"hd", 1048576} }));
        add("ts", sum(0, { {"ts", 1}, {"tmx", 10000}, {"td", 100000} })); add("tfb", sum(0, { {"tfb", 1}, {"eq", 16} }));
        add("mc", sum(0, { {"mc", 1}, {"mn", 2}, {"pr", 8}, {"mx", 32}, {"mk", 128}, {"sdw", 512}, {"rb", 4096}, {"dc", 16384}, {"rk", 65536}, {"se", 262144}, {"tfo", 2097152}, {"pi", 8388608}, {"hs", 16777216}, {"mdt", 134217728} }));
        return q.join('&');
        };
    // Applies the defaults to every setting the user has not changed by hand since the last reset.
    std::set<QString> touched;
    int srcChannels = 2;  // assumed until a WAV is opened
    auto applyDefaults = [&] {
        for (auto& [id, v] : qtDefaults(kbps->value())) {
            auto it = sel.find(id);
            if (it == sel.end() || touched.count(id)) continue;
            const int i = it->second->findData(v);
            if (i >= 0) it->second->setCurrentIndex(i);
        }
        if (!touched.count("bw")) {
            const QSignalBlocker block(bw);
            bw->setValue(qtDefaultBandwidth(kbps->value(), srcChannels > 1 && val("chan") != "mono"));
        }
        };
    for (auto& [id, box] : sel) QObject::connect(box, &QComboBox::activated, &win, [&, key = id] { touched.insert(key); applyDefaults(); });
    QObject::connect(bw, &QSpinBox::valueChanged, &win, [&] { touched.insert("bw"); });
    QObject::connect(kbps, &QSpinBox::valueChanged, &win, [&] { applyDefaults(); });
    applyDefaults();
    auto showFor = [&](int m) {  // only the options that the chosen mode uses
        for (auto& [id, box] : sel) adv->setRowVisible(box, m != 3 && (id == "chan" || id.startsWith("hq") == (m == 2)));
        for (QWidget* w : { (QWidget*)lowBwe, (QWidget*)bw, (QWidget*)fx, (QWidget*)nf }) adv->setRowVisible(w, m == 0);
        };
    showFor(0);
    QObject::connect(more, &QPushButton::toggled, &win, [&](bool on) {
        panel->setVisible(on); more->setText(on ? "Advanced options \u25BE" : "Advanced options \u25B8"); if (on) win.resize(win.width(), std::max(win.height(), 800));
        });
    QObject::connect(reset, &QPushButton::clicked, &win, [&] {
        for (auto& [id, i] : defaults) if (id != "vb") sel[id]->setCurrentIndex(i);  // rate control stays the user's choice
        touched.clear(); applyDefaults(); fx->setValue(4000); nf->setValue(63); extra->clear(); lowBwe->setChecked(true);
        });
    QObject::connect(mode, &QComboBox::currentIndexChanged, &win, [&] {
        const int m = mode->currentData().toInt();
        kbps->setEnabled(m != 3); showFor(m);
        if (m == 2) { kbps->setRange(48, 512); kbps->setValue(192); }
        else if (m != 3) { kbps->setRange(1, 320); kbps->setValue(16); }
        });
    QObject::connect(open, &QPushButton::clicked, &win, [&] {
        const QString fn = QFileDialog::getOpenFileName(&win, "Open", QString(), "Audio (*.wav *.lbc)");
        if (fn.isEmpty()) return;
        forget(); packed.clear(); src = fn; name->setText(fn); log->clear();
        if (fn.endsWith(".wav", Qt::CaseInsensitive)) { srcChannels = qtWavChannels(fn); applyDefaults(); }
        if (!fn.endsWith(".wav", Qt::CaseInsensitive)) { packed = fn; decode(); }
        else idle(true);
        });
    QObject::connect(enc, &QPushButton::clicked, &win, [&] {
        forget(); log->clear(); decoding = false;
        packed = tmp.filePath("out.lbc");
        const QString q = query();
        if (q.startsWith("mode=bwe")) log->appendPlainText("Below 5 kbps: using MDCT + BWE.");
        QStringList args{ "enc", src, packed, "-query", q };
        start(args + QProcess::splitCommand(extra->text()));
        });
    QObject::connect(stop, &QPushButton::clicked, &win, [&] { proc.kill(); });
    QObject::connect(&proc, &QProcess::finished, &win, [&](int code, QProcess::ExitStatus st) {
        log->appendPlainText(QString::fromLocal8Bit(proc.readAll()).trimmed());
        if (code != 0 || st != QProcess::NormalExit) { log->appendPlainText("Failed or cancelled."); if (!decoding) packed.clear(); idle(true); return; }
        if (!decoding) { decode(); return; }
        decoded = tmp.filePath("decoded.wav"); idle(true);
        });
    auto saveAs = [&](const QString& from, const QString& suffix) {
        const QString to = QFileDialog::getSaveFileName(&win, "Save", QFileInfo(src).completeBaseName() + suffix);
        if (to.isEmpty() || QFileInfo(to) == QFileInfo(from)) return;
        QFile::remove(to);
        if (!QFile::copy(from, to)) log->appendPlainText("Could not save " + to);
        };
    QObject::connect(save, &QPushButton::clicked, &win, [&] { saveAs(packed, "." + QFileInfo(packed).suffix()); });
    QObject::connect(saveWav, &QPushButton::clicked, &win, [&] { saveAs(decoded, ".decoded.wav"); });
    idle(true); win.show();
    const int rc = app.exec();
    proc.disconnect(); if (proc.state() != QProcess::NotRunning) { proc.kill(); proc.waitForFinished(); }
    return rc;
}
#endif

int main(int argc, char** argv) {
#ifdef LBC_QT
    std::string cmd = argc < 2 ? "gui" : argv[1];
#else
    if (argc < 2) { fprintf(stderr, "usage: nec enc|dec|eval|gen|gui|html|web|selftest ...\n"); return 1; }
    std::string cmd = argv[1];
#endif
    if (cmd == "selftest") return selftest() ? 0 : 1;

    JobOpts o;
    Params& p = o.p;
    p.sr = 32000; p.bitrate = 16000; p.log2N = 0;  // 0 = auto
    bool back = false, noBrowser = false, showBits = false;
    int port = 8765;
    vector<std::string> pos;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto nxt = [&]() { return i + 1 < argc ? atoi(argv[++i]) : 0; };
        if (a == "-b") p.bitrate = nxt();
        else if (a == "-sr") { p.sr = nxt(); o.srSet = true; }
        else if (a == "-bwe") o.bwe = true;
        else if (a == "-lossless") o.lossless = true;  // NEC lossless mode (16-bit stereo)
        else if (a == "-hq") o.hq = true;  // HQ mode (NECH): use with -b 96000..512000
        else if (a == "-hqsr") o.hqo.sr = nxt();  // 0 = as source (40000..96000)
        else if (a == "-hqblock") { const int v = nxt(); o.hqo.log2N = v >= 512 ? 9 : v >= 256 || v <= 0 ? 8 : v >= 128 ? 7 : 6; }
        else if (a == "-hqenv") { const double v = i + 1 < argc ? atof(argv[++i]) : 0.4; for (int k = 0; k < 5; k++) if (std::fabs(kHqStep[k] - v) < 0.01) o.hqo.envStep = k; }
        else if (a == "-hqstereo") o.hqo.stereo = std::max(0, std::min(2, (int)nxt()));
        else if (a == "-hqfill") o.hqo.fill = std::max(0, std::min(2, (int)nxt()));  // 0 off, 1 light, 2 full
        else if (a == "-hqpulses") o.hqo.pulses = std::max(0, std::min(2, (int)nxt()));  // 0 per group, 1 every block, 2 denser treble
        else if (a == "-hqbw") { const int v = nxt(); o.hqo.bwCode = v > 0 && v <= 16000 ? 3 : v > 0 && v <= 20000 ? 0 : v > 0 && v <= 24000 ? 1 : 2; }
        else if (a == "-hqspread") o.hqo.spread = (int)nxt() ? 1 : 0;
        else if (a == "-fx") p.bweFc = std::min(10000, std::max(3000, (int)nxt()));  // MDCT + BWE crossover in Hz (above 4000 the low band uses the MDCT core)
        else if (a == "-bits") showBits = true;
        else if (a == "-n") { int n = nxt(); p.log2N = n > 0 ? frameCode(n) : (n < 0 ? -1 : 0); }
        else if (a == "-bw") p.bwHz = nxt();
        else if (a == "-ts") p.transSens = nxt();  // % (+ 10000 / 20000: at most 4 / 2 short blocks per frame)
        else if (a == "-psipd") p.psIpd = std::min(2, std::max(0, (int)nxt()));
        else if (a == "-tfopus") p.tfOpus = 1;  // CELT-style per-band time / frequency resolution
        else if (a == "-tdet") p.transDet = std::min(1, std::max(0, (int)nxt()));  // transient detector: 0 LBC, 1 Opus
        else if (a == "-tmax") { const int m = (int)nxt(); p.transSens = p.transSens % 10000 + 10000 * (m >= 8 ? 0 : m >= 4 ? 1 : 2); }  // maximum number of short blocks per frame: 8 / 4 / 2
        else if (a == "-pitch") p.pitch = 1;
        else if (a == "-nopitch") o.noPitch = true;
        else if (a == "-tnsdamp") Core::gTnsDamp = (int)nxt();
        else if (a == "-rshare") gResShare = (int)nxt();
        else if (a == "-rcfg") {
            if (i + 1 < argc) {
                static const char* ks[16] = { "-", "-", "rdoq", "n", "fold", "-", "pn", "-", "ts", "env", "tns", "vbr", "-", "slope", "tilt", "floor" };
                const char* cf = argv[++i];
                while (*cf) {
                    const char* kb = cf; while (*cf && *cf != '=' && *cf != ',') cf++;
                    const int kl = (int)(cf - kb); int val = 0; if (*cf == '=') { cf++; val = std::atoi(cf); while (*cf && *cf != ',') cf++; }
                    if (*cf == ',') cf++;
                    for (int k = 0; k < 16; k++) { const char* c = ks[k]; int m = 0; while (m < kl && c[m] && c[m] == kb[m]) m++; if (m == kl && !c[m]) gRO[k] = val; }
                }
            }
        }
        else if (a == "-tnsnf") Core::gTnsNoise = (int)nxt();
        else if (a == "-sbr") p.sbr = std::min(3, std::max(0, (int)nxt()));  // bandwidth extension: 0 off, 1 fixed mix, 2 signalled per band, 3 signalled + harmonic transposition (eSBR); the crossover is -bw
        else if (a == "-sbrsrc") p.sbrSrc = std::min(3, std::max(0, (int)nxt()));  // patch source start: 0..3 = 1..4 kHz
        else if (a == "-mflat") p.mergeFlat = std::min(3, std::max(0, (int)nxt()));  // merge bands without an attack back to long resolution: 1 / 2 / 3 = energy ratio 4 / 8 / 16
        else if (a == "-mlow") p.mergeLowHz = std::max(0, (int)nxt());  // merge bands below this frequency back to long resolution in switched frames
        else if (a == "-envq") p.envQ4 = std::min(8, std::max(0, (int)nxt()));  // envelope precision in quarter steps: 0 = 1.5 dB, 4 = 3 dB, 8 = 6 dB
        else if (a == "-tfband") p.tfBand = 1;  // per-band block size in switched frames
        else if (a == "-nf") gNoiseMask = (int)nxt();  // noise-fill mask (decoder test), 63 = all, 0 = none, 32 = parametric stereo fill (see gNoiseMask)
        else if (a == "-nonoise") gNoiseMask = 0;
        else if (a == "-nosharp") gSharpen = 0;  // no transient sharpening on decode
        else if (a == "-strongsharp") gSharpen = 2;
        else if (a == "-pres") p.presence = std::min(3, std::max(0, (int)nxt()));  // allocation weight of the 2-6 kHz bands: 0 off, 1 / 2 / 3 = +3 / +6 / +12 dB of apparent level (header byte 37 bits 6-7)
        else if (a == "-cv") { p.bweOpts = std::min(2147483647, std::max(0, (int)nxt())); if (!p.hfDetail) p.hfDetail = (p.bweOpts >> 20) & 3; }  // MDCT + BWE options: bits 0-2 high-band trim in dB, 6-7 = 3 gain control on the core, 8-9 level precision, 10-11 band count (3 = auto), 18-19 high-band detail (1 fine, 2 finest), 20-21 music-mode treble envelope detail, 22 Opus CELT core
        else if (a == "-bwedbg") bwe_dbg();
        else if (a == "-bwend") bwe_noDepth();
        else if (a == "-cpitch") bwe_corePitch((int)nxt());
        else if (a == "-cpitchhz") bwe_corePitchHz((int)nxt());
        else if (a == "-gcthr") bwe_gcThr((float)nxt());
        else if (a == "-cts") bwe_coreTs((int)nxt());
        else if (a == "-ctns") bwe_coreTns((int)nxt());
        else if (a == "-psbias") p.psBias = std::min(7, std::max(0, (int)nxt()));
        else if (a == "-vbr") p.vbrMode = std::min(2, std::max(0, (int)nxt()));
        else if (a == "-vbrint") p.vbrInt = std::min(10, std::max(1, (int)nxt()));
        else if (a == "-vbrtb") p.vbrTb = std::min(3, std::max(0, (int)nxt()));
        else if (a == "-hfd") p.hfDetail = std::min(3, std::max(0, (int)nxt()));  // detail of the noise-only treble envelope above the pulse bandwidth: 0 wide bands and coarse level steps, 1 finer level steps, 2/3 also narrower bands (64/32 bins)
        else if (a == "-minden") p.minDen = std::min(3, std::max(0, (int)nxt()));  // minimum pulse density: 0 off, 1 w/7, 2 w/6, 3 w/4
        else if (a == "-mask") p.mask = std::min(3, std::max(0, (int)nxt()));  // masking model: 0 off, 1 mild, 2 medium, 3 strong
        else if (a == "-mfshare") p.mfShare = std::min(3, std::max(0, (int)nxt()));  // mid floor budget share: 0 = 3/4, 1 = 1/2, 2 = 1/3, 3 = 1/4
        else if (a == "-mfcover") p.mfCover = std::min(1, std::max(0, (int)nxt()));
        else if (a == "-mfhi") p.midFloorHi = std::min(7, std::max(0, (int)nxt()));
        else if (a == "-prio") p.bandPrio = std::min(3, std::max(0, (int)nxt()));
        else if (a == "-midfloor") p.midFloor = std::min(48, std::max(0, (int)nxt()));
        else if (a == "-qboost") p.qboost = std::min(3, std::max(0, (int)nxt()));
        else if (a == "-stereo") p.stereo = std::min(2, std::max(0, (int)nxt()));
        else if (a == "-cap") p.capQ3 = std::min(255, std::max(0, (int)nxt()));
        else if (a == "-fold") p.fold = std::min(2, std::max(0, (int)nxt()));
        else if (a == "-floorfrac") p.floorFrac16 = std::min(16, std::max(0, (int)nxt()));
        else if (a == "-floorhz") p.floorHz100 = std::min(255, std::max(0, ((int)nxt() + 50) / 100));
        else if (a == "-floor") p.floorQ3 = std::min(255, std::max(0, (int)nxt()));  // allocator floor, 1/8 bit per coefficient
        else if (a == "-pnmix") p.pnMix = std::min(2, std::max(0, (int)nxt()));  // 0 off, 1 full, 2 half noise mix for sparse PVQ bands
        else if (a == "-tns") { p.tns = 1; p.tnsThr = nxt(); }  // temporal noise shaping, minimum prediction gain in tenths (14 = 1.4)
        else if (a == "-rdoq") p.rdoq = nxt();  // RDO pulse search, lambda in percent (100 = neutral)
        else if (a == "-celtpvq") p.rdoq = -1;
        else if (a == "-mindento") p.minDenTo = std::min(4, std::max(0, (int)nxt()));  // minimum pulse density up to: 0 everywhere, 1..4 = 4 / 5 / 6 / 8 kHz
        else if (a == "-hfsteady") p.hfSteady = std::min(4, std::max(0, (int)nxt()));  // steady high bands, 0..4
        else if (a == "-pulse") p.pulse100 = std::min(255, std::max(0, ((int)nxt() + 50) / 100));  // pulse-coded bandwidth limit in Hz (0 = auto)
        else if (a == "-tilt") p.tilt = std::min(31, std::max(1, 16 - (int)nxt()));  // allocator tilt: brightness in 1/16 steps per kHz, + = more treble pulses, 0 = flat (default: slight de-emphasis from the bitrate)
        else if (a == "-pst") p.stPs = 1;
        else if (a == "-pswidth") p.psDec2 = std::min(2, std::max(0, (int)nxt()));  // invented side: 0 diffuse, 1 short, 2 phase only
        else if (a == "-resblock") p.resBlk = std::min(2, std::max(0, (int)nxt()));  // parametric stereo residual blocks: 0 short, 1 very short, 2 long
        else if (a == "-sideedge") p.sideEdge = std::min(5, std::max(0, (int)nxt()));  // side floor and residual edge: 1..5 = 6.5 / 8 / 10 / 13 / 16 kHz
        else if (a == "-resbits") p.resBits = std::min(2, std::max(0, (int)nxt()));  // parametric stereo residual bits: 0 normal, 1 x1.5, 2 x2
        else if (a == "-psside") p.psSide = std::min(5, std::max(0, (int)nxt()));  // parametric stereo side fill above 2 kHz
        else if (a == "-psper") ps::gPerOv = (int)nxt(); else if (a == "-pshy") ps::gHyOv = nxt() / 100.0;
        else if (a == "-noipd") ps_noIpd(); else if (a == "-stmin") bwe_stSide(nxt() / 1000.0, -1); else if (a == "-stk") bwe_stSide(-1, nxt() / 100.0);
        else if (a == "-mono") o.mono = true;
        else if (a == "-r") back = true;
        else if (a == "-p") port = nxt();
        else if (a == "-nobrowser") noBrowser = true;
        else pos.push_back(a);
    }
    if (cmd == "gen") {
        if (pos.empty()) return 1;
        Wav w = genTest(44100, pos.size() > 1 ? atof(pos[1].c_str()) : 12.0);
        return writeWav(pos[0].c_str(), w.ch, w.sr) ? 0 : 1;
    }
#ifndef LBC_NO_GUI
    if (cmd == "web") { gPublic = true; bool given = false; for (int i = 2; i < argc; i++) given |= std::string(argv[i]) == "-p"; return runGui(given ? port : 8080, false); }
#ifdef LBC_QT
    if (cmd == "gui") return runQt(argc, argv);
#else
    if (cmd == "gui") return runGui(port, !noBrowser);
#endif
    if (cmd == "html") return runGui(port, !noBrowser);
#else
    (void)port; (void)noBrowser;
#endif
#ifndef LBC_NO_GUI
    for (int i = 2; i + 1 < argc; i++)  // -query "b=16000&mode=bwe&...": the settings exactly as the graphical interfaces send them
        if (std::string(argv[i]) == "-query") o = optsFromQuery(parseQuery(argv[i + 1]));
#endif
    if (cmd == "enc" || cmd == "eval") {
        if (pos.empty()) return 1;
        Wav w;
        if (!readWav(pos[0].c_str(), w)) { fprintf(stderr, "cannot read wav\n"); return 1; }
        JobResult r;
        if (!runJob(std::move(w), o, cmd == "eval", r)) { fprintf(stderr, "%s\n", r.err.c_str()); return 1; }
        if (cmd == "enc") {
            if (pos.size() < 2) return 1;
            FILE* f = fopen(pos[1].c_str(), "wb"); if (!f) return 1;
            fwrite(r.lbc.data(), 1, r.lbc.size(), f); fclose(f);
            printf("%zu bytes, %.2f kbps, %.0fx realtime\n", r.lbc.size(), r.lbc.size() * 8 / r.secs / 1000, r.secs / r.encSec);
            return 0;
        }
        printf("sr %d  ch %d  N %d  bw %d Hz  eres %d\n", r.used.sr, (int)r.ref.size(), frameLen(r.used.log2N), r.used.bwHz, r.used.eres);
        printf("target %.2f kbps  actual %.3f kbps (%zu bytes incl. %d hdr)\n", p.bitrate / 1000.0, r.lbc.size() * 8 / r.secs / 1000, r.lbc.size(), HDR);
        printf("SNR %.2f dB   enc %.0fx  dec %.0fx realtime\n", r.snr, r.secs / r.encSec, r.secs / r.decSec);
        if (o.lossless) printf("lossless: decoded samples verified identical to the source\n");
        if (Core::gTnsFr) printf("TNS: on in %.0f%% of long channel-frames, %ld on/off changes (%.1f per second of audio)\n", 100.0 * Core::gTnsOn / Core::gTnsFr, Core::gTnsTog, Core::gTnsTog / std::max(0.1, (double)r.dec[0].size() / 32000));
        { const double fr = std::max(1, r.st.frames); printf("frames %d: switched %.0f%%  treble-envelope %.0f%%  pitch %.0f%%\n", r.st.frames, 100.0 * (r.st.mid + r.st.shortf) / fr, 100.0 * r.st.tes / fr, 100.0 * r.st.pitchOn / fr); }
        if (showBits) {
            printf("bit usage:\n"); const double tot = r.lbc.size() * 8.0;
            for (const BitRow& b : r.bits) printf("  %-34s %8.3f kbps  %5.1f%%\n", b.name, b.bits / r.secs / 1000.0, 100.0 * b.bits / tot);
        }
        if (pos.size() > 1) writeWav(pos[1].c_str(), r.dec, r.used.sr, r.used.bits);
        return 0;
    }
    if (cmd == "dec") {
        if (pos.size() < 2) return 1;
        FILE* f = fopen(pos[0].c_str(), "rb"); if (!f) return 1;
        vector<uint8_t> bs; uint8_t tmp[65536]; size_t rd;
        while ((rd = fread(tmp, 1, sizeof tmp, f)) > 0) bs.insert(bs.end(), tmp, tmp + rd);
        fclose(f);
        vector<vector<float>> dec; Params q;
        if (!decodeStream(bs, dec, q)) { fprintf(stderr, "bad stream\n"); return 1; }
        if (!q.hq) sharpenTransients(dec, q.sr);
        int sr = q.sr;
        if (back && q.origSr && q.origSr != q.sr) { for (auto& c : dec) c = resample(c, q.sr, q.origSr); sr = q.origSr; }
        return writeWav(pos[1].c_str(), dec, sr, q.bits) ? 0 : 1;
    }
    return 1;
}
#endif // LBC_FOOBAR_COMPONENT
