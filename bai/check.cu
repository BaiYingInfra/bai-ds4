// Deterministic projection properties for real block formats, including the
// odd 2304-element down rows and the tail after the eight-column launch cap.
#include "experts.cu"
#include <random>
#include <cassert>

extern "C" {
void dequantize_row_q2_K(const void *, float *, int64_t);
void dequantize_row_iq2_xxs(const void *, float *, int64_t);
void dequantize_row_iq2_xs(const void *, float *, int64_t);
void dequantize_row_iq2_s(const void *, float *, int64_t);
void dequantize_row_iq3_xxs(const void *, float *, int64_t);
void dequantize_row_iq1_s(const void *, float *, int64_t);
}

template<class T> static T *alloc(size_t count) {
    T *ptr = nullptr;
    if (!check(cudaMallocManaged(&ptr, sizeof(T) * count))) exit(1);
    return ptr;
}

int main() {
    if (!check(cudaSetDevice(0))) return 1;
    std::mt19937 rng(0xba150202);
    constexpr int cap = 9, m = 32;
    struct Format {
        ggml_type type;
        void (*unpack)(const void *, float *, int64_t);
    };
    const Format formats[] = {
        {GGML_TYPE_Q2_K, dequantize_row_q2_K},
        {GGML_TYPE_IQ2_XXS, dequantize_row_iq2_xxs},
        {GGML_TYPE_IQ2_XS, dequantize_row_iq2_xs},
        {GGML_TYPE_IQ2_S, dequantize_row_iq2_s},
        {GGML_TYPE_IQ3_XXS, dequantize_row_iq3_xxs},
        {GGML_TYPE_IQ1_S, dequantize_row_iq1_s},
    };
    int cases = 0;
    for (auto f : formats) for (int k : {hidden, width}) {
        const size_t block = ggml_type_size(f.type);
        const int blocks = k / 256;
        auto w = alloc<unsigned char>(cap * m * blocks * block);
        std::vector<float> ref(cap * m * k);
        for (int b = 0; b < cap * m * blocks; b++) {
            unsigned char *p = w + b * block;
            for (size_t j = 0; j < block; j++) p[j] = rng() & 255;
            // Half scales of one. Q2_K stores two scales at the end.
            if (f.type == GGML_TYPE_Q2_K) {
                p[80] = p[82] = 0; p[81] = p[83] = 60;
            } else {
                p[0] = 0; p[1] = 60;
            }
        }
        f.unpack(w, ref.data(), ref.size());
        for (int rows : {1, 7, 8, 9, 17}) {
            int slots = k == width ? active : 1;
            auto ids = alloc<int>(rows * slots);
            auto x = alloc<float>(rows * k);
            auto y = alloc<float>(rows * slots * m);
            auto q = alloc<block_q8_1>(rows * GGML_PAD(k, MATRIX_ROW_PADDING) / 32);
            for (int i = 0; i < rows * slots; i++) ids[i] = rng() % cap;
            // Exactly representable in Q8_1, including each block's maximum.
            for (int i = 0; i < rows * k; i++) x[i] = i % 32 ? (int)(rng() % 255) - 127 : 127;
            project(w, f.type, cap, x, ids, y, k, m, rows, slots, q);
            if (!check(cudaDeviceSynchronize())) return 1;
            double err = 0, norm = 0;
            for (int i = 0; i < rows * slots * m; i++) {
                const auto *a = &ref[(ids[i / m] * m + i % m) * k];
                const auto *v = x + i / (slots * m) * k;
                double dot = 0;
                for (int j = 0; j < k; j++) dot += a[j] * v[j];
                err += (y[i] - dot) * (y[i] - dot);
                norm += dot * dot;
            }
            if (!(norm > 0 && err < norm * 1e-6)) {
                fprintf(stderr, "type=%d k=%d rows=%d relative L2 error=%g\n", f.type, k, rows, sqrt(err/norm));
                return 1;
            }
            cudaFree(ids); cudaFree(x); cudaFree(y); cudaFree(q);
            cases++;
        }
        cudaFree(w);
    }
    printf("%d CUDA projection cases passed\n", cases);
}
