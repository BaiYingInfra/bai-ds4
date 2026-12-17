// Single-session GB10 path. Each type pair has its own packed slot strides.
// The mapped host buffers are directly addressable on integrated CUDA devices.
#include "experts.h"
#include "mmvq.cuh"
#include "quantize.cuh"
#include <algorithm>
#include <vector>
#include <map>
#include <unistd.h>
#include <errno.h>
#include <cstdio>

namespace {
constexpr int width = 5120, hidden = 2304, active = 6, experts = 384;
struct Pool {
    unsigned char *host = nullptr, *device = nullptr;
    std::vector<int> key;
    std::vector<uint64_t> age;
    ~Pool() { if (host) cudaFreeHost(host); }
};
struct Cache {
    std::map<int, Pool> pools;
    uint64_t clock = 0, reads = 0, hits = 0, bytes = 0;
    ~Cache() {
        fprintf(stderr, "bai: expert pool %lu bytes, reads %lu, hits %lu\n", bytes, reads, hits);
    }
};

bool check(cudaError_t status) {
    if (status == cudaSuccess) return true;
    fprintf(stderr, "bai: %s\n", cudaGetErrorString(status));
    return false;
}

bool read_expert(const bai_matrix &m, int expert, unsigned char *dst) {
    size_t done = 0;
    while (done < m.bytes) {
        ssize_t n = pread(m.fd, dst + done, m.bytes - done, m.offset + expert * m.bytes + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += n;
    }
    return true;
}

__global__ void swiglu(const float *gate, const float *up, const float *weights, float *mid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float g = fminf(gate[i], 10.f);
    mid[i] = (g / (1.f + expf(-g))) * fmaxf(-10.f, fminf(up[i], 10.f)) * weights[i / hidden];
}
__global__ void combine(const float *down, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float *p = down + i / width * active * width + i % width;
    float sum = 0;
    for (int j = 0; j < active; ++j) sum += p[j * width];
    out[i] = sum;
}

// Same row/slot layout as ds4_mmq_moe_vec_impl, with the source GGML type
// selected by each layer and a single scratch allocation for all projections.
void project(const void *w, ggml_type type, int capacity, const float *x,
             int *ids, float *out, int k, int m, int rows, int slots, block_q8_1 *q) {
    const int stride = GGML_PAD(k, MATRIX_ROW_PADDING);
    quantize_row_q8_1_cuda(x, nullptr, q, type, k, k, k, (int64_t)k * rows,
                           stride, 1, rows, 1, nullptr);
    const int batch = get_mmvq_mmid_max_batch(type, ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[0].cc));
    for (int i = 0; i < rows; i += batch) {
        mul_mat_vec_q_switch_type(w, type, q + i * (stride / 32), ids + i * slots, {},
            out + i * slots * m, k, m, std::min(batch, rows - i),
            k / 256, stride / 32, slots * m, capacity, 1, slots,
            m * (k / 256), stride / 32, m, 1, 1, 0, 0, 0, slots, nullptr);
    }
}
}

extern "C" void bai_release(void *cache) { delete static_cast<Cache *>(cache); }

extern "C" int bai_route(void **cache, const bai_layer *layer, int il, int rows,
                         const int *ids, const float *weights, const float *x,
                         float *gate, float *up, float *mid, float *down, float *out) {
    if (!*cache) *cache = new Cache;
    Cache &state = *static_cast<Cache *>(*cache);
    const auto *a = layer->matrix;
    Pool &pool = state.pools[a[0].type * 256 + a[2].type];
    if (!pool.host) {
        int capacity = std::max(experts, layer->group_layers * 64);
        size_t bytes = capacity * (2 * a[0].bytes + a[2].bytes);
        if (state.bytes + bytes > (32ull << 30)) {
            fprintf(stderr, "bai: expert layout exceeds 32 GiB pool limit\n");
            return 0;
        }
        if (!check(cudaHostAlloc(&pool.host, bytes, cudaHostAllocMapped))) return 0;
        if (!check(cudaHostGetDevicePointer(&pool.device, pool.host, 0))) {
            cudaFreeHost(pool.host);
            pool.host = nullptr;
            return 0;
        }
        pool.key.assign(capacity, -1);
        pool.age.resize(capacity);
        state.bytes += bytes;
        fprintf(stderr, "bai: gate=%d down=%d slots=%d pool_total=%lu\n",
                a[0].type, a[2].type, capacity, state.bytes);
    }
    int cap = (int)pool.key.size();
    std::vector<int> route(rows * active);
    if (!check(cudaDeviceSynchronize()) ||
        !check(cudaMemcpy(route.data(), ids, route.size() * sizeof(int), cudaMemcpyDeviceToHost))) return 0;
    // Pin all hits for this batch before selecting any victims. Publish new
    // keys only after all three matrices of every miss have been read.
    const int base = il * experts;
    int slot[experts];
    std::fill_n(slot, experts, -1);
    for (int s = 0; s < cap; ++s) {
        int id = pool.key[s] - base;
        if (id >= 0 && id < experts) slot[id] = s;
    }
    ++state.clock;
    for (int id : route) {
        if (id < 0 || id >= experts) return 0;
        if (slot[id] >= 0) pool.age[slot[id]] = state.clock;
    }
    std::vector<int> misses;
    for (int &id : route) {
        if (slot[id] < 0) {
            int s = std::min_element(pool.age.begin(), pool.age.end()) - pool.age.begin();
            if (pool.age[s] == state.clock) return 0;
            pool.age[s] = state.clock;
            pool.key[s] = -1;
            slot[id] = s;
            misses.push_back(id);
        } else state.hits++;
        id = slot[id];
    }
    const size_t offset[] = {0, cap * a[0].bytes, 2 * cap * a[0].bytes};
    int failed = 0;
    int count = (int)misses.size() * 3;
    #pragma omp parallel for num_threads(12) schedule(dynamic) reduction(|:failed) if(count > 1)
    for (int i = 0; i < count; ++i) {
        int k = i % 3, id = misses[i / 3];
        failed |= !read_expert(a[k], id, pool.host + offset[k] + slot[id] * a[k].bytes);
    }
    if (failed) return 0;
    for (int id : misses) pool.key[slot[id]] = base + id;
    state.reads += misses.size();

    int *mapped = nullptr;
    size_t qbytes = std::max(route.size() * GGML_PAD(hidden, MATRIX_ROW_PADDING),
                             (size_t)rows * GGML_PAD(width, MATRIX_ROW_PADDING)) / 32 * sizeof(block_q8_1);
    if (!check(cudaMallocAsync(&mapped, qbytes + route.size() * sizeof(int), nullptr))) return 0;
    bool ok = check(cudaMemcpy(mapped, route.data(), route.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (ok) {
        auto *q = reinterpret_cast<block_q8_1 *>(mapped + route.size());
        project(pool.device, (ggml_type)a[0].type, cap, x, mapped, gate, width, hidden, rows, active, q);
        project(pool.device + offset[1], (ggml_type)a[1].type, cap, x, mapped, up, width, hidden, rows, active, q);
        swiglu<<<rows * active * hidden / 256, 256>>>(gate, up, weights, mid);
        project(pool.device + offset[2], (ggml_type)a[2].type, cap, mid, mapped, down, hidden, width, rows * active, 1, q);
        combine<<<rows * width / 256, 256>>>(down, out);
        ok = check(cudaGetLastError());
    }
    return check(cudaFreeAsync(mapped, nullptr)) && ok && check(cudaDeviceSynchronize());
}
