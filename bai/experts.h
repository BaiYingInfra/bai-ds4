#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int fd, type;
    uint64_t offset, bytes;
} bai_matrix;
typedef struct {
    bai_matrix matrix[3];
    int group_layers;
} bai_layer;
void bai_release(void *cache);
int bai_route(void **cache, const bai_layer *layer, int il, int rows,
              const int *ids, const float *weights, const float *x,
              float *gate, float *up, float *mid, float *down, float *out);
#ifdef __cplusplus
}
#endif
