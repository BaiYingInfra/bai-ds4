// Exercise the actual directory and expert readers, without a model or GPU.
#include "../ds4.c"
#include <assert.h>

int main(void) {
    // GGML block sizes from the layouts in cuda/mmq/ggml-common.h.
    const uint32_t types[] = {10, 16, 17, 18, 19, 22};
    const uint32_t sizes[] = {84, 66, 74, 98, 50, 82};
    for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        ds4_tensor t = {.type = types[i], .ndim = 3};
        for (uint64_t blocks = 1; blocks <= 64; blocks++) {
            t.dim[0] = blocks * 256;
            t.dim[1] = 2304;
            t.dim[2] = 384;
            uint64_t bytes;
            assert(tensor_nbytes(t.type, t.dim[0] * t.dim[1] * t.dim[2], &bytes));
            assert(routed_expert_row_bytes(&t) == blocks * sizes[i]);
            assert(bytes == routed_expert_row_bytes(&t) * t.dim[1] * t.dim[2]);
        }
    }
    puts("384 GGUF row / tensor size cases passed");
    return 0;
}
