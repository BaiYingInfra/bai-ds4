// Included after ds4's GGUF parser. Shards have independent file offsets;
// never expose them to the CUDA dense mapping or the native SSD slab allocator.
#include "experts.h"
typedef struct bai_external {
    ds4_model part[5];
    bai_layer layers[40];
    ds4_tensor *expert[40][3];
    uint64_t table_offset;
    void *cache;
} bai_external;

static bool bai_iq_type(uint32_t type) {
    // IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S and IQ2_S in the GGML type registry.
    return type == 16 || type == 17 || type == 18 || type == 19 || type == 22;
}

static void bai_close(bai_external *ext) {
    if (!ext) return;
    bai_release(ext->cache);
    for (int i = 0; i < 5; i++) model_close(&ext->part[i]);
    free(ext);
}

static void bai_open(ds4_model *m, const char *path) {
    ds4_str format, arch;
    if (!model_get_string(m, "bai.external", &format) || !ds4_streq(format, "ds41-ud-v1") ||
        !model_get_string(m, "general.architecture", &arch) || !ds4_streq(arch, "deepseek41"))
        ds4_die("expected a dense companion from bai/prepare.py");
    bai_external *ext = m->external = xcalloc(1, sizeof(*ext));
    for (int i = 0; i < 5; ++i) {
        char *name = NULL;
        if (asprintf(&name, "%s.%d", path, i+2) < 0) ds4_die("out of memory");
        ds4_model *p = ext->part + i;
        p->fd = open(name, O_RDONLY | O_CLOEXEC);
        struct stat st;
        if (p->fd < 0 || fstat(p->fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 32)
            ds4_die_errno("invalid external shard", name);
        p->file_size = p->size = st.st_size;
        p->map = mmap(NULL, p->size, PROT_READ, MAP_PRIVATE, p->fd, 0);
        if (p->map == MAP_FAILED) ds4_die_errno("cannot map external shard", name);
        free(name);
        model_parse_directory(p);
        if (gguf_split_field(p, "split.no") != i+1 || gguf_split_field(p, "split.count") != 6)
            ds4_die("external shard index mismatch");
    }
    const ds4_tensor *table = model_find_tensor(&ext->part[4], "per_layer_token_embd.weight");
    if (!table || table->type != DS4_TENSOR_Q5_K || table->ndim != 2 ||
        table->dim[0] != 256 || table->dim[1] != 768022850) ds4_die("invalid Q5_K Engram");
    ext->table_offset = table->abs_offset;
    posix_fadvise(ext->part[4].fd, 0, 0, POSIX_FADV_RANDOM);
    const char *projection[] = {"gate", "up", "down"};
    for (int il = 0; il < 40; ++il) {
        bai_layer *layer = &ext->layers[il];
        for (int j = 0; j < 3; ++j) {
            char name[80];
            snprintf(name, sizeof(name), "blk.%d.ffn_%s_exps.weight", il, projection[j]);
            for (int i = 0; i < 4; ++i) {
                ds4_model *p = &ext->part[i];
                ds4_tensor *t = model_find_tensor(p, name);
                if (!t) continue;
                if (ext->expert[il][j] || t->ndim != 3 || t->dim[2] != 384 ||
                    t->dim[0] != (j == 2 ? 2304 : 5120) || t->dim[1] != (j == 2 ? 5120 : 2304) ||
                    !(t->type == DS4_TENSOR_Q2_K || bai_iq_type(t->type)))
                    ds4_die("invalid external expert tensor");
                ext->expert[il][j] = t;
                layer->matrix[j] = (bai_matrix){p->fd, t->type, t->abs_offset, t->bytes / 384};
            }
            if (!ext->expert[il][j]) ds4_die("missing external expert tensor");
        }
        if (layer->matrix[0].type != layer->matrix[1].type) ds4_die("mixed gate/up types");
    }
    for (int i = 0; i < 40; ++i)
        for (int j = 0; j < 40; ++j)
            if (ext->layers[i].matrix[0].type == ext->layers[j].matrix[0].type &&
                ext->layers[i].matrix[2].type == ext->layers[j].matrix[2].type)
                ext->layers[i].group_layers++;
}
