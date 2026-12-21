#define Q36_PS5_DIRECT
#include "../q36.c"
#include <assert.h>

static char last_log[256];
void q36_ps5_log(const char *text) {
    snprintf(last_log, sizeof(last_log), "%s", text);
}

/* Exercise failures before a GGUF is opened, including a dispatch that
 * reports success but never writes its output. */
struct q36_gpu_tensor { float v[4]; };
enum { PASS, ALLOC, WRITE, DISPATCH, READBACK, STALE };
static int fault, live;

q36_gpu_tensor *q36_gpu_tensor_alloc(uint64_t bytes) {
    assert(bytes == sizeof(q36_gpu_tensor));
    if (fault == ALLOC && live == 2) return NULL;
    live++;
    return calloc(1, bytes);
}

void q36_gpu_tensor_free(q36_gpu_tensor *t) {
    if (t) live--;
    free(t);
}

int q36_gpu_tensor_write(q36_gpu_tensor *t, uint64_t offset, const void *src, uint64_t bytes) {
    assert(!offset && bytes == sizeof(t->v));
    memcpy(t->v, src, bytes);
    return fault != WRITE;
}

int q36_gpu_add_tensor(q36_gpu_tensor *out, const q36_gpu_tensor *a,
                       const q36_gpu_tensor *b, uint32_t n) {
    assert(n == 4);
    if (fault == DISPATCH) return 0;
    if (fault != STALE)
        for (uint32_t i = 0; i < n; i++) out->v[i] = a->v[i] + b->v[i];
    return 1;
}

int q36_gpu_tensor_read(const q36_gpu_tensor *t, uint64_t offset, void *dst, uint64_t bytes) {
    assert(!offset && bytes == sizeof(t->v));
    memcpy(dst, t->v, bytes);
    return fault != READBACK;
}

static void check_gpu_test(void) {
    const char *expect[] = {"4/4 sums verified", "allocation", "input write",
                            "dispatch", "readback", "incorrect sum"};
    for (fault = PASS; fault <= STALE; fault++) {
        assert(q36_ps5_gpu_test() == (fault == PASS));
        assert(!live && strstr(last_log, expect[fault]));
    }
}

static void check_model(void) {
    /* Cross a metadata refill boundary and place the rows beyond 4 GiB
     * without storing a full model in the test fixture. */
    char path[] = "/tmp/q36-gguf.XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    FILE *f = fdopen(fd, "wb");
    assert(f);
    const uint64_t offset = UINT64_C(1)<<32;
    const uint32_t magic[] = {Q36_GGUF_MAGIC, 3};
    const uint64_t counts[] = {1, 1, 4};
    const uint32_t str = GGUF_VALUE_STRING, dims = 2, type = Q36_TENSOR_F32;
    const uint64_t length = 65537, name_len = 17, shape[] = {4, 2};
    const float data[] = {1, 2, 3, 4, 5, 6, 7, 8};
#define PUT(x) assert(fwrite(&(x), sizeof(x), 1, f) == 1)
    PUT(magic);
    PUT(counts);
    fputs("test", f);
    PUT(str);
    PUT(length);
    assert(!fseeko(f, length-1, SEEK_CUR));
    fputc('x', f);
    PUT(name_len);
    fputs("token_embd.weight", f);
    PUT(dims);
    PUT(shape);
    PUT(type);
    PUT(offset);
    uint64_t start = align_up(ftello(f), 32);
    assert(!fseeko(f, start + offset, SEEK_SET));
    PUT(data);
#undef PUT
    assert(!fclose(f));

    q36_model m;
    model_open(&m, path, true);
    q36_str value;
    assert(m.header->loaded == 131072 && m.tensor_data_pos == start);
    assert(model_get_string(&m, "test", &value) && value.len == length);
    assert(value.ptr[length-1] == 'x');
    q36_tensor *t = model_find_tensor(&m, "token_embd.weight");
    assert(t && t->abs_offset == start + offset);
    float row[4];
    assert(q36_tensor_row_to_float(&m, t, 1, row, 4));
    assert(!memcmp(row, data+4, sizeof(row)));
    assert(!q36_tensor_row_to_float(&m, t, 2, row, 4));
    assert(q36_model_fingerprint(&m, false));
    assert(!q36_ps5_read(m.fd, UINT64_MAX, row, 1));
    assert(!q36_ps5_fill(m.header, Q36_PS5_HEADER_LIMIT, Q36_PS5_HEADER_LIMIT+1));
    assert(!truncate(path, m.size-1));
    assert(!q36_tensor_row_to_float(&m, t, 1, row, 4));
    model_close(&m);
    assert(!unlink(path));
}

static void check_engram(void) {
    char path[] = "/tmp/q36-engram.XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    FILE *f = fdopen(fd, "wb");
    assert(f);
    const char name[] = "per_layer_token_embd.weight";
    const uint32_t magic[] = {Q36_GGUF_MAGIC, 3}, dims = 2, type = Q36_TENSOR_Q8_0;
    const uint64_t counts[] = {1, 0, sizeof(name)-1}, shape[] = {128, 2};
    const uint64_t offset = UINT64_C(1)<<34;
    uint8_t row[136] = {0};
    row[1] = 0x3c; /* First Q8_0 block has scale 1. */
    row[2] = 7;
#define PUT(x) assert(fwrite(&(x), sizeof(x), 1, f) == 1)
    PUT(magic);
    PUT(counts);
    fputs(name, f);
    PUT(dims);
    PUT(shape);
    PUT(type);
    PUT(offset);
    assert(!fseeko(f, align_up(ftello(f),32)+offset+sizeof(row), SEEK_SET));
    PUT(row);
#undef PUT
    assert(!fclose(f));

    q36_model m = {.fd=-1, .ngram_fd=-1};
    g_q36_q4_ple.n_rows = 3;
    assert(!q36_q4_ngram_candidate(&m,path) && m.ngram_fd < 0);
    g_q36_q4_ple.n_rows = 2;
    assert(q36_q4_ngram_candidate(&m,path));
    assert(!unlink(path));
    float out[128];
    uint32_t index = 1;
    assert(q36_q4_ngram_read(&m,&index,1,out) && out[0] == 7 && out[127] == 0);
    index = 2;
    assert(!q36_q4_ngram_read(&m,&index,1,out));
    fd = m.ngram_fd;
    model_close(&m);
    assert(fcntl(fd,F_GETFD) == -1 && errno == EBADF);
}

static void check_spans(void) {
    uint8_t a[8], b[4];
    q36_ps5_span spans[3];
    q36_ps5_insert(spans, 0, 32, 28, 4)->data = b;
    q36_ps5_insert(spans, 1, 32, 8, 8)->data = a;
    assert(q36_ps5_lookup(spans, 2, 28, 4) == b);
    assert(q36_ps5_lookup(spans, 2, 10, 6) == a+2);
    assert(!q36_ps5_lookup(spans, 2, 7, 1));
    assert(!q36_ps5_lookup(spans, 2, 10, 7));
    assert(!q36_ps5_lookup(spans, 2, 16, 1));
    assert(!q36_ps5_insert(spans, 2, 32, 15, 2));
    assert(!q36_ps5_insert(spans, 2, 32, 27, 2));
    assert(!q36_ps5_insert(spans, 2, 32, 16, UINT64_MAX));
    assert(q36_ps5_insert(spans, 2, 32, 16, 12));
}

int main(void) {
    check_gpu_test();
    check_model();
    check_engram();
    check_spans();
    puts("PS5 GPU self-test and direct GGUF tests passed");
    return 0;
}
