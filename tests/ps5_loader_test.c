#define Q36_PS5_DIRECT
#include "../q36.c"
#include <assert.h>

void q36_ps5_log(const char *text) { (void)text; }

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
    check_model();
    check_spans();
    puts("PS5 direct GGUF tests passed");
    return 0;
}
