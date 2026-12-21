#pragma once

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

/* Keep these messages visible even if the title cannot redirect stdio. */
void q36_ps5_log(const char *text);
#define Q36_PS5_LOG(...) do { \
    char ps5_message[256]; \
    snprintf(ps5_message, sizeof(ps5_message), __VA_ARGS__); \
    q36_ps5_log(ps5_message); \
} while (0)

static inline bool q36_ps5_read(int fd, uint64_t offset, void *dst, uint64_t bytes) {
    if (offset > INT64_MAX || bytes > INT64_MAX - offset) return false;
    while (bytes) {
        size_t chunk = bytes > (4u<<20) ? (4u<<20) : (size_t)bytes;
        ssize_t n = pread(fd, dst, chunk, (off_t)offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (!n) Q36_PS5_LOG("q36-ps5: unexpected EOF at %llu\n", (unsigned long long)offset);
            else Q36_PS5_LOG("q36-ps5: pread failed at %llu, errno %d\n", (unsigned long long)offset, errno);
            return false;
        }
        offset += n;
        dst = (uint8_t *)dst + n;
        bytes -= n;
    }
    return true;
}

/* GGUF keys, tensor names and vocabulary strings borrow pointers into this
 * prefix. Keep their addresses stable and read only as the parser advances. */
enum { Q36_PS5_HEADER_LIMIT = 32u<<20 };
typedef struct {
    int fd;
    uint64_t loaded;
    uint8_t data[];
} q36_ps5_header;

static inline bool q36_ps5_fill(q36_ps5_header *h, uint64_t limit, uint64_t end) {
    if (end > limit || limit > Q36_PS5_HEADER_LIMIT) return false;
    if (end <= h->loaded) return true;
    end = (end + 65535) & ~UINT64_C(65535);
    if (end > limit) end = limit;
    if (!q36_ps5_read(h->fd, h->loaded, h->data + h->loaded, end - h->loaded)) return false;
    h->loaded = end;
    return true;
}

/* The GPU cache uses real pointers as keys. Translate file offsets to the
 * corresponding host-visible Vulkan ranges, including slices of a tensor. */
typedef struct {
    uint64_t offset, size;
    uint8_t *data;
} q36_ps5_span;

static inline uint32_t q36_ps5_upper(const q36_ps5_span *spans, uint32_t count, uint64_t offset) {
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (spans[mid].offset <= offset) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline q36_ps5_span *q36_ps5_insert(q36_ps5_span *spans, uint32_t count,
                                            uint64_t limit, uint64_t offset, uint64_t size) {
    if (!size || offset > limit || size > limit-offset) return NULL;
    uint32_t i = q36_ps5_upper(spans, count, offset);
    if ((i && spans[i-1].offset + spans[i-1].size > offset) ||
        (i < count && offset + size > spans[i].offset)) return NULL;
    memmove(spans+i+1, spans+i, (count-i)*sizeof(*spans));
    spans[i] = (q36_ps5_span){offset, size, NULL};
    return &spans[i];
}

static inline const uint8_t *q36_ps5_lookup(const q36_ps5_span *spans, uint32_t count,
                                           uint64_t offset, uint64_t size) {
    uint32_t i = q36_ps5_upper(spans, count, offset);
    if (!i) return NULL;
    const q36_ps5_span *s = &spans[i-1];
    uint64_t delta = offset - s->offset;
    if (!s->data || delta >= s->size || size > s->size - delta) return NULL;
    return s->data + delta;
}

typedef struct {
    uint32_t type, width;
} q36_ps5_pack;

bool q36_ps5_upload_weights(int fd, const uint64_t *offsets, const uint64_t *sizes,
                            const q36_ps5_pack *pack, uint32_t count);
void q36_ps5_gpu_status(const char *phase);
void q36_ps5_gpu_config(const char *cache_directory, bool tune);
void q36_ps5_save_pipelines(void);
void q36_ps5_layer_end(unsigned layer, unsigned total);
