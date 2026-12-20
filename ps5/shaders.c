#include "shaders.h"
#include <stdlib.h>
#include <string.h>

/* chdir can be denied even when the title has access to /data. Keep both
 * capability probes and pipeline creation independent of the sandbox. */
static const struct {
    const char *path;
    size_t size;
    const char *code;
} shaders[] = {
#include "shaders.inc"
};

static const size_t count = sizeof(shaders) / sizeof(shaders[0]);

size_t q36_ps5_check_shaders(void) {
    for (size_t i = 0; i < count; i++) {
        if (shaders[i].size < 20 || shaders[i].size % 4 ||
            memcmp(shaders[i].code, "\x03\x02\x23\x07", 4)) return 0;
    }
    return count;
}

void *q36_vk_read_shader(const char *path, size_t *len_out) {
    for (size_t i = 0; i < count; i++) {
        if (strcmp(path, shaders[i].path)) continue;
        size_t size = shaders[i].size;
        void *buf = malloc(size);
        if (!buf) return NULL;
        *len_out = size;
        return memcpy(buf, shaders[i].code, size);
    }
    return NULL;
}
