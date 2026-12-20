#include "../ps5/shaders.c"
#include <assert.h>
#include <stdio.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    assert(q36_ps5_check_shaders() == count && count > 0);
    size_t len;
    assert(!q36_vk_read_shader("vulkan/missing.spv", &len));
    for (size_t i = 0; i < count; i++) {
        const char *name = shaders[i].path;
        void *code = q36_vk_read_shader(name, &len);
        assert(code && len >= 20 && len % 4 == 0);
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", argv[1], name);
        FILE *fp = fopen(path, "rb");
        void *expected = malloc(len);
        assert(fp && expected && fread(expected, 1, len, fp) == len);
        assert(fgetc(fp) == EOF && !ferror(fp) && !memcmp(code, expected, len));
        fclose(fp);
        free(expected);
        free(code);
    }
    printf("Verified %zu embedded PS5 shaders\n", count);
    return 0;
}
