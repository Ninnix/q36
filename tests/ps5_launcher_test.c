#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>

static int no_stdio;
static FILE *open_stream(int fd, const char *mode) {
    return no_stdio ? NULL : fdopen(fd, mode);
}

#define fdopen open_stream
#define main title_main
#include "../ps5/main.c"
#undef main
#undef fdopen
#include "../ps5/compat.c"

static size_t shaders = 3;
static const char *expected_model;

size_t q36_ps5_check_shaders(void) { return shaders; }
int sceSystemServiceHideSplashScreen(void) { return 0; }
int sceSystemServiceLoadExec(const char *file, const char *const *args) {
    (void)file;
    (void)args;
    abort();
}

int q36_cli_main(int argc, char **argv) {
    assert(expected_model && argc == 14 && !argv[argc]);
    assert(!strcmp(argv[1], "--vulkan") && !strcmp(argv[3], expected_model));
    assert(!strcmp(argv[8], "--temp") && !strcmp(argv[9], "0"));
    if (!no_stdio) {
        fputs("output\n", stdout);
        fputs("diagnostic\n", stderr);
    }
    return 7;
}

static void check_launch(const char *config, const char *model, const char *message) {
    if (config) {
        FILE *f = fopen("model.txt", "w");
        assert(f && fputs(config, f) >= 0 && !fclose(f));
    }
    expected_model = model;
    FILE *out = stdout, *err = stderr;
    char path[64];
    int fd = open_log(".", path, sizeof(path));
    assert(fd >= 0);
    int rc = run_smoke(fd, path, ".");
    assert(rc == (model ? 7 : 1));
    if (stdout != out) {
        assert(!no_stdio && stdout == stderr);
        FILE *stream = stdout;
        stdout = out;
        stderr = err;
        assert(!fclose(stream));
    } else {
        assert(!close(fd));
    }
    FILE *f = fopen(path, "r");
    char log[4096] = {0};
    assert(f && fread(log, 1, sizeof(log)-1, f) && !fclose(f));
    assert(strstr(log, message));
    if (model) {
        assert(strstr(log, model) && strstr(log, "one-prompt returned 7"));
        assert(!!strstr(log, "launcher log only") == no_stdio);
    } else {
        assert(!strstr(log, "starting CLI"));
    }
    if (config) assert(!unlink("model.txt"));
    assert(!unlink(path));
}

const char *__real_getprogname(void) { return NULL; }
int __real_mbtowc(wchar_t *out, const char *s, size_t n) {
    (void)out;
    (void)s;
    (void)n;
    return 0;
}

int main(void) {
    char dir[] = "/tmp/q36-ps5-test.XXXXXX";
    if (!mkdtemp(dir) || chdir(dir)) return 1;
    check_launch("/model.gguf\r\nignored", "/model.gguf", "output\ndiagnostic\n");
    no_stdio = 1;
    check_launch("/model.gguf", "/model.gguf", "starting CLI");
    check_launch(NULL, "/data/PS5LM/models/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf", "starting CLI");
    check_launch("relative\n", NULL, "must be absolute");
    check_launch("", NULL, "invalid or unreadable");
    char long_path[1025];
    memset(long_path, '/', sizeof(long_path)-1);
    long_path[sizeof(long_path)-1] = 0;
    check_launch(long_path, NULL, "invalid or unreadable");
    shaders = 0;
    check_launch(NULL, NULL, "invalid shader bundle");
    assert(!chdir("/") && !rmdir(dir));

    wchar_t wc = 0;
    assert(__wrap_mbtowc(&wc, "x", 1) == 1 && wc == 'x');
    assert(__wrap_mbtowc(&wc, "", 1) == 0);
    assert(__wrap_mbtowc(&wc, "\xff", 1) == -1);
    char *name = __wrap_strdup(__wrap_getprogname());
    assert(name && !strcmp(name, "q36"));
    free(name);
    puts("PS5 launcher tests passed");
    return 0;
}
