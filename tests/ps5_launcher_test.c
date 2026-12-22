#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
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
#include <sys/socket.h>

/* Deliberately split delimiters, lengths and responses across calls. */
static const char *input;
static char response[8192];
static size_t written;

static ssize_t pull(int fd, void *data, size_t size, int flags) {
    assert(fd == -1 && flags == MSG_DONTWAIT);
    if (size > 3) size = 3;
    if (size > strlen(input)) size = strlen(input);
    memcpy(data, input, size);
    input += size;
    return size;
}

static ssize_t push(int fd, const void *data, size_t size, int flags) {
    assert(fd == -1 && (flags & MSG_NOSIGNAL));
    if (size > 7) size = 7;
    assert(written+size < sizeof(response));
    memcpy(response+written, data, size);
    written += size;
    return size;
}

#define recv pull
#define send push
#include "../ps5/http.c"
#undef send
#undef recv

static size_t shaders = 3;
static const char *expected_model;

size_t q36_ps5_check_shaders(void) { return shaders; }
int sceKernelGetdents(int fd, char *buf, int size) {
    (void)buf;
    return fd < 0 ? -1 : size;
}
int sceSystemServiceHideSplashScreen(void) { return 0; }
int sceSystemServiceLoadExec(const char *file, const char *const *args) {
    (void)file;
    (void)args;
    abort();
}

static const char *expected_prompt = "Explain what a radix tree is.";
static int expected_tokens = 64;

int ps5_run(const ps5_config *cfg, const char *prompt) {
    assert(expected_model && !strcmp(cfg->model, expected_model));
    assert(cfg->tokens == expected_tokens && !strcmp(prompt, expected_prompt));
    if (!no_stdio) fputs("diagnostic\n", stderr);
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
    char directory[128];
    assert(getcwd(directory, sizeof(directory)));
    int rc = run_smoke(fd, path, directory);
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
        assert(!strstr(log, "one-prompt returned"));
    }
    assert(!strstr(log, "private") && !strstr(log, "0123456789abcdef"));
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

static int compare_int(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}

static int calls;
static int echo(void *state, const char *prompt, ps5_reply *out) {
    assert(!state);
    calls++;
    if (prompt) {
        assert(!strcmp(prompt, "hello"));
        memcpy(out->text, "world", 5);
        out->len = 5;
    }
    return 0;
}

static void check_request(const char *msg, int status, const char *match) {
    input = msg;
    written = 0;
    char data[8192];
    ps5_reply reply = {.text=data};
    assert(request(-1, "0123456789abcdef", echo, NULL, &reply) == status);
    response[written] = 0;
    if (match) assert(strstr(response, match));
}

static void check_options(const char *text, bool expected) {
    char buf[256];
    strcpy(buf, text);
    ps5_config cfg = {.ctx=2048, .tokens=64};
    assert(parse_config(&cfg, buf) == expected);
}

int main(void) {
    char dir[] = "/tmp/q36-ps5-test.XXXXXX";
    if (!mkdtemp(dir) || chdir(dir)) return 1;
    check_launch("/model.gguf\r\nignored", "/model.gguf", "diagnostic\n");
    no_stdio = 1;
    check_launch("/model.gguf", "/model.gguf", "tokens=64");
    char model[128];
    snprintf(model, sizeof(model), "%s/model.gguf", dir);
    check_launch(NULL, model, "ctx=2048");
    int fd = open("config.txt", O_WRONLY|O_CREAT, 0600);
    const char *config = "tokens=256\r\nmtp=3\ntune=1\nkey=0123456789abcdef";
    assert(fd >= 0 && ps5_write(fd, config, strlen(config)) && !close(fd));
    expected_prompt = "private\nprompt";
    expected_tokens = 256;
    fd = open("prompt.txt", O_WRONLY|O_CREAT, 0600);
    assert(fd >= 0 && ps5_write(fd, expected_prompt, strlen(expected_prompt)) && !close(fd));
    check_launch(NULL, model, "tokens=256 think=1 mtp=3");
    assert(!unlink("config.txt") && !unlink("prompt.txt"));
    check_options("port=8080", false);
    check_options("ui=1", true);
    check_options("ui=agent", true);
    check_options("ui=agent\nui=0", false);
    check_options("ui=agent\nvalidate=1", false);
    check_options("ui=0\nvalidate=1", true);
    check_options("ui=1\nvalidate=1", false);
    check_options("ui=2", false);
    assert(__wrap_getdents(3,NULL,512)==512);
    assert(__wrap_getdents(-1,NULL,512)==-1 && errno==EIO);
    check_options("port=8080\nkey=0123456789abcdef", true);
    check_options("port=8080\nkey=short", false);
    check_options("mtp=1", false);
    check_options("mtp=2\nvalidate=1", false);
    check_options("ctx=512\ntokens=512", false);
    check_options("tokens=-1", false);
    check_options("tokens=10000000000", false);
    check_options("tokens=1\ntokens=2", false);
    check_options("unknown=1", false);
#define CHAT "POST /chat HTTP/1.1\r\n"
#define AUTH "Authorization: Bearer 0123456789abcdef\r\n"
    check_request("GET / HTTP/1.1\r\n\r\n", 0, "<title>QuarkStar");
    check_request(CHAT "\r\n", 401, NULL);
    check_request(CHAT "Authorization: Bearer wrong\r\n\r\n", 401, NULL);
    check_request(CHAT AUTH "Content-Length: 20000\r\n\r\n", 413, NULL);
    check_request(CHAT AUTH "Content-Length: 5\r\n\r\nhi", 400, NULL);
    check_request(CHAT AUTH "Content-Length: 5\r\ncontent-length: 3\r\n\r\nhello", 400, NULL);
    check_request(CHAT AUTH "Transfer-Encoding: chunked\r\n\r\n", 400, NULL);
    check_request("POST /shutdown HTTP/1.1\r\n\r\n", 401, NULL);
    check_request(CHAT AUTH "content-length: 5\r\n\r\nhello", 0, "\r\n\r\nworld");
    check_request("POST /reset HTTP/1.1\r\n" AUTH "\r\n", 0, "200 OK");
    check_request("POST /shutdown HTTP/1.1\r\n" AUTH "\r\n", -1, "200 OK");
    assert(calls == 2);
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
    assert(__wrap___isfinitef(0) && !__wrap___isfinitef(INFINITY) && !__wrap___isfinitef(NAN));
    const char text[] = "shader";
    assert(__wrap_memchr(text, 0, sizeof(text)) == text+6);
    assert(!__wrap_memchr(text, 0, 6));
    int ids[] = {7, 5, 3, 5, 9, 1};
    __wrap_qsort(ids, 6, sizeof(int), compare_int);
    for (int i = 1; i < 6; i++) assert(ids[i-1] <= ids[i]);
    for (int i = 0; i <= 10; i++) {
        int *p = __wrap_bsearch(&i, ids, 6, sizeof(int), compare_int);
        assert(i%2 ? p && *p == i : !p);
    }
    puts("PS5 launcher tests passed");
    return 0;
}
