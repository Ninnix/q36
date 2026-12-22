#include "shaders.h"
#include "service.h"
#include "loader.h"
#ifdef Q36_PS5_UI
#include "ui.h"
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef Q36_REVISION
#define Q36_REVISION "unknown"
#endif

int sceSystemServiceLoadExec(const char *, const char *const *);
int sceSystemServiceHideSplashScreen(void);

/* The launcher can still report progress when the runtime has no stdio. */
static int log_fd = -1;

uint64_t ps5_now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec*1000 + t.tv_nsec/1000000;
}

bool ps5_write(int fd, const void *buf, size_t size) {
    const char *p = buf;
    while (size) {
        ssize_t n = write(fd, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        size -= n;
    }
    return true;
}

void q36_ps5_log(const char *text) {
    if (log_fd >= 0) ps5_write(log_fd, text, strlen(text));
}

static _Noreturn void close_title(void) {
    /* A native title leaves through LoadExec, including engine error exits. */
    sceSystemServiceLoadExec("exit", NULL);
    for (;;) usleep(250000);
}

static _Noreturn void leave(int status) {
#ifdef Q36_PS5_UI
    if (status) ps5_ui_error("QuarkStar stopped during initialization.");
    ps5_ui_close();
#endif
    fflush(NULL);
    char line[64];
    snprintf(line, sizeof(line), "\nq36-ps5: finished status=%d\n", status);
    q36_ps5_log(line);
    close_title();
}

_Noreturn void __wrap_exit(int status) {
    leave(status);
}

static int data_writable(void) {
    mkdir("/data/q36", 0777);
    FILE *fp = fopen("/data/q36/.probe", "w");
    if (!fp) return 0;
    fclose(fp);
    unlink("/data/q36/.probe");
    return 1;
}

static void open_data(void) {
    if (data_writable()) return;
    /* OnionHEN handles this request for titles on its jailbreak allowlist. */
    FILE *fp = fopen("/download0/etahen_jailbreak.tmp", "w");
    if (!fp) return;
    fprintf(fp, "{\"PID\":%ld}\n", (long)getpid());
    fclose(fp);
    if (rename("/download0/etahen_jailbreak.tmp", "/download0/etahen_jailbreak") != 0) return;
    for (int attempt = 0; attempt < 40; attempt++) {
        usleep(250000);
        if (data_writable()) return;
    }
}

static int open_log(const char *directory, char *path, size_t size) {
    mkdir(directory, 0777);
    snprintf(path, size, "%s/smoke.log", directory);
    return open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
}

static int read_model_path(const char *path, char *model, size_t size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return errno == ENOENT;

    size_t used = 0;
    int valid = 0;
    while (used < size) {
        ssize_t n = read(fd, model + used, size - used);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) break;
        if (!n) {
            model[used] = '\0';
            valid = used > 0;
            break;
        }
        for (ssize_t i = 0; i < n; i++, used++) {
            if (!model[used]) goto done;
            if (model[used] == '\r' || model[used] == '\n') {
                model[used] = '\0';
                valid = used > 0;
                goto done;
            }
        }
    }
done:
    close(fd);
    return valid;
}

/* Missing files preserve defaults. Never interpret a truncated config or key. */
static bool read_text(const char *directory, const char *name, char *buf, size_t cap) {
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", directory, name);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return errno == ENOENT;
    size_t len = 0;
    while (len < cap) {
        ssize_t n = read(fd, buf+len, cap-len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            close(fd);
            if (n < 0 || !len) return false;
            buf[len] = 0;
            return !memchr(buf, 0, len);
        }
        len += n;
    }
    close(fd);
    return false;
}

static bool parse_config(ps5_config *c, char *text) {
    struct { const char *name; int *dst; int min, max; } opts[] = {
        {"ctx", &c->ctx, 128, 32768}, {"tokens", &c->tokens, 1, 8192},
        {"think", &c->think, 0, 1}, {"mtp", &c->mtp, 0, 8},
        {"warmup", &c->warmup, 0, 1}, {"cache", &c->cache, 0, 1},
        {"tune", &c->tune, 0, 1}, {"validate", &c->validate, 0, 1},
        {"port", &c->port, 0, 65535},
        {"loopback", &c->loopback, 0, 1}, {"ui", &c->ui, 0, 1}
    };
    unsigned seen = 0;
    while (*text) {
        char *line = text;
        while (*text && *text != '\r' && *text != '\n') text++;
        if (*text) *text++ = 0;
        if (!*line || *line == '#') continue;
        char *v = strchr(line, '=');
        if (!v || !v[1]) return false;
        *v++ = 0;
        if (!strcmp(line, "key")) {
            size_t len = strlen(v);
            if (c->key[0] || len < 16 || len >= sizeof(c->key)) return false;
            for (size_t j = 0; j < len; j++)
                if (v[j] < 33 || v[j] > 126) return false;
            memcpy(c->key, v, len+1);
            continue;
        }
        size_t i = 0;
        while (i < sizeof(opts)/sizeof(*opts) && strcmp(line, opts[i].name)) i++;
        if (i == sizeof(opts)/sizeof(*opts) || (seen & (1u<<i))) return false;
        seen |= 1u<<i;
        if (opts[i].dst==&c->ui && !strcmp(v,"agent")) {
            c->ui=PS5_UI_AGENT;
            continue;
        }
        int n = 0;
        for (; *v; v++) {
            if (*v < '0' || *v > '9') return false;
            n = n*10 + (*v-'0');
            if (n > opts[i].max) return false;
        }
        if (n < opts[i].min) return false;
        *opts[i].dst = n;
    }
    return c->tokens < c->ctx && c->mtp != 1 &&
           (!c->port || (c->port >= 1024 && c->key[0])) &&
           (!c->validate || (!c->mtp && !c->port && c->ui<=0));
}

static int run_smoke(int fd, const char *log_path, const char *directory) {
    log_fd = fd;
    ps5_config cfg = {.directory=directory, .ctx=2048, .think=-1, .tune=-1,
                      .cache=1, .ui=PS5_UI_AUTO, .start_ms=ps5_now_ms()};

    size_t shaders = q36_ps5_check_shaders();
    char line[1152];
    snprintf(line, sizeof(line), "q36-ps5: revision %s, log %s\n"
             "q36-ps5: checked %zu embedded shader headers\n", Q36_REVISION, log_path, shaders);
    q36_ps5_log(line);
    if (!shaders) {
        q36_ps5_log("q36-ps5: invalid shader bundle\n");
        return 1;
    }

    /* Share the log offset with the engine without closing an existing
     * stream when redirection fails. Replies use a separate descriptor. */
    FILE *stream = fdopen(fd, "w");
    if (stream && setvbuf(stream, NULL, _IONBF, 0) == 0) {
        stdout = stderr = stream;
    } else {
        q36_ps5_log("q36-ps5: stdio capture unavailable, launcher log only\n");
    }
    sceSystemServiceHideSplashScreen();
    setenv("radv_enable_unified_heap_on_apu", "true", 1);
    setenv("Q36_THREADS", "2", 1);

    char path[256], config[2049] = "";
    snprintf(cfg.model, sizeof(cfg.model), "%s/model.gguf", directory);
    snprintf(path, sizeof(path), "%s/model.txt", directory);
    if (!read_model_path(path, cfg.model, sizeof(cfg.model))) {
        q36_ps5_log("q36-ps5: invalid or unreadable model.txt\n");
        return 1;
    }
    if (cfg.model[0] != '/') {
        q36_ps5_log("q36-ps5: model path must be absolute\n");
        return 1;
    }
    if (!read_text(directory, "config.txt", config, sizeof(config)) || !parse_config(&cfg, config)) {
        q36_ps5_log("q36-ps5: invalid config.txt, check options and HTTP key\n");
        return 1;
    }
    static char prompt[PS5_PROMPT_MAX+1];
    prompt[0]=0;
    if ((!cfg.port || cfg.ui>0) && !read_text(directory, "prompt.txt", prompt, sizeof(prompt))) {
        q36_ps5_log("q36-ps5: invalid or unreadable prompt.txt\n");
        return 1;
    }
    if (cfg.ui<0) cfg.ui=!cfg.port && !cfg.validate && !prompt[0];
    if (!prompt[0]) strcpy(prompt,"Explain what a radix tree is.");
#ifdef Q36_PS5_UI
    if (cfg.ui && !ps5_ui_open(&cfg)) {
        /* A port configured for the menu must never start listening by itself. */
        if (cfg.port) return 1;
        q36_ps5_log("q36-ps5: UI unavailable, running one prompt\n");
        cfg.ui=0;
    }
#else
    cfg.ui=0;
#endif
    if (!cfg.tokens) cfg.tokens=cfg.ui ? (cfg.ctx>512 ? 512 : cfg.ctx-1) : 64;
    if (cfg.think<0) cfg.think=!cfg.ui;
    if (cfg.tune<0) cfg.tune=cfg.ui;
    snprintf(line, sizeof(line), "q36-ps5: model %s\n", cfg.model);
    q36_ps5_log(line);
    Q36_PS5_LOG("q36-ps5: ctx=%d tokens=%d think=%d mtp=%d warmup=%d cache=%d tune=%d validate=%d port=%d\n",
                cfg.ctx, cfg.tokens, cfg.think, cfg.mtp, cfg.warmup, cfg.cache, cfg.tune, cfg.validate, cfg.port);
    int rc = ps5_run(&cfg, prompt);
    Q36_PS5_LOG("q36-ps5: %s returned %d\n", cfg.ui ? "launcher" : cfg.port ? "server" : "one-prompt", rc);
#ifdef Q36_PS5_UI
    ps5_ui_close();
#endif
    return rc;
}

int main(void) {
    open_data();
    char storage[128], path[256];
    const char *directory = "/data/q36";
    int fd = open_log(directory, path, sizeof(path));
    if (fd < 0) {
        directory = "/download0/q36";
        fd = open_log(directory, path, sizeof(path));
        /* A HEN may move the process outside its title sandbox. */
        for (int slot = 0; fd < 0 && slot <= 50; slot++) {
            snprintf(storage, sizeof(storage), "/mnt/sandbox/PPSA99576_%03d/download0/q36", slot);
            directory = storage;
            fd = open_log(directory, path, sizeof(path));
        }
    }
    if (fd < 0) close_title();
    leave(run_smoke(fd, path, directory));
}
