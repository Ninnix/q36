#include "shaders.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef Q36_REVISION
#define Q36_REVISION "unknown"
#endif

int q36_cli_main(int argc, char **argv);
int sceSystemServiceLoadExec(const char *, const char *const *);
int sceSystemServiceHideSplashScreen(void);

/* The launcher can still report progress when the runtime has no stdio. */
static int log_fd = -1;

static void log_text(const char *text) {
    size_t left = strlen(text);
    while (left && log_fd >= 0) {
        ssize_t n = write(log_fd, text, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        text += n;
        left -= n;
    }
}

/* An unsupported file mapping can stop the guest inside the syscall. */
void *q36_ps5_mmap(void *addr, size_t size, int prot, int flags, int fd, off_t offset) {
    char line[96];
    snprintf(line, sizeof(line), "q36-ps5: file-backed mmap, %zu bytes\n", size);
    log_text(line);
    return mmap(addr, size, prot, flags, fd, offset);
}

static _Noreturn void close_title(void) {
    /* A native title leaves through LoadExec, including engine error exits. */
    sceSystemServiceLoadExec("exit", NULL);
    for (;;) usleep(250000);
}

static _Noreturn void leave(int status) {
    fflush(NULL);
    char line[64];
    snprintf(line, sizeof(line), "\nq36-ps5: finished status=%d\n", status);
    log_text(line);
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

static int run_smoke(int fd, const char *log_path, const char *directory) {
    log_fd = fd;

    size_t shaders = q36_ps5_check_shaders();
    char line[1152];
    snprintf(line, sizeof(line), "q36-ps5: revision %s, log %s\n"
             "q36-ps5: checked %zu embedded shader headers\n", Q36_REVISION, log_path, shaders);
    log_text(line);
    if (!shaders) {
        log_text("q36-ps5: invalid shader bundle\n");
        return 1;
    }

    /* Share the offset with the launcher. A failed freopen would close the
     * original stream and leave the CLI writing to an invalid FILE. */
    FILE *stream = fdopen(fd, "w");
    if (stream && setvbuf(stream, NULL, _IONBF, 0) == 0) {
        stdout = stderr = stream;
    } else {
        log_text("q36-ps5: stdio capture unavailable, launcher log only\n");
    }
    sceSystemServiceHideSplashScreen();
    setenv("radv_enable_unified_heap_on_apu", "true", 1);
    setenv("Q36_THREADS", "2", 1);

    char model[1024] = "/data/PS5LM/models/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf";
    char path[256];
    snprintf(path, sizeof(path), "%s/model.txt", directory);
    if (!read_model_path(path, model, sizeof(model))) {
        log_text("q36-ps5: invalid or unreadable model.txt\n");
        return 1;
    }
    if (model[0] != '/') {
        log_text("q36-ps5: model path must be absolute\n");
        return 1;
    }
    char *argv[] = {
        "q36", "--vulkan", "-m", model, "--ctx", "2048", "-t", "2",
        "--temp", "0", "-n", "64", "-p", "Explain what a radix tree is.", NULL
    };
    for (size_t i = 0; argv[i]; i++) {
        snprintf(line, sizeof(line), "q36-ps5: arg %s\n", argv[i]);
        log_text(line);
    }
    log_text("q36-ps5: starting CLI\n");
    int rc = q36_cli_main((int)(sizeof(argv) / sizeof(argv[0])) - 1, argv);
    snprintf(line, sizeof(line), "\nq36-ps5: one-prompt returned %d\n", rc);
    log_text(line);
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
