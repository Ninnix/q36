#include "shaders.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef Q36_REVISION
#define Q36_REVISION "unknown"
#endif

int q36_cli_main(int argc, char **argv);
int sceSystemServiceLoadExec(const char *, const char *const *);
int sceSystemServiceHideSplashScreen(void);

static _Noreturn void close_title(void) {
    /* A native title leaves through LoadExec, including engine error exits. */
    sceSystemServiceLoadExec("exit", NULL);
    for (;;) usleep(250000);
}

static _Noreturn void leave(int status) {
    fprintf(stderr, "\nq36-ps5: finished status=%d\n", status);
    fflush(NULL);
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

int main(void) {
    open_data();
    char storage[128], path[1024];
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
    if (fd < 0) leave(1);

    /* Kyty can write to /download0 even when the stdio imports are stubs. */
    size_t shaders = q36_ps5_check_shaders();
    char line[512];
    int n = snprintf(line, sizeof(line), "q36-ps5: revision %s, log %s\n"
                     "q36-ps5: checked %zu embedded shader headers\n", Q36_REVISION, path, shaders);
    if (n > 0 && (size_t)n < sizeof(line)) write(fd, line, n);
    if (!shaders || !freopen(path, "a", stdout) || !freopen(path, "a", stderr)) {
        const char *error = shaders ? "q36-ps5: freopen failed\n" : "q36-ps5: invalid shader bundle\n";
        write(fd, error, strlen(error));
        close(fd);
        close_title();
    }
    close(fd);
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    sceSystemServiceHideSplashScreen();
    setenv("radv_enable_unified_heap_on_apu", "true", 1);
    setenv("Q36_THREADS", "2", 1);

    char model[1024] = "/data/PS5LM/models/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf";
    snprintf(path, sizeof(path), "%s/model.txt", directory);
    FILE *fp = fopen(path, "r");
    if (fp) {
        if (!fgets(model, sizeof(model), fp) || (!strchr(model, '\n') && !feof(fp))) {
            fprintf(stderr, "q36-ps5: invalid model.txt\n");
            fclose(fp);
            leave(1);
        }
        fclose(fp);
        model[strcspn(model, "\r\n")] = '\0';
    }
    if (model[0] != '/') {
        fprintf(stderr, "q36-ps5: model path must be absolute\n");
        leave(1);
    }
    char *argv[] = {
        "q36", "--vulkan", "-m", model, "--ctx", "2048", "-t", "2",
        "--temp", "0", "-n", "64", "-p", "Explain what a radix tree is.", NULL
    };
    for (size_t i = 0; argv[i]; i++) fprintf(stderr, "q36-ps5: arg %s\n", argv[i]);
    int rc = q36_cli_main((int)(sizeof(argv) / sizeof(argv[0])) - 1, argv);
    fprintf(stderr, "\nq36-ps5: one-prompt returned %d\n", rc);
    leave(rc);
}
