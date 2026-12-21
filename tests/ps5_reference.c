/* Exercise the title's request path with Linux Vulkan. Keep the hardware's
 * capabilities, but bypass PCI-specific kernel selection for comparisons. */
#define main title_main
#include "../ps5/main.c"
#undef main

int sceSystemServiceHideSplashScreen(void) { return 0; }
int sceSystemServiceLoadExec(const char *file, const char *const *args) {
    (void)file;
    (void)args;
    abort();
}

#ifndef Q36_PS5_DIRECT
void q36_ps5_gpu_status(const char *phase) { (void)phase; }
void q36_ps5_gpu_config(const char *directory, bool tune) { (void)directory; (void)tune; }
void q36_ps5_save_pipelines(void) {}
#endif

int main(int argc, char **argv) {
    setenv("Q36_VK_BC250", "0", 1);
    char path[256];
    if (argc != 2 || argv[1][0] != '/' || strlen(argv[1]) >= 128) return 2;
    int fd = open_log(argv[1], path, sizeof(path));
    if (fd < 0) return 1;
    return run_smoke(fd, path, argv[1]);
}
