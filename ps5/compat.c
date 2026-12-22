#include <sys/types.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* Directory streams in a title use the public kernel entry point. */
int sceKernelGetdents(int, char *, int);
int __wrap_getdents(int fd, char *buf, int size) {
    int n = sceKernelGetdents(fd, buf, size);
    if (n >= 0) return n;
    errno = EIO;
    return -1;
}

int __wrap___isfinitef(float value) {
    return __builtin_isfinite(value);
}

/* Mesa scans SPIR-V strings for a terminator. */
void *__wrap_memchr(const void *src, int c, size_t n) {
    const unsigned char *p = src;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == (unsigned char)c) return (void *)(p+i);
    }
    return NULL;
}

/* Keep SPIR-V interface sorting and lookup independent of libc exports. */
typedef int (*compare_fn)(const void *, const void *);

void *__wrap_bsearch(const void *key, const void *base, size_t n, size_t size, compare_fn cmp) {
    const unsigned char *p = base;
    while (n) {
        const unsigned char *mid = p + (n/2)*size;
        int c = cmp(key, mid);
        if (!c) return (void *)mid;
        if (c > 0) {
            p = mid + size;
            n--;
        }
        n /= 2;
    }
    return NULL;
}

void __wrap_qsort(void *base, size_t n, size_t size, compare_fn cmp) {
    unsigned char *p = base;
    for (size_t gap = n/2; gap; gap /= 2) {
        for (size_t i = gap; i < n; i++) {
            for (size_t j = i; j >= gap; j -= gap) {
                unsigned char *a = p + (j-gap)*size, *b = p + j*size;
                if (cmp(a, b) <= 0) break;
                for (size_t k = 0; k < size; k++) {
                    unsigned char tmp = a[k];
                    a[k] = b[k];
                    b[k] = tmp;
                }
            }
        }
    }
}

/* Mesa compares this name with its per-application rules. */
const char *__real_getprogname(void);
const char *__wrap_getprogname(void) {
    const char *name = __real_getprogname();
    return name ? name : "q36";
}

/* RADV duplicates option names at startup. Keep them on the same heap as
 * the title's wrapped free. */
char *__wrap_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *copy = malloc(n);
    return copy ? memcpy(copy, s, n) : NULL;
}

/* A zero-length match on a non-NUL byte makes the SDK regex parser
 * allocate forever while RADV reads its application rules. */
int __real_mbtowc(wchar_t *, const char *, size_t);
int __wrap_mbtowc(wchar_t *out, const char *s, size_t n) {
    int len = __real_mbtowc(out, s, n);
    if (len || !s || !n || !*s) return len;
    if ((unsigned char)*s > 127) return -1;
    if (out) *out = *s;
    return 1;
}

int isatty(int fd) {
    (void)fd;
    errno = ENOTTY;
    return 0;
}

/* These calls are cache hints; no title module exports posix_fadvise. */
int posix_fadvise(int fd, off_t offset, off_t length, int advice) {
    (void)fd;
    (void)offset;
    (void)length;
    (void)advice;
    return 0;
}
