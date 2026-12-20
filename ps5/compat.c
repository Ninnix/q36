#include <sys/types.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* Mesa compares this name with its per-application rules. */
const char *__real_getprogname(void);
const char *__wrap_getprogname(void) {
    const char *name = __real_getprogname();
    return name ? name : "q36";
}

/* RADV duplicates option names at startup. Keep them on the same heap as
 * the title's wrapped free, even when the guest libc has no strdup. */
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
