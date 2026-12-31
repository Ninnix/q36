#ifndef Q36_TOOL_TEXT_H
#define Q36_TOOL_TEXT_H

#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include "q36.h"

/* Once Qwen4 opens a tool call, only the XML framing is fixed. Stop
 * before '=' since it can share a token with the function name. */
static inline int q36_qwen4_function_token(q36_engine *e, const char *raw, size_t len) {
    static const char prefix[] = "<tool_call>\n<function";
    if (len < sizeof("<tool_call>")-1 || len >= sizeof(prefix)-1 ||
        memcmp(raw, prefix, len) || !q36_engine_is_qwen4(e)) return -1;
    q36_tokens t = {0};
    q36_tokenize_text(e, prefix + len, &t);
    int token = t.len ? t.v[0] : -1;
    q36_tokens_free(&t);
    return token;
}

/* Tool bodies are not HTML. Escape only their own closing delimiter and
 * spellings that would otherwise collide with that escape. */
static inline bool q36_tool_text_escaped_close(const char *s, const char *end) {
    if (*s != '&') return false;
    s++;
    while (!strncmp(s, "amp;", 4)) s += 4;
    return !strncmp(s, "lt;", 3) && !strncmp(s + 3, end + 1, strlen(end + 1));
}

static inline bool q36_tool_text_needs_escape(const char *s, const char *end) {
    return !strncmp(s, end, strlen(end)) || q36_tool_text_escaped_close(s, end);
}

static inline void q36_tool_text_unescape(char *s, const char *end) {
    char *out = s;
    while (*s) {
        if (q36_tool_text_escaped_close(s, end)) {
            if (!strncmp(s, "&amp;", 5)) {
                *out++ = '&';
                s += 5;
            } else {
                *out++ = '<';
                s += 4;
            }
        } else {
            *out++ = *s++;
        }
    }
    *out = '\0';
}

/* A streaming fragment must not split an escape that could become a closing
 * delimiter. Ordinary entities pass through unchanged. */
static inline bool q36_tool_text_partial_escape(const char *s, size_t n,
                                                const char *end) {
    if (!n || *s != '&') return false;
    s++;
    n--;
    while (n >= 4 && !memcmp(s, "amp;", 4)) {
        s += 4;
        n -= 4;
    }
    if (n < 4 && !memcmp(s, "amp;", n)) return true;
    if (n < 3) return !memcmp(s, "lt;", n);
    if (memcmp(s, "lt;", 3)) return false;
    s += 3;
    n -= 3;
    size_t tail = strlen(end + 1);
    return n < tail && !memcmp(s, end + 1, n);
}

#endif
