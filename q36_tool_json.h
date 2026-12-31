#ifndef Q36_TOOL_JSON_H
#define Q36_TOOL_JSON_H

/* Shared frontend JSON reader and tool framing. The including frontend
 * supplies its checked allocation helpers. */

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} buf;

static inline void buf_reserve(buf *b, size_t add) {
    if (add > SIZE_MAX - b->len - 1) abort();
    size_t need = b->len + add + 1;
    if (need <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) {
            cap = need;
            break;
        }
        cap *= 2;
    }
    b->ptr = xrealloc(b->ptr, cap);
    b->cap = cap;
}

static inline void buf_append(buf *b, const void *p, size_t n) {
    buf_reserve(b, n);
    memcpy(b->ptr + b->len, p, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static inline void buf_putc(buf *b, char c) {
    buf_append(b, &c, 1);
}

static inline void buf_puts(buf *b, const char *s) {
    buf_append(b, s, strlen(s));
}

static inline void buf_printf(buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) abort();
    buf_reserve(b, (size_t)n);
    vsnprintf(b->ptr + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

static inline char *buf_take(buf *b) {
    if (!b->ptr) return xstrdup("");
    char *p = b->ptr;
    memset(b, 0, sizeof(*b));
    return p;
}

static inline void buf_free(buf *b) {
    free(b->ptr);
    memset(b, 0, sizeof(*b));
}

static inline void json_ws(const char **p) {
    while (**p && isspace((unsigned char)**p)) (*p)++;
}

static inline bool json_lit(const char **p, const char *lit) {
    size_t n = strlen(lit);
    if (strncmp(*p, lit, n) != 0) return false;
    *p += n;
    return true;
}

static inline int json_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
    return -1;
}

static inline void utf8_put(buf *b, uint32_t cp) {
    if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) cp = 0xfffd;
    if (cp <= 0x7f) {
        buf_putc(b, (char)cp);
    } else if (cp <= 0x7ff) {
        buf_putc(b, (char)(0xc0 | (cp >> 6)));
        buf_putc(b, (char)(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        buf_putc(b, (char)(0xe0 | (cp >> 12)));
        buf_putc(b, (char)(0x80 | ((cp >> 6) & 0x3f)));
        buf_putc(b, (char)(0x80 | (cp & 0x3f)));
    } else {
        buf_putc(b, (char)(0xf0 | (cp >> 18)));
        buf_putc(b, (char)(0x80 | ((cp >> 12) & 0x3f)));
        buf_putc(b, (char)(0x80 | ((cp >> 6) & 0x3f)));
        buf_putc(b, (char)(0x80 | (cp & 0x3f)));
    }
}

static inline bool json_u16(const char **p, uint32_t *out) {
    if ((*p)[0] != '\\' || (*p)[1] != 'u') return false;
    uint32_t cp = 0;
    for (int i = 0; i < 4; i++) {
        int h = json_hex((*p)[2 + i]);
        if (h < 0) return false;
        cp = (cp << 4) | (uint32_t)h;
    }
    *p += 6;
    *out = cp;
    return true;
}

/* Wait for a full escape, including a possible UTF-16 surrogate pair. */
static inline size_t json_escape_length(const char *p, size_t len) {
    if (len < 2) return 0;
    if (p[1] != 'u') return 2;
    if (len < 6) return 0;
    const char *next = p;
    uint32_t hi, lo;
    if (!json_u16(&next, &hi) || hi < 0xd800 || hi > 0xdbff) return 6;
    if (len == 6 || (next[0] == '\\' && len == 7)) return 0;
    if (next[0] != '\\' || next[1] != 'u') return 6;
    if (len < 12) return 0;
    return json_u16(&next, &lo) && lo >= 0xdc00 && lo <= 0xdfff ? 12 : 6;
}

static inline bool json_string(const char **p, char **out) {
    *out = NULL;
    json_ws(p);
    if (**p != '"') return false;
    (*p)++;
    buf b = {0};
    while (**p && **p != '"') {
        unsigned char c = (unsigned char)*(*p)++;
        if (c != '\\') {
            buf_putc(&b, (char)c);
            continue;
        }
        c = (unsigned char)*(*p)++;
        switch (c) {
        case '"': buf_putc(&b, '"'); break;
        case '\\': buf_putc(&b, '\\'); break;
        case '/': buf_putc(&b, '/'); break;
        case 'b': buf_putc(&b, '\b'); break;
        case 'f': buf_putc(&b, '\f'); break;
        case 'n': buf_putc(&b, '\n'); break;
        case 'r': buf_putc(&b, '\r'); break;
        case 't': buf_putc(&b, '\t'); break;
        case 'u': {
            *p -= 2;
            uint32_t cp = 0, lo = 0;
            if (!json_u16(p, &cp)) goto fail;
            if (cp >= 0xd800 && cp <= 0xdbff) {
                const char *low_start = *p;
                if (json_u16(p, &lo) && lo >= 0xdc00 && lo <= 0xdfff) {
                    cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
                } else {
                    *p = low_start;
                    cp = 0xfffd;
                }
            }
            utf8_put(&b, cp);
            break;
        }
        default:
            goto fail;
        }
    }
    if (**p != '"') goto fail;
    (*p)++;
    *out = buf_take(&b);
    return true;
fail:
    buf_free(&b);
    return false;
}

static inline size_t json_decode_escape(const char *p, size_t len, char **value) {
    size_t n = json_escape_length(p, len);
    if (!n) return 0;
    char quoted[15] = {'"'};
    memcpy(quoted + 1, p, n);
    quoted[n+1] = '"';
    const char *part = quoted;
    return json_string(&part, value) ? n : 0;
}

static inline bool json_number(const char **p, double *out) {
    json_ws(p);
    char *end = NULL;
    double v = strtod(*p, &end);
    if (end == *p || !isfinite(v)) return false;
    *p = end;
    *out = v;
    return true;
}

/* The request parser only understands the API fields we use and skips the
 * rest.  Skipping is recursive because JSON values nest, so keep an explicit
 * ceiling: without it, a useless ignored field like {"x":[[[...]]]} can spend
 * the whole C stack before the request is rejected. */
#define JSON_MAX_NESTING 256

static inline bool json_skip_value_depth(const char **p, int depth);

static inline bool json_skip_array_depth(const char **p, int depth) {
    if (depth >= JSON_MAX_NESTING) return false;
    json_ws(p);
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    if (**p == ']') {
        (*p)++;
        return true;
    }
    for (;;) {
        if (!json_skip_value_depth(p, depth + 1)) return false;
        json_ws(p);
        if (**p == ']') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static inline bool json_skip_object_depth(const char **p, int depth) {
    if (depth >= JSON_MAX_NESTING) return false;
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    if (**p == '}') {
        (*p)++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        free(key);
        json_ws(p);
        if (**p != ':') return false;
        (*p)++;
        if (!json_skip_value_depth(p, depth + 1)) return false;
        json_ws(p);
        if (**p == '}') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static inline bool json_skip_value_depth(const char **p, int depth) {
    json_ws(p);
    if (**p == '"') {
        char *s = NULL;
        bool ok = json_string(p, &s);
        free(s);
        return ok;
    }
    if (**p == '{') return json_skip_object_depth(p, depth);
    if (**p == '[') return json_skip_array_depth(p, depth);
    if (json_lit(p, "true") || json_lit(p, "false") || json_lit(p, "null")) return true;
    double v = 0.0;
    return json_number(p, &v);
}

static inline bool json_skip_value(const char **p) {
    return json_skip_value_depth(p, 0);
}

static inline bool json_raw_value(const char **p, char **out) {
    json_ws(p);
    const char *start = *p;
    if (!json_skip_value(p)) return false;
    size_t n = (size_t)(*p - start);
    char *s = xmalloc(n + 1);
    memcpy(s, start, n);
    s[n] = '\0';
    *out = s;
    return true;
}

static inline char *json_minify_raw_value(const char *json) {
    const char *p = json ? json : "null";
    json_ws(&p);
    const char *start = p;
    if (!json_skip_value(&p)) return xstrdup(json ? json : "null");
    const char *end = p;

    buf b = {0};
    bool in_string = false;
    bool escape = false;
    for (const char *s = start; s < end; s++) {
        unsigned char c = (unsigned char)*s;
        if (in_string) {
            buf_putc(&b, (char)c);
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
            buf_putc(&b, (char)c);
        } else if (!isspace(c)) {
            buf_putc(&b, (char)c);
        }
    }
    return buf_take(&b);
}

static inline bool json_raw_value_is_complete(const char *json) {
    const char *p = json ? json : "";
    json_ws(&p);
    if (!json_skip_value(&p)) return false;
    json_ws(&p);
    return *p == '\0';
}

typedef struct {
    char *key;
    char *value;
    bool is_string;
    bool used;
} json_arg;

typedef struct {
    json_arg *v;
    int len;
    int cap;
} json_args;

static inline void json_args_free(json_args *args) {
    for (int i = 0; i < args->len; i++) {
        free(args->v[i].key);
        free(args->v[i].value);
    }
    free(args->v);
    memset(args, 0, sizeof(*args));
}

static inline void json_args_push(json_args *args, json_arg arg) {
    if (args->len == args->cap) {
        args->cap = args->cap ? args->cap * 2 : 8;
        args->v = xrealloc(args->v, (size_t)args->cap * sizeof(args->v[0]));
    }
    args->v[args->len++] = arg;
}

static inline int json_args_find_unused(json_args *args, const char *key) {
    if (!key) return -1;
    for (int i = 0; i < args->len; i++) {
        if (!args->v[i].used && args->v[i].key && !strcmp(args->v[i].key, key)) return i;
    }
    return -1;
}

static inline bool json_args_parse(const char *json, json_args *args) {
    const char *p = json ? json : "";
    json_ws(&p);
    if (*p != '{') return false;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        bool is_string = false;
        char *key = NULL;
        char *value = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') goto bad;
        p++;
        json_ws(&p);
        if (*p == '"') {
            is_string = true;
            if (!json_string(&p, &value)) goto bad;
        } else {
            char *raw = NULL;
            if (!json_raw_value(&p, &raw)) goto bad;
            value = json_minify_raw_value(raw);
            free(raw);
        }

        json_arg arg = {.key = key, .value = value, .is_string = is_string};
        json_args_push(args, arg);
        key = value = NULL;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
        continue;
bad:
        free(key);
        free(value);
        json_args_free(args);
        return false;
    }
    if (*p != '}') {
        json_args_free(args);
        return false;
    }
    return true;
}

static inline void json_escape(buf *b, const char *s) {
    buf_putc(b, '"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            buf_putc(b, '\\');
            buf_putc(b, (char)c);
        } else if (c == '\n') {
            buf_puts(b, "\\n");
        } else if (c == '\r') {
            buf_puts(b, "\\r");
        } else if (c == '\t') {
            buf_puts(b, "\\t");
        } else if (c < 0x20) {
            buf_printf(b, "\\u%04x", (unsigned)c);
        } else {
            buf_putc(b, (char)c);
        }
    }
    buf_putc(b, '"');
}

static inline void append_qwen_parameter(buf *b, const json_arg *arg) {
    buf_puts(b, "<parameter=");
    buf_puts(b, arg->key ? arg->key : "");
    buf_puts(b, ">\n");
    for (const char *p = arg->value ? arg->value : ""; *p; p++) {
        if (q36_tool_text_needs_escape(p, "</parameter>"))
            buf_puts(b, *p == '<' ? "&lt;" : "&amp;");
        else buf_putc(b, *p);
    }
    buf_puts(b, "\n</parameter>\n");
}

/* The agent and HTTP APIs consume the same tool events. Translate only a
 * completed native invocation, keeping the sampled tokens intact for replay. */
static inline char *native_call_xml(const char *header,const char *json) {
    json_args args={0};
    buf out={0};
    if (!header || !*header || strpbrk(header,"<>= \t\r\n") ||
        !json_raw_value_is_complete(json) || !json_args_parse(json,&args)) goto done;
    for (int i=0;i<args.len;i++)
        if (!*args.v[i].key || strpbrk(args.v[i].key,"<>= \t\r\n")) goto done;
    buf_printf(&out,"<tool_call>\n<function=%s>\n",header);
    for (int i=0;i<args.len;i++) append_qwen_parameter(&out,&args.v[i]);
    buf_puts(&out,"</function>\n</tool_call>");
done:
    json_args_free(&args);
    return out.ptr;
}

static inline char *inkling_call_xml(const char *header, const char *json) {
    json_args call={0};
    char *result=NULL;
    if (!header || !json_raw_value_is_complete(json) || !json_args_parse(json,&call)) goto done;
    int name=json_args_find_unused(&call,"name"), params=json_args_find_unused(&call,"args");
    if (name>=0 && params>=0 && call.len==2 && call.v[name].is_string &&
        !strcmp(header,call.v[name].value) && !call.v[params].is_string)
        result=native_call_xml(header,call.v[params].value);
done:
    json_args_free(&call);
    return result;
}

/* Read the existing function definitions from either frontend. */
static inline buf native_tool_list(const char *schemas,bool muse) {
    buf list = {0};
    const char *p = schemas ? schemas : "";
    json_ws(&p);
    while (*p == '{') {
        char *raw = NULL;
        json_args args = {0};
        if (!json_raw_value(&p, &raw)) break;
        json_args_parse(raw, &args);
        free(raw);
        int fn = json_args_find_unused(&args, "function");
        if (fn >= 0) {
            raw = xstrdup(args.v[fn].value);
            json_args_free(&args);
            json_args_parse(raw, &args);
            free(raw);
        }
        int name = json_args_find_unused(&args, "name");
        int desc = json_args_find_unused(&args, "description");
        int params = json_args_find_unused(&args, "parameters");
        if (name >= 0 && args.v[name].is_string) {
            if (list.len) buf_putc(&list, muse ? '\n' : ',');
            buf_puts(&list, "{\"description\":");
            json_escape(&list, desc >= 0 ? args.v[desc].value : "");
            buf_puts(&list, ",\"name\":");
            json_escape(&list, args.v[name].value);
            buf_puts(&list, ",\"parameters\":");
            buf_puts(&list, params >= 0 ? args.v[params].value : "{}");
            buf_puts(&list, muse ? "}" : ",\"type\":\"function\"}");
        }
        json_args_free(&args);
        json_ws(&p);
    }
    return list;
}

/* The server supplies a sequence of function schemas. The agent already
 * wraps each schema in the OpenAI function object used by Tekken. */
static inline buf function_tool_list(const char *schemas) {
    const char *p=schemas ? schemas : "";
    buf list={0};
    json_ws(&p);
    while (*p=='{') {
        char *raw=NULL;
        if (!json_raw_value(&p,&raw)) break;
        json_args args={0};
        json_args_parse(raw,&args);
        if (list.len) buf_puts(&list,", ");
        if (json_args_find_unused(&args,"function")>=0) buf_puts(&list,raw);
        else buf_printf(&list,"{\"type\": \"function\", \"function\": %s}",raw);
        json_args_free(&args);
        free(raw);
        json_ws(&p);
    }
    return list;
}

static inline void nano_append_tools(q36_engine *e,q36_tokens *tokens,const char *schemas) {
    buf list=function_tool_list(schemas);
    if (list.len) {
        q36_tokenize_rendered_chat(e,"[AVAILABLE_TOOLS][",tokens);
        q36_tokenize_text(e,list.ptr,tokens);
        q36_tokenize_rendered_chat(e,"][/AVAILABLE_TOOLS]",tokens);
    }
    buf_free(&list);
}

static inline void inkling_append_tools(q36_engine *e, q36_tokens *tokens, const char *schemas) {
    buf list=native_tool_list(schemas,false);
    if (list.len) {
        q36_tokenize_rendered_chat(e, "<|message_system|>tool_declare<|content_xml|>[", tokens);
        q36_tokenize_text(e, list.ptr, tokens);
        q36_tokenize_rendered_chat(e, "]<|end_message|>", tokens);
    }
    buf_free(&list);
}

static inline void inkling_append_tool_header(q36_engine *e, q36_tokens *tokens, const char *name) {
    q36_tokenize_rendered_chat(e, "<|message_tool|>", tokens);
    q36_tokenize_text(e, name, tokens);
}

static inline void inkling_append_result(q36_engine *e, q36_tokens *tokens,
                                         const char *name, const char *content) {
    inkling_append_tool_header(e, tokens, name);
    q36_tokenize_rendered_chat(e, "<|content_text|>", tokens);
    q36_tokenize_text(e, content, tokens);
    q36_tokenize_rendered_chat(e, "<|end_message|>", tokens);
}

typedef struct native_tool_stream {
    buf header, body;
    bool in_header, in_body;
    q36_chat_stream chat;
    size_t literal;
} native_tool_stream;

static inline void native_tool_reset(native_tool_stream *s) {
    buf_free(&s->header);
    buf_free(&s->body);
    s->in_header = s->in_body = false;
}

static inline bool tool_mtp_boundary_text(const char *text, size_t len) {
    return memchr(text, '<', len) || memchr(text, '>', len);
}

/* Either end of a split tag can change sampling. Nano also has bracketed
 * controls and can finish a call on the last byte of a JSON object. */
static inline bool tool_mtp_boundary(void *arg, int token) {
    q36_engine *e = arg;
    bool nano = q36_engine_is_nemochonk(e);
    if (token == q36_token_eos(e)) return true;
    if (nano && (token == q36_token_think_start(e) || token == q36_token_think_end(e))) return true;
    size_t n;
    char *s = q36_token_text(e, token, &n);
    bool stop = tool_mtp_boundary_text(s, n) ||
                (nano && (memchr(s, '}', n) || memchr(s, ']', n)));
    free(s);
    return stop;
}

/* Tekken has no closing tool marker. A complete argument object ends
 * the call, including when a string value contains a closing brace. */
static inline char *nano_tool_piece(native_tool_stream *s,q36_engine *e,int token,
                                    bool show,size_t *len) {
    char *piece=q36_chat_stream_text(e,token,show,&s->chat,len);
    char *call=NULL;
    if (!s->chat.thinking && !s->in_body && !strcmp(piece,"[TOOL_CALLS]")) {
        native_tool_reset(s);
        s->in_header=true;
    } else if (s->in_header && !strcmp(piece,"[ARGS]")) {
        s->in_header=false;
        s->in_body=true;
    } else if (s->in_header) {
        buf_append(&s->header,piece,*len);
    } else if (s->in_body) {
        buf_append(&s->body,piece,*len);
        if (strchr(piece,'}') && json_raw_value_is_complete(s->body.ptr)) {
            call=native_call_xml(s->header.ptr,s->body.ptr);
            native_tool_reset(s);
            if (!call) call=xstrdup("<tool_call>\n</tool_call>");
        }
    } else return piece;
    free(piece);
    if (!call) call=xstrdup("");
    *len=strlen(call);
    return call;
}

static inline char *inkling_tool_piece(native_tool_stream *s, q36_engine *e, int token,
                                       bool show_thinking, size_t *len) {
    char *raw = q36_token_text(e, token, len);
    char *call = NULL;
    if (!strcmp(raw, "<|message_model|>")) {
        native_tool_reset(s);
        s->in_header = !s->chat.thinking;
    } else if (s->in_header && !strcmp(raw, "<|content_invoke_tool_json|>")) {
        s->in_header = false;
        s->in_body = true;
    } else if (!strcmp(raw, "<|end_message|>") && s->in_body) {
        call = inkling_call_xml(s->header.ptr, s->body.ptr);
        native_tool_reset(s);
        /* A malformed call goes through the existing tool-error path. */
        if (!call) call = xstrdup("<tool_call>\n</tool_call>");
    } else if (s->in_header && strncmp(raw, "<|", 2)) {
        buf_append(&s->header, raw, *len);
    } else if (s->in_body) {
        buf_append(&s->body, raw, *len);
    } else {
        s->in_header = false;
        free(raw);
        return q36_chat_token_text(e, token, show_thinking, &s->chat.thinking, len);
    }
    free(raw);
    if (!call) call = xstrdup("");
    *len = strlen(call);
    return call;
}

/* Muse emits one ATEM invocation per addressed message. Only a complete
 * invocation matching the recipient can enter the shared tool parser. */
static inline bool muse_tool_name(const char *s) {
    return s && *s && !strpbrk(s,"<>\"'&= \t\r\n");
}

static inline bool muse_tag(const char **p,const char *tag) {
    json_ws(p);
    size_t n=strlen(tag);
    if (strncmp(*p,tag,n)) return false;
    *p+=n;
    return true;
}

static inline char *muse_attr(const char **p,const char *tag) {
    if (!muse_tag(p,tag)) return NULL;
    const char *end=strstr(*p,"\">");
    if (!end) return NULL;
    size_t n=end-*p;
    char *s=xmalloc(n+1);
    memcpy(s,*p,n);
    s[n]=0;
    *p=end+2;
    if (muse_tool_name(s)) return s;
    free(s);
    return NULL;
}

static inline char *muse_call_xml(const char *recipient,const char *p) {
    if (!p || !recipient || !muse_tag(&p,"<atem:function_calls>")) return NULL;
    char *fn=muse_attr(&p,"<atem:invoke name=\"");
    buf out={0};
    json_args args={0};
    if (!fn || (strcmp(recipient,fn) && strcmp(recipient,"tool"))) goto done;
    while (!muse_tag(&p,"</atem:invoke>")) {
        char *key=muse_attr(&p,"<atem:parameter name=\"");
        const char *end=strstr(p,"</atem:parameter>");
        if (!key || !end || json_args_find_unused(&args,key)>=0) {
            free(key);
            goto done;
        }
        size_t n=end-p;
        char *value=xmalloc(n+1);
        memcpy(value,p,n);
        value[n]=0;
        json_args_push(&args,(json_arg){.key=key,.value=value});
        p=end+strlen("</atem:parameter>");
    }
    if (!muse_tag(&p,"</atem:function_calls>")) goto done;
    json_ws(&p);
    if (*p) goto done;
    buf_printf(&out,"<tool_call>\n<function=%s>\n",fn);
    for (int i=0;i<args.len;i++) append_qwen_parameter(&out,&args.v[i]);
    buf_puts(&out,"</function>\n</tool_call>");
done:
    json_args_free(&args);
    free(fn);
    return out.ptr;
}

/* A quoted example in an ordinary message must never turn into a call.
 * The shared parser sees a byte stream, so the tag may span several tokens. */
static inline char *muse_literal(native_tool_stream *s,char *piece,size_t *len) {
    const char tag[]="<tool_call>";
    buf out={0};
    size_t from=0;
    for (size_t i=0;i<*len;i++) {
        if (piece[i]=='<') s->literal=0;
        if (piece[i]!=tag[s->literal]) s->literal=0;
        else if (++s->literal==sizeof(tag)-1) {
            buf_append(&out,piece+from,i-from);
            buf_puts(&out,"&gt;");
            from=i+1;
            s->literal=0;
        }
    }
    if (!from) return piece;
    buf_append(&out,piece+from,*len-from);
    free(piece);
    *len=out.len;
    return out.ptr;
}

static inline char *muse_tool_piece(native_tool_stream *s,q36_engine *e,int token,
                                    bool show,size_t *len) {
    char *raw=q36_token_text(e,token,len);
    if (q36_muse_message_boundary(e,token)) {
        native_tool_reset(s);
    } else if (!s->chat.body) {
        if (!strcmp(raw,"<|message|>")) {
            const char *header=s->header.ptr ? s->header.ptr : "";
            if (!strncmp(header,"assistant",9)) header+=9;
            const char *name=!strncmp(header," to=",4) ? header+4 : "";
            s->in_body=muse_tool_name(name) && strcmp(name,"self") &&
                       strcmp(name,"user") && strcmp(name,"commentary");
        } else buf_append(&s->header,raw,*len);
    } else if (s->in_body) {
        const char *end="</atem:function_calls>";
        size_t start=s->body.len>strlen(end) ? s->body.len-strlen(end) : 0;
        buf_append(&s->body,raw,*len);
        free(raw);
        char *call=NULL;
        if (s->body.len && strstr(s->body.ptr+start,end)) {
            call=muse_call_xml(strstr(s->header.ptr," to=")+4,s->body.ptr);
            if (!call) call=xstrdup("<tool_call>\n</tool_call>");
            native_tool_reset(s);
        }
        *len=call ? strlen(call) : 0;
        return call ? call : xstrdup("");
    }
    free(raw);
    char *piece=q36_chat_stream_text(e,token,show,&s->chat,len);
    return muse_literal(s,piece,len);
}

static inline void muse_tool_prompt(buf *out,const char *schemas) {
    buf_puts(out,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n// Function schemas\n");
    buf_puts(out,schemas);
    buf_puts(out,"\n\nInvoke the function directly as the recipient, for example:\n"
        "to=example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\nYou can only invoke one tool call in a single message.");
}

static inline void muse_result_begin(q36_engine *e,q36_tokens *t,const char *name) {
    if (!muse_tool_name(name)) name="tool";
    q36_tokenize_rendered_chat(e,"<|start|>tool ",t);
    q36_tokenize_text(e,name,t);
    q36_tokenize_rendered_chat(e,"<|message|><tool_output name=\"",t);
    q36_tokenize_text(e,name,t);
    q36_tokenize_text(e,"\">\n",t);
}

static inline void muse_result_end(q36_engine *e,q36_tokens *t) {
    q36_tokenize_rendered_chat(e,"\n</tool_output><|eot|>",t);
}
#endif
