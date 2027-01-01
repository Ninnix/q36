/* Layer pipelines follow DwarfStar's coordinator/worker model and CLI.
 * Prefix and suffix stages retain independent KV state. The coordinator
 * projects the final hidden row, avoiding vocabulary-sized return packets.
 * Prefill sends a bounded window of chunks: stage A can compute the next
 * chunk while stage B consumes the previous one. MTP verification pipelines
 * candidate tokens in the same way; plain decode is serial. */
#include "q36_distributed.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define DIST_MAGIC UINT32_C(0x51333644)
#define DIST_VERSION 4u
#define DIST_MAX_FRAME (64u * 1024u * 1024u)
#define DIST_HELLO 1u
#define DIST_ERROR 2u
#define DIST_TRANSPORT_ERROR 2
#define DIST_CREATE 3u
#define DIST_WORK 4u
#define DIST_RESULT 5u
#define DIST_FREE 6u
#define DIST_COMMIT 7u
#define DIST_DRAFT 8u
#define DIST_BANK 9u
#define DIST_SAVE_PROMPT 10u
#define DIST_RESTORE_PROMPT 11u
#define DIST_SAVE_STATE 12u
#define DIST_LOAD_STATE 13u
#define DIST_STATE_INFO 14u
#define DIST_RESET 1u
#define DIST_LOGITS 2u
#define DIST_ROWS 4u
#define DIST_SPEC 8u
#define DIST_BEGIN 16u
#define DIST_VISION 32u
#define DIST_HELLO_VISION 4u
#define DIST_HELLO_LOOKUP 8u
#define DIST_HELLO_STEERING 16u
#define DIST_HELLO_PROMPT 32u
#define DIST_HELLO_STATE 64u
#define DIST_VISION_BYTES 16u

struct q36_dist_engine {
    q36_engine *engine;
    q36_dist_options opt;
    q36_dist_model_info info, peer;
    pthread_mutex_t mutex;
    int listener, fd;
    uint32_t next_id, generation;
};

struct q36_dist_session {
    q36_dist_engine *engine;
    uint32_t id, generation, ctx;
    float scales[2];
    q36_vision_span *images;
    size_t image_count;
    int32_t rope_delta;
};

typedef struct dist_worker_session {
    uint32_t id, ctx, spec_pos;
    bool spec;
    q36_session *session;
    struct dist_worker_session *next;
} dist_worker_session;

/* HC models exchange the complete residual stream between trunk slices. */
static uint32_t dist_hidden_width(const q36_dist_model_info *info) {
    return info->n_hidden ? info->n_hidden : info->n_embd;
}

static uint32_t dist_result_width(const q36_dist_model_info *info) {
    /* The Qwen4 predictor needs the raw residual before the output mixer. */
    return info->mtp && !info->mtp_worker && !info->nano ? dist_hidden_width(info) : info->n_embd;
}

static int dist_error(char *err, size_t len, const char *fmt, ...) {
    if (err && len) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, len, fmt, ap);
        va_end(ap);
    }
    return 1;
}

static double dist_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Bound every stalled transfer, and let the frontend cancel a waiting route.
 * SIGPIPE is suppressed per socket/send, never by changing process handlers. */
static int dist_transfer(int fd, struct iovec *iov, unsigned count, bool write,
                         q36_session *owner) {
    double deadline = dist_now() + 120;
    int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
    if (write) flags |= MSG_NOSIGNAL;
#endif
    while (count) {
        if (owner && q36_session_distributed_cancelled(owner)) {
            errno = ECANCELED;
            return 1;
        }
        struct msghdr msg = {.msg_iov=iov, .msg_iovlen=count};
        ssize_t n = write ? sendmsg(fd, &msg, flags) : recvmsg(fd, &msg, flags);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd p = {fd, write ? POLLOUT : POLLIN, 0};
            int ready = poll(&p, 1, 100);
            if (ready < 0 && errno != EINTR) return 1;
            if (ready > 0 || dist_now() < deadline) continue;
            errno = ETIMEDOUT;
            return 1;
        }
        if (n <= 0) {
            if (!n) errno = ECONNRESET;
            return 1;
        }
        while (count && (size_t)n >= iov->iov_len) {
            n -= iov->iov_len;
            iov++;
            count--;
        }
        if (n) {
            iov->iov_base = (uint8_t *)iov->iov_base + n;
            iov->iov_len -= n;
        }
        deadline = dist_now() + 120;
    }
    return 0;
}

static int dist_io(int fd, void *buffer, size_t len, bool write, q36_session *owner) {
    struct iovec iov = {buffer, len};
    return len && dist_transfer(fd, &iov, 1, write, owner);
}

static void dist_socket_options(int fd) {
    /* Agent shell tools must not keep the route or listener alive after exit. */
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

static int dist_endpoint(const char *host, int port, bool listen_socket) {
    char service[16];
    struct addrinfo hints = {0}, *list = NULL;
    snprintf(service, sizeof(service), "%d", port);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = listen_socket ? AI_PASSIVE : 0;
    if (getaddrinfo(host, service, &hints, &list)) return -1;
    int fd = -1;
    for (struct addrinfo *a = list; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        dist_socket_options(fd);
        if (listen_socket) {
            int one = 1;
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            if (!bind(fd, a->ai_addr, a->ai_addrlen) && !listen(fd, 8)) break;
        } else {
            /* Keep a coordinator dialing an unreachable worker cancellable. */
            struct timeval timeout = {1, 0};
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            if (!connect(fd, a->ai_addr, a->ai_addrlen)) break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(list);
    return fd;
}

/* All words, including float bit patterns, use network byte order. */
static void dist_put(uint8_t *p, uint32_t value) {
    value = htonl(value);
    memcpy(p, &value, 4);
}

static uint32_t dist_get(const uint8_t *p) {
    uint32_t value;
    memcpy(&value, p, 4);
    return ntohl(value);
}

static void dist_put_float(uint8_t *p, float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    dist_put(p, bits);
}

static float dist_get_float(const uint8_t *p) {
    uint32_t bits = dist_get(p);
    float value;
    memcpy(&value, &bits, 4);
    return value;
}

static int dist_send(int fd, uint32_t type, void *data, uint32_t bytes,
                     q36_session *owner) {
    uint32_t h[3] = {htonl(DIST_MAGIC), htonl(type), htonl(bytes)};
    /* TCP_NODELAY would otherwise send a separate 12-byte packet for
     * every activation and every reply. Keep the payload in place. */
    struct iovec iov[] = {{h, sizeof(h)}, {data, bytes}};
    return dist_transfer(fd, iov, bytes ? 2 : 1, true, owner);
}

static int dist_recv(int fd, uint32_t *type, uint8_t **data, uint32_t *bytes,
                     q36_session *owner, char *err, size_t errlen) {
    uint32_t h[3];
    *data = NULL;
    if (dist_io(fd, h, sizeof(h), false, owner)) {
        dist_error(err, errlen, "pipeline receive: %s", strerror(errno));
        return DIST_TRANSPORT_ERROR;
    }
    *type = ntohl(h[1]);
    *bytes = ntohl(h[2]);
    if (ntohl(h[0]) != DIST_MAGIC || *bytes > DIST_MAX_FRAME)
        return dist_error(err, errlen, "invalid pipeline frame");
    *data = malloc((size_t)*bytes + 1u);
    if (!*data) return dist_error(err, errlen, "pipeline allocation failed");
    if (dist_io(fd, *data, *bytes, false, owner)) {
        free(*data);
        *data = NULL;
        dist_error(err, errlen, "pipeline payload: %s", strerror(errno));
        return DIST_TRANSPORT_ERROR;
    }
    (*data)[*bytes] = 0;
    if (*type == DIST_ERROR) {
        dist_error(err, errlen, "worker: %.*s", (int)(*bytes > 255 ? 255 : *bytes), *data);
        free(*data);
        *data = NULL;
        return 1;
    }
    return 0;
}

static void dist_disconnect(q36_dist_engine *d) {
    if (d->fd >= 0) close(d->fd);
    d->fd = -1;
}

/* Banks belong to the route. Only the two session scales travel with
 * each batch, so changing a fade doesn't add a round trip. */
static int dist_bank(q36_dist_engine *d, int fd, q36_session *owner,
                     char *err, size_t errlen) {
    uint64_t count = (uint64_t)d->info.n_layers * d->info.n_embd;
    if (!count || count > DIST_MAX_FRAME / 4)
        return dist_error(err, errlen, "invalid steering dimensions");
    uint32_t size = count * 4;
    uint8_t *data;
    if (d->opt.role == Q36_DISTRIBUTED_COORDINATOR) {
        data = malloc(size);
        if (!data) return dist_error(err, errlen, "steering allocation failed");
        for (uint32_t j = 0; j < count; j++) dist_put_float(data + 4*j, d->info.directions[j]);
        int rc = dist_send(fd, DIST_BANK, data, size, owner);
        free(data);
        return rc ? dist_error(err, errlen, "pipeline steering send failed") : 0;
    }
    uint32_t type, bytes;
    int rc = dist_recv(fd, &type, &data, &bytes, NULL, err, errlen);
    if (rc) return rc;
    if (type != DIST_BANK || bytes != size) {
        free(data);
        return dist_error(err, errlen, "invalid pipeline steering bank");
    }
    float *dirs = (float *)(void *)data;
    for (uint32_t j = 0; j < count; j++) dirs[j] = dist_get_float(data + 4*j);
    if (!q36_engine_set_steering_bank(d->engine, dirs))
        return dist_error(err, errlen, "cannot install pipeline steering bank");
    return 0;
}

static int dist_hello(q36_dist_engine *d, int fd, q36_session *owner,
                      char *err, size_t errlen) {
    q36_dist_model_info *i = &d->info;
    bool coordinator = d->opt.role == Q36_DISTRIBUTED_COORDINATOR;
    uint32_t words[] = {DIST_VERSION, i->n_layers, i->n_embd, i->n_vocab,
        i->layer_start, i->layer_end, i->context_size, i->prefill_cap,
        (uint32_t)(i->fingerprint >> 32), (uint32_t)i->fingerprint,
        i->speculation | (i->mtp_worker ? 2u : 0u), i->mtp, dist_hidden_width(i)};
    uint8_t hello[sizeof(words)];
    if (coordinator && i->vision) words[10] |= DIST_HELLO_VISION;
    if (coordinator && i->lookup) words[10] |= DIST_HELLO_LOOKUP;
    if (coordinator && i->steering) words[10] |= DIST_HELLO_STEERING;
    if (coordinator && i->qwen_state) words[10] |= DIST_HELLO_STATE;
    if (coordinator && i->prompt) words[10] |= DIST_HELLO_PROMPT;
    for (size_t k = 0; k < sizeof(words)/sizeof(*words); k++) dist_put(hello + 4*k, words[k]);
    if (coordinator && dist_send(fd, DIST_HELLO, hello, sizeof(hello), owner)) {
        dist_error(err, errlen, "pipeline hello: %s", strerror(errno));
        return DIST_TRANSPORT_ERROR;
    }
    /* A coordinator accepts the route on its first inference request. An idle
     * REPL may wait arbitrarily long before that request, so workers wait too. */
    if (!coordinator) {
        struct pollfd p = {fd, POLLIN, 0};
        int ready;
        do { ready = poll(&p, 1, -1); } while (ready < 0 && errno == EINTR);
        if (ready < 0) {
            dist_error(err, errlen, "pipeline hello poll: %s", strerror(errno));
            return DIST_TRANSPORT_ERROR;
        }
    }
    uint32_t type, bytes;
    uint8_t *data;
    int received = dist_recv(fd, &type, &data, &bytes, owner, err, errlen);
    if (received) return received;
    int rc = 1;
    if (type != DIST_HELLO || bytes != sizeof(hello)) {
        dist_error(err, errlen, "invalid pipeline hello");
        goto done;
    }
    uint32_t peer[13];
    for (int k = 0; k < 13; k++) peer[k] = dist_get(data + 4*k);
    if (!coordinator) {
        /* Workers advertise the extension only to coordinators that request it. */
        if (i->vision) words[10] |= peer[10] & DIST_HELLO_VISION;
        if (i->lookup) words[10] |= peer[10] & DIST_HELLO_LOOKUP;
        if (i->steering) words[10] |= peer[10] & DIST_HELLO_STEERING;
        if (i->qwen_state) words[10] |= peer[10] & DIST_HELLO_STATE;
        if (i->prompt) words[10] |= peer[10] & DIST_HELLO_PROMPT;
        dist_put(hello + 4*10, words[10]);
        if (dist_send(fd, DIST_HELLO, hello, sizeof(hello), NULL)) {
            dist_error(err, errlen, "pipeline hello: %s", strerror(errno));
            rc = DIST_TRANSPORT_ERROR;
            goto done;
        }
    }
    if (peer[0] != DIST_VERSION || peer[1] != i->n_layers || peer[2] != i->n_embd ||
        peer[3] != i->n_vocab || peer[8] != words[8] || peer[9] != words[9] ||
        !peer[6] || peer[6] > Q36_CONTEXT_ALLOC_MAX || !peer[7] || peer[7] > 8192 ||
        peer[10] > (3u | DIST_HELLO_VISION | DIST_HELLO_LOOKUP | DIST_HELLO_STEERING | DIST_HELLO_PROMPT | DIST_HELLO_STATE) ||
        peer[11] > 1u || peer[12] != words[12]) {
        dist_error(err, errlen, "pipeline model, protocol, context or batch mismatch");
        goto done;
    }
    if ((coordinator && (peer[4] != i->layer_end + 1u || peer[5] + 1u != i->n_layers)) ||
        (!coordinator && (peer[4] != 0 || peer[5] + 1u != i->layer_start))) {
        dist_error(err, errlen, "pipeline layer ranges have a gap or overlap");
        goto done;
    }
    if (i->mtp_worker != ((peer[10] & 2u) != 0)) {
        dist_error(err, errlen, "pipeline requires --mtp-worker on both stages");
        goto done;
    }
    if ((peer[10] ^ words[10]) & DIST_HELLO_STEERING) {
        dist_error(err, errlen, "pipeline steering requires an updated Qwen4 worker");
        goto done;
    }
    if ((coordinator && peer[11]) || ((i->mtp || peer[11]) && (!i->speculation || !(peer[10] & 1u)))) {
        dist_error(err, errlen, "pipeline MTP requires resident Vulkan on both stages and MTP enabled on the coordinator");
        goto done;
    }
    d->peer = (q36_dist_model_info){.n_layers=peer[1], .n_embd=peer[2],
        .n_vocab=peer[3], .layer_start=peer[4], .layer_end=peer[5],
        .context_size=peer[6], .prefill_cap=peer[7], .speculation=(peer[10]&1u)!=0,
        .mtp=peer[11], .mtp_worker=(peer[10]&2u)!=0, .n_hidden=peer[12],
        .steering=(peer[10]&DIST_HELLO_STEERING)!=0,
        .qwen_state=(peer[10]&DIST_HELLO_STATE)!=0,
        .prompt=(peer[10]&DIST_HELLO_PROMPT)!=0,
        .vision=(peer[10]&DIST_HELLO_VISION)!=0, .lookup=(peer[10]&DIST_HELLO_LOOKUP)!=0};
    rc = d->peer.steering ? dist_bank(d, fd, owner, err, errlen) : 0;
done:
    free(data);
    return rc;
}

/* TCP direction is independent of layer ownership. Either board may be
 * the only one reachable on the private link. */
static int dist_peer(q36_dist_engine *d) {
    const q36_dist_options *o = &d->opt;
    if (!o->listen_host) {
        int fd = o->worker_host ? dist_endpoint(o->worker_host, o->worker_port, false)
                                : dist_endpoint(o->coordinator_host, o->coordinator_port, false);
        if (fd < 0) {
            struct timespec t = o->worker_host ? (struct timespec){0, 100000000}
                                               : (struct timespec){1, 0};
            nanosleep(&t, NULL);
        }
        return fd;
    }
    int fd = accept(d->listener, NULL, NULL);
    if (fd >= 0) dist_socket_options(fd);
    return fd;
}

/* Queue a prefill frame while the other board computes. Nano MTP
 * also sends the normalized hidden rows in the reverse direction. */
static void dist_prefill_socket(int fd) {
    int bytes = 4 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bytes, sizeof(bytes));
}

static int dist_route(q36_dist_engine *d, q36_session *owner,
                      char *err, size_t errlen) {
    if (d->fd >= 0) return 0;
    fprintf(stderr, "q36: waiting for pipeline worker on %s:%d\n",
            d->opt.listen_host ? d->opt.listen_host : d->opt.worker_host,
            d->opt.listen_host ? d->opt.listen_port : d->opt.worker_port);
    for (;;) {
        if (q36_session_distributed_cancelled(owner))
            return dist_error(err, errlen, "interrupted waiting for pipeline worker");
        if (d->opt.listen_host) {
            struct pollfd p = {d->listener, POLLIN, 0};
            int n = poll(&p, 1, 100);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) return dist_error(err, errlen, "pipeline accept: %s", strerror(errno));
            if (!n) continue;
        }
        int fd = dist_peer(d);
        if (fd < 0) continue;
        dist_prefill_socket(fd);
        if (dist_hello(d, fd, owner, err, errlen)) { close(fd); return 1; }
        d->fd = fd;
        d->generation++;
        fprintf(stderr, "q36: pipeline ready: layers %u:%u -> %u:output, FP32 activations, coordinator output head\n",
                d->info.layer_start, d->info.layer_end, d->peer.layer_start);
        return 0;
    }
}

static int dist_result_rows(q36_dist_session *s, q36_session *owner, uint32_t pos,
        float *logits, float *hidden, uint32_t rows, char *err, size_t errlen) {
    uint32_t type, bytes;
    uint8_t *data;
    q36_dist_engine *d = s->engine;
    if (dist_recv(d->fd, &type, &data, &bytes, owner, err, errlen)) return 1;
    uint32_t width = s->image_count ? d->info.n_embd : dist_result_width(&d->info);
    uint64_t values = (uint64_t)rows * width;
    uint64_t expected = 8u + values * sizeof(float);
    int rc = 0;
    bool allocated = !hidden && rows;
    if (type != DIST_RESULT || bytes != expected || dist_get(data) != s->id ||
        dist_get(data + 4) != pos) rc = dist_error(err, errlen, "pipeline result is out of sequence");
    else if (rows) {
        if (allocated) hidden = malloc((size_t)values * sizeof(float));
        if (!hidden) rc = dist_error(err, errlen, "pipeline output allocation failed");
        else {
            for (uint64_t j = 0; j < values; j++)
                hidden[j] = dist_get_float(data + 8u + 4u*j);
            if (logits) rc = q36_session_project_logits(owner,
                hidden + (uint64_t)(rows - 1u) * width, logits, err, errlen);
        }
    }
    if (allocated) free(hidden);
    free(data);
    return rc;
}

static int dist_result(q36_dist_session *s, q36_session *owner, uint32_t pos,
        float *logits, char *err, size_t errlen) {
    return dist_result_rows(s, owner, pos, logits, NULL, logits ? 1u : 0u, err, errlen);
}

static int dist_session_ready(q36_dist_session *s, q36_session *owner,
                              char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    if (dist_route(d, owner, err, errlen)) return 1;
    if (s->image_count && !d->peer.vision)
        return dist_error(err, errlen, "pipeline vision requires an updated Vulkan worker");
    if (d->peer.steering) {
        s->scales[0] = q36_session_directional_steering_attn(owner);
        s->scales[1] = q36_session_directional_steering_ffn(owner);
    }
    if (s->generation == d->generation) return 0;
    if (s->ctx > d->peer.context_size)
        return dist_error(err, errlen, "worker --ctx is smaller than the coordinator session");
    uint8_t create[8];
    dist_put(create, s->id);
    dist_put(create + 4, s->ctx);
    if (dist_send(d->fd, DIST_CREATE, create, sizeof(create), owner) ||
        dist_result(s, owner, 0, NULL, err, errlen)) return 1;
    s->generation = d->generation;
    return 0;
}

bool q36_dist_nano_worker_mtp(const q36_dist_engine *d) {
    return d && d->opt.role==Q36_DISTRIBUTED_WORKER && d->info.nano && d->peer.mtp && d->peer.prompt;
}

bool q36_dist_enabled(const q36_dist_options *opt) {
    return opt && opt->role != Q36_DISTRIBUTED_NONE;
}

int q36_dist_engine_open(q36_dist_engine **out, q36_engine *engine,
        const q36_dist_options *opt, const q36_dist_model_info *info) {
    q36_dist_engine *d = calloc(1, sizeof(*d));
    if (!d) return 1;
    d->engine = engine;
    d->opt = *opt;
    d->info = *info;
    d->listener = d->fd = -1;
    d->next_id = 1;
    pthread_mutexattr_t attr;
    if (pthread_mutexattr_init(&attr)) { free(d); return 1; }
    int rc = pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    if (!rc) rc = pthread_mutex_init(&d->mutex, &attr);
    pthread_mutexattr_destroy(&attr);
    if (rc) { free(d); return 1; }
    if (opt->listen_host) {
        d->listener = dist_endpoint(opt->listen_host, opt->listen_port, true);
        if (d->listener < 0) {
            fprintf(stderr, "q36: cannot listen for pipeline peer at %s:%d\n", opt->listen_host, opt->listen_port);
            q36_dist_engine_close(d);
            return 1;
        }
    }
    *out = d;
    return 0;
}

void q36_dist_engine_close(q36_dist_engine *d) {
    if (!d) return;
    dist_disconnect(d);
    if (d->listener >= 0) close(d->listener);
    pthread_mutex_destroy(&d->mutex);
    free(d);
}

int q36_dist_session_create(q36_dist_session **out, q36_dist_engine *engine, int ctx) {
    q36_dist_session *s = calloc(1, sizeof(*s));
    if (!s) return 1;
    s->engine = engine;
    s->ctx = (uint32_t)ctx;
    pthread_mutex_lock(&engine->mutex);
    s->id = engine->next_id++;
    pthread_mutex_unlock(&engine->mutex);
    if (!s->id) { free(s); return 1; }
    *out = s;
    return 0;
}

void q36_dist_session_lock(q36_dist_session *s) { pthread_mutex_lock(&s->engine->mutex); }
void q36_dist_session_unlock(q36_dist_session *s) { pthread_mutex_unlock(&s->engine->mutex); }

/* Keep the tensors on their owning boards. A zero position in the reply
 * declines the checkpoint without disturbing other sessions on the route. */
bool q36_dist_session_prompt(q36_dist_session *s, q36_session *owner, uint32_t pos, bool restore) {
    q36_dist_engine *d = s->engine;
    uint8_t request[8], *data = NULL;
    uint32_t type, bytes;
    bool ok = false;
    pthread_mutex_lock(&d->mutex);
    if (!d->info.prompt || !d->peer.prompt || d->fd < 0 || s->generation != d->generation)
        goto done;
    dist_put(request, s->id);
    dist_put(request + 4, pos);
    if (dist_send(d->fd, restore ? DIST_RESTORE_PROMPT : DIST_SAVE_PROMPT,
                  request, sizeof(request), owner)) goto failed;
    bool local = q36_session_layer_slice_prompt(owner, pos, restore);
    if (dist_recv(d->fd, &type, &data, &bytes, owner, NULL, 0) ||
        type != DIST_RESULT || bytes != 8 || dist_get(data) != s->id ||
        (dist_get(data + 4) && dist_get(data + 4) != pos)) goto failed;
    ok = local && dist_get(data + 4) == pos;
    goto done;
failed:
    dist_disconnect(d);
done:
    free(data);
    pthread_mutex_unlock(&d->mutex);
    return ok;
}

uint64_t q36_dist_model_key(const q36_dist_session *s) {
    return s->engine->info.fingerprint;
}

/* A reconnect recreates empty worker sessions. A local token match is
 * reusable only while its other half belongs to the same connection. */
bool q36_dist_session_live(q36_dist_session *s) {
    q36_dist_engine *d=s->engine;
    pthread_mutex_lock(&d->mutex);
    bool live=d->fd>=0 && s->generation==d->generation;
    pthread_mutex_unlock(&d->mutex);
    return live;
}

static bool dist_has_state(q36_dist_engine *d) {
    return d->info.nano ? d->peer.prompt : d->info.qwen_state && d->peer.qwen_state;
}

bool q36_dist_state_ready(q36_dist_session *s) {
    q36_dist_engine *d=s->engine;
    pthread_mutex_lock(&d->mutex);
    bool ready=d->fd>=0 && s->generation==d->generation && dist_has_state(d);
    pthread_mutex_unlock(&d->mutex);
    return ready;
}

/* KV formats and recurrent precision can differ between the two GPUs.
 * Ask the owner for its layout before reserving or streaming any data. */
int q36_dist_qwen_info(q36_dist_session *s,q36_session *owner,unsigned pos,bool load,
                       q36_slice_info *info) {
    q36_dist_engine *d=s->engine;
    uint8_t req[8], *data=NULL;
    uint32_t type, bytes;
    int rc=1;
    pthread_mutex_lock(&d->mutex);
    if (!d->info.qwen_state || (!load && (d->fd<0 || s->generation!=d->generation))) goto done;
    if (dist_session_ready(s,owner,NULL,0)) goto fail;
    if (!d->peer.qwen_state) goto done;
    dist_put(req,s->id);
    dist_put(req+4,pos);
    if (dist_send(d->fd,DIST_STATE_INFO,req,sizeof(req),owner) ||
        dist_recv(d->fd,&type,&data,&bytes,owner,NULL,0) || type!=DIST_STATE_INFO ||
        bytes!=24 || memcmp(req,data,sizeof(req))) goto fail;
    info->bytes=(uint64_t)dist_get(data+8)<<32 | dist_get(data+12);
    info->layout=(uint64_t)dist_get(data+16)<<32 | dist_get(data+20);
    rc=0;
    goto done;
fail:
    dist_disconnect(d);
done:
    free(data);
    pthread_mutex_unlock(&d->mutex);
    return rc;
}

/* Only the coordinator opens a file. The worker streams its own layers
 * in model order. The receiver derives every size from the loaded model. */
int q36_dist_state(q36_dist_session *s,q36_session *owner,unsigned pos,bool load,
                   uint64_t bytes,q36_state_io io,void *ud) {
    q36_dist_engine *d=s->engine;
    uint8_t req[8],block[65536];
    int rc=1;
    pthread_mutex_lock(&d->mutex);
    if (!load && (d->fd<0 || s->generation!=d->generation)) goto done;
    if (dist_session_ready(s,owner,NULL,0)) goto fail;
    if (!dist_has_state(d)) goto done;
    dist_put(req,s->id);
    dist_put(req+4,pos);
    if (dist_send(d->fd,load ? DIST_LOAD_STATE : DIST_SAVE_STATE,req,sizeof(req),owner)) goto fail;
    while (bytes) {
        size_t n=bytes<sizeof(block) ? bytes : sizeof(block);
        if ((load && io(ud,block,n)) || dist_io(d->fd,block,n,load,owner) ||
            (!load && io(ud,block,n))) goto fail;
        bytes-=n;
    }
    if (dist_result(s,owner,pos,NULL,NULL,0)) goto fail;
    rc=0;
    goto done;
fail:
    dist_disconnect(d);
done:
    pthread_mutex_unlock(&d->mutex);
    return rc;
}

typedef struct { int fd; bool load; } dist_state;

static int dist_state_io(void *ud,void *data,size_t bytes) {
    dist_state *st=ud;
    return !data || dist_io(st->fd,data,bytes,!st->load,NULL);
}

void q36_dist_session_clear_vision(q36_dist_session *s) {
    if (!s) return;
    for (size_t i = 0; i < s->image_count; i++) free(s->images[i].embedding.data);
    free(s->images);
    s->images = NULL;
    s->image_count = 0;
    s->rope_delta = 0;
}

static int32_t dist_image_delta(const q36_vision_embedding *image) {
    uint32_t extent = image->grid_width > image->grid_height ? image->grid_width : image->grid_height;
    return (int32_t)extent - (int32_t)image->token_count;
}

int q36_dist_session_set_vision(q36_dist_session *s, const q36_vision_span *images,
        size_t count, char *err, size_t errlen) {
    if (count == s->image_count) return 0;
    q36_vision_span *spans = realloc(s->images, count * sizeof(*spans));
    if (!spans) return dist_error(err, errlen, "pipeline image allocation failed");
    s->images = spans;
    /* A replacement worker needs the same activations even after the caller
     * has released the encoded image. The sidecar stays on the coordinator. */
    for (size_t i = s->image_count; i < count; i++) {
        size_t bytes = (size_t)images[i].embedding.token_count * s->engine->info.n_embd * sizeof(float);
        float *data = malloc(bytes);
        if (!data) return dist_error(err, errlen, "pipeline image allocation failed");
        memcpy(data, images[i].embedding.data, bytes);
        spans[i] = images[i];
        spans[i].embedding.data = data;
        s->rope_delta += dist_image_delta(&spans[i].embedding);
        s->image_count++;
    }
    return 0;
}

void q36_dist_session_free(q36_dist_session *s) {
    if (!s) return;
    q36_dist_engine *d = s->engine;
    pthread_mutex_lock(&d->mutex);
    if (d->fd >= 0 && s->generation == d->generation) {
        uint8_t data[4];
        dist_put(data, s->id);
        if (dist_send(d->fd, DIST_FREE, data, sizeof(data), NULL) ||
            dist_result(s, NULL, 0, NULL, NULL, 0)) dist_disconnect(d);
    }
    pthread_mutex_unlock(&d->mutex);
    q36_dist_session_clear_vision(s);
    free(s);
}

typedef struct {
    float *hidden;
    int tops[Q36_DIST_VERIFY_MAX], excluded, eos;
    uint32_t count, keep;
    bool stopped;
} dist_verify;

typedef struct {
    int fd, result, error;
    uint8_t *data;
    uint32_t bytes;
} dist_write;

static void *dist_writer(void *opaque) {
    dist_write *w = opaque;
    w->result = dist_send(w->fd, DIST_WORK, w->data, w->bytes, NULL);
    w->error = errno;
    return NULL;
}

typedef struct {
    q36_dist_session *session;
    const int *tokens;
    const q36_dist_vision *vision;
    float *input, *target;
    q36_dist_overlap_fn next;
    void *arg;
    uint32_t count, pos;
    bool final, done;
    int result;
    char error[256];
    pthread_mutex_t mutex;
    pthread_cond_t ready;
} dist_prefill;

static uint32_t dist_work_header(bool vision, bool steering) {
    return 16u + (vision ? DIST_VISION_BYTES : 0u) + (steering ? 8u : 0u);
}

static int dist_eval_span_body(q36_dist_session *s, q36_session *owner,
        const int *tokens, uint32_t count, uint32_t pos0, uint32_t progress_total,
        float *logits, dist_verify *verify, dist_prefill *prepared,
        const q36_dist_vision *vision, char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    uint32_t result_width = vision ? d->info.n_embd : dist_result_width(&d->info);
    bool block = verify && (result_width > d->info.n_embd || d->info.mtp_worker);
    bool catchup = !vision && d->info.mtp && !d->info.mtp_worker;
    uint32_t cap = verify ? (block ? count : 1u) : d->info.prefill_cap;
    if (cap > count) cap = count;
    if (cap > d->peer.prefill_cap) cap = d->peer.prefill_cap;
    if (!verify && d->opt.prefill_chunk && cap > d->opt.prefill_chunk) cap = d->opt.prefill_chunk;
    /* With quantized KV the first tile can attend to unquantized prompt
     * keys. Keep its extent independent of predictor placement. */
    if (!verify && d->info.short_prefill && !d->opt.prefill_chunk &&
        !pos0 && count<=128 && cap>64)
        cap=64;
    uint32_t header = dist_work_header(vision != NULL, d->peer.steering);
    uint32_t frame_cap = (DIST_MAX_FRAME - header) / ((1u + dist_hidden_width(&d->info)) * 4u);
    if (cap > frame_cap) cap = frame_cap;
    if (block && cap<count) return dist_error(err,errlen,"Qwen4 verification must fit one pipeline frame");
    uint32_t local_cap = prepared ? count : cap;
    uint32_t window = d->opt.prefill_window ? d->opt.prefill_window : 2;
    uint64_t max_bytes = header + (uint64_t)cap * (1u + dist_hidden_width(&d->info)) * 4u;
    if (max_bytes > DIST_MAX_FRAME) return dist_error(err, errlen, "pipeline chunk exceeds frame limit");
    uint8_t *data = malloc((size_t)max_bytes);
    float *hidden = prepared ? prepared->input : malloc((size_t)local_cap * dist_hidden_width(&d->info) * sizeof(float));
    if (!data || !hidden) {
        free(data);
        if (!prepared) free(hidden);
        return dist_error(err, errlen, "pipeline allocation failed");
    }
    struct { uint32_t end, count, index; } pending[64];
    uint32_t head = 0, tail = 0, i = 0, local_start = 0, local_end = prepared ? count : 0;
    int rc = 0;
    double started = dist_now(), local_seconds = 0, wire_seconds = 0;
    double local_started, wire_started;
    bool final = prepared ? prepared->final : !vision || logits;
    while (i < count || head != tail) {
        if (owner && q36_session_distributed_cancelled(owner)) {
            rc = Q36_SESSION_SYNC_INTERRUPTED;
            dist_error(err, errlen, "interrupted");
            break;
        }
        bool receive = false, writing = false;
        pthread_t writer;
        dist_write write_job = {.fd=d->fd};
        if (i < count && tail - head < window) {
            if (i == local_end) {
                uint32_t batch = count - i;
                if (batch > local_cap) batch = local_cap;
                if (pos0 + i == 0 && q36_session_layer_slice_reset(owner, err, errlen)) { rc = 1; break; }
                /* Each stage can use its own batch size. Retain prefix rows
                 * while smaller suffix chunks travel through the window. */
                local_started = dist_now();
                if (q36_session_eval_layer_slice(owner, tokens + i, batch, pos0 + i,
                        d->info.layer_start, d->info.layer_end, NULL, hidden,
                        false, NULL, vision, err, errlen)) { rc = 1; break; }
                local_seconds += dist_now() - local_started;
                local_start = i;
                local_end = i + batch;
            }
            uint32_t n = local_end - i;
            if (n > cap) n = cap;
            bool last = i + n == count && final;
            dist_put(data, s->id);
            dist_put(data + 4, pos0 + i);
            dist_put(data + 8, n);
            uint32_t flags = (pos0 + i == 0 ? DIST_RESET : 0) | (last || verify ? DIST_LOGITS : 0);
            if (catchup || verify) flags |= DIST_ROWS;
            if (verify) flags |= DIST_SPEC | (i == 0 ? DIST_BEGIN : 0);
            if (vision) {
                flags |= DIST_VISION;
                dist_put(data + 16, vision->image_start);
                dist_put(data + 20, vision->grid_width);
                dist_put(data + 24, vision->grid_height);
                dist_put(data + 28, (uint32_t)vision->rope_delta);
            }
            if (d->peer.steering) {
                dist_put_float(data + header - 8, s->scales[0]);
                dist_put_float(data + header - 4, s->scales[1]);
            }
            dist_put(data + 12, flags);
            for (uint32_t j = 0; j < n; j++) dist_put(data + header + 4u*j, (uint32_t)tokens[i+j]);
            uint64_t values = (uint64_t)n * dist_hidden_width(&d->info);
            for (uint64_t j = 0; j < values; j++) {
                dist_put_float(data + header + 4u*n + 4u*j,
                               hidden[(uint64_t)(i - local_start) * dist_hidden_width(&d->info) + j]);
            }
            uint32_t bytes = header + n * (1u + dist_hidden_width(&d->info)) * 4u;
            if (catchup && head != tail) {
                /* Large target-row replies must drain while the next frame
                 * is sent, including when the link has small TCP buffers. */
                write_job.data = data;
                write_job.bytes = bytes;
                int created = pthread_create(&writer, NULL, dist_writer, &write_job);
                if (created) { rc = dist_error(err, errlen, "pipeline sender: %s", strerror(created)); break; }
                writing = receive = true;
            } else if (dist_send(d->fd, DIST_WORK, data, bytes, owner)) {
                rc = dist_error(err, errlen, "pipeline send: %s", strerror(errno));
                break;
            }
            if (prepared && prepared->next && !prepared->next(owner,hidden,prepared->arg)) {
                rc = dist_error(err,errlen,"pipeline lookahead failed");
                break;
            }
            uint32_t slot = tail++ % 64;
            pending[slot].end = pos0 + i + n;
            pending[slot].count = n;
            pending[slot].index = i;
            i += n;
        } else receive = true;
        if (receive) {
            uint32_t slot = head++ % 64;
            uint32_t end = pending[slot].end, n = pending[slot].count, index = pending[slot].index;
            bool last = end == pos0 + count && final;
            float *out = !verify && last ? logits : NULL;
            float *rows = prepared ? prepared->target + (catchup ? (uint64_t)index * result_width : 0) :
                verify ? verify->hidden + (uint64_t)index * result_width : hidden;
            uint32_t returned = catchup || verify ? n : last ? 1u : 0u;
            wire_started = dist_now();
            if (dist_result_rows(s, owner, end, out, rows, returned, err, errlen) ||
                (!prepared && catchup && !verify && q36_session_pipeline_mtp_catchup(owner,
                    tokens + index, n, pos0 + index, rows, err, errlen))) rc = 1;
            if (!rc && block) {
                int keep = q36_session_pipeline_verify_block(owner, tokens, n, rows,
                    verify->eos, verify->excluded, err, errlen);
                if (keep < 1) rc = 1;
                else verify->keep = (uint32_t)keep;
            } else if (!rc && verify && !verify->stopped) {
                int top;
                rc = q36_session_pipeline_project(owner, rows, tokens, index + 1,
                    verify->excluded, &top, err, errlen);
                /* Drain rows already in flight, but stop issuing rejected tails. */
                if (!rc) {
                    verify->tops[index] = top;
                    if (tokens[index] == verify->eos ||
                        (index + 1u < count && top != tokens[index + 1u])) {
                        verify->stopped = true;
                        count = i;
                    }
                }
            }
            wire_seconds += dist_now() - wire_started;
            if (!rc && progress_total)
                q36_session_distributed_progress(owner, (int)end, (int)progress_total);
        }
        if (writing) {
            if (rc) shutdown(d->fd, SHUT_RDWR);
            pthread_join(writer, NULL);
            if (!rc && write_job.result)
                rc = dist_error(err, errlen, "pipeline send: %s", strerror(write_job.error));
        }
        if (rc) break;
    }
    if (d->opt.debug && !prepared) fprintf(stderr, "q36: pipeline %u tokens at %u, window %u, local_batch=%u wire_batch=%u, %.3f s local=%.3f s remote_wait=%.3f s\n",
                              count, pos0, window, local_cap, cap, dist_now() - started, local_seconds, wire_seconds);
    if (verify) verify->count = i;
    if (!prepared) free(hidden);
    free(data);
    return rc;
}

static void *dist_prefill_exchange(void *opaque) {
    dist_prefill *p = opaque;
    p->result = dist_eval_span_body(p->session, NULL, p->tokens, p->count,
        p->pos, 0, NULL, NULL, p, p->vision, p->error, sizeof(p->error));
    pthread_mutex_lock(&p->mutex);
    p->done = true;
    pthread_cond_signal(&p->ready);
    pthread_mutex_unlock(&p->mutex);
    return NULL;
}

/* The I/O thread only moves prepared rows. GPU catchup remains on the caller,
 * after the next prefix batch has been saved in its other host buffer. */
static int dist_prefill_span(q36_dist_session *s, q36_session *owner,
        const int *tokens, uint32_t count, uint32_t pos0, uint32_t cap,
        uint32_t progress_total, float *logits, const q36_dist_vision *vision,
        char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    uint32_t wire = d->peer.prefill_cap;
    if (d->opt.prefill_chunk && wire > d->opt.prefill_chunk) wire = d->opt.prefill_chunk;
    uint32_t header = dist_work_header(vision != NULL, d->peer.steering);
    uint32_t frame = (DIST_MAX_FRAME - header) / ((1u + dist_hidden_width(&d->info)) * 4u);
    if (wire > frame) wire = frame;
    uint64_t bytes = (uint64_t)cap * dist_hidden_width(&d->info) * sizeof(float);
    float *current = malloc(bytes), *next = malloc(bytes);
    uint32_t result_width = vision ? d->info.n_embd : dist_result_width(&d->info);
    bool catchup = !vision && d->info.mtp && !d->info.mtp_worker;
    float *target = malloc((uint64_t)(catchup ? cap : 1u) * result_width * sizeof(float));
    dist_prefill job = {.session=s, .target=target, .vision=vision};
    int rc = 1;
    if (!current || !next || !target) { dist_error(err, errlen, "pipeline allocation failed"); goto done; }
    if (pthread_mutex_init(&job.mutex, NULL)) { dist_error(err, errlen, "pipeline mutex failed"); goto done; }
    if (pthread_cond_init(&job.ready, NULL)) {
        pthread_mutex_destroy(&job.mutex);
        dist_error(err, errlen, "pipeline condition failed");
        goto done;
    }
    double started = dist_now(), local = 0, wait = 0, t;
    if (!pos0 && q36_session_layer_slice_reset(owner, err, errlen)) goto destroy;
    t = dist_now();
    if (q36_session_eval_layer_slice(owner, tokens, cap, pos0,
            d->info.layer_start, d->info.layer_end, NULL, current, false, NULL, vision, err, errlen)) goto destroy;
    local += dist_now() - t;
    rc = 0;
    for (uint32_t i = 0; i < count;) {
        uint32_t n = count - i;
        if (n > cap) n = cap;
        if (q36_session_distributed_cancelled(owner)) {
            dist_error(err, errlen, "interrupted"); rc = Q36_SESSION_SYNC_INTERRUPTED; break;
        }
        job.tokens = tokens + i; job.input = current;
        job.count = n; job.pos = pos0 + i; job.final = i + n == count && (!vision || logits); job.done = false;
        pthread_t io;
        int created = pthread_create(&io, NULL, dist_prefill_exchange, &job);
        if (created) { rc = dist_error(err, errlen, "pipeline exchange: %s", strerror(created)); break; }
        uint32_t following = count - i - n;
        if (following > cap) following = cap;
        t = dist_now();
        if (following) rc = q36_session_eval_layer_slice(owner, tokens + i + n, following, pos0 + i + n,
            d->info.layer_start, d->info.layer_end, NULL, next, false, NULL, vision, err, errlen);
        local += dist_now() - t;
        t = dist_now();
        pthread_mutex_lock(&job.mutex);
        while (!job.done) {
            pthread_mutex_unlock(&job.mutex);
            if (q36_session_distributed_cancelled(owner)) {
                dist_error(err, errlen, "interrupted"); rc = Q36_SESSION_SYNC_INTERRUPTED;
            }
            if (rc) shutdown(d->fd, SHUT_RDWR);
            pthread_mutex_lock(&job.mutex);
            if (!job.done) {
                struct timespec deadline;
                clock_gettime(CLOCK_REALTIME, &deadline);
                deadline.tv_nsec += 100000000;
                if (deadline.tv_nsec >= 1000000000) { deadline.tv_sec++; deadline.tv_nsec -= 1000000000; }
                pthread_cond_timedwait(&job.ready, &job.mutex, &deadline);
            }
        }
        pthread_mutex_unlock(&job.mutex);
        pthread_join(io, NULL);
        if (!rc && job.result) rc = dist_error(err, errlen, "%s", job.error);
        if (rc) break;
        if (catchup) {
            for (uint32_t j = 0; !rc && j < n;) {
                uint32_t rows = n - j;
                if (rows > wire) rows = wire;
                rc = q36_session_pipeline_mtp_catchup(owner, tokens + i + j, rows, pos0 + i + j,
                    target + (uint64_t)j * result_width, err, errlen);
                j += rows;
            }
        }
        if (!rc && job.final) rc = q36_session_project_logits(owner,
            target + (catchup ? (uint64_t)(n - 1u) * result_width : 0), logits, err, errlen);
        wait += dist_now() - t;
        if (rc) break;
        i += n;
        if (progress_total) q36_session_distributed_progress(owner, (int)(pos0 + i), (int)progress_total);
        float *swap = current; current = next; next = swap;
    }
    if (d->opt.debug) fprintf(stderr, "q36: pipeline %u tokens at %u, local_batch=%u wire_batch=%u, overlapped, %.3f s local=%.3f s remote_wait=%.3f s\n",
        count, pos0, cap, wire, dist_now() - started, local, wait);
destroy:
    pthread_cond_destroy(&job.ready);
    pthread_mutex_destroy(&job.mutex);
done:
    free(current); free(next); free(target);
    return rc;
}

static int dist_eval_span(q36_dist_session *s, q36_session *owner,
        const int *tokens, uint32_t count, uint32_t pos0, uint32_t progress_total,
        float *logits, dist_verify *verify, const q36_dist_vision *vision,
        char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    uint32_t cap = d->info.prefill_cap, wire = d->peer.prefill_cap;
    if (d->opt.prefill_chunk && wire > d->opt.prefill_chunk) wire = d->opt.prefill_chunk;
    uint32_t header = dist_work_header(vision != NULL, d->peer.steering);
    uint32_t frame = (DIST_MAX_FRAME - header) / ((1u + dist_hidden_width(&d->info)) * 4u);
    if (wire > frame) wire = frame;
    if (!verify && count > cap && cap > wire)
        return dist_prefill_span(s, owner, tokens, count, pos0, cap, progress_total, logits, vision, err, errlen);
    return dist_eval_span_body(s, owner, tokens, count, pos0, progress_total, logits, verify, NULL, vision, err, errlen);
}

static int dist_prompt(q36_dist_session *s, q36_session *owner,
        const q36_tokens *prompt, uint32_t start, float *logits,
        char *err, size_t errlen) {
    uint32_t total = (uint32_t)prompt->len;
    if (start >= total) return 0;
    if (!s->image_count)
        return dist_eval_span(s, owner, prompt->v + start, total - start,
            start, total, logits, NULL, NULL, err, errlen);
    q36_dist_vision text = {0};
    for (size_t i = 0; i < s->image_count; i++) {
        const q36_vision_span *span = &s->images[i];
        const q36_vision_embedding *image = &span->embedding;
        uint32_t begin = span->token_start, end = begin + image->token_count;
        if (start < begin) {
            int rc = dist_eval_span(s, owner, prompt->v + start, begin - start,
                start, total, NULL, NULL, &text, err, errlen);
            if (rc) return rc;
            start = begin;
        }
        if (start < end) {
            q36_dist_vision vision = {.image_start=begin, .grid_width=image->grid_width,
                .grid_height=image->grid_height, .rope_delta=text.rope_delta, .embeddings=image->data};
            int rc = dist_eval_span(s, owner, prompt->v + start, end - start,
                start, total, NULL, NULL, &vision, err, errlen);
            if (rc) return rc;
            start = end;
        }
        text.rope_delta += dist_image_delta(image);
    }
    return dist_eval_span(s, owner, prompt->v + start, total - start,
        start, total, logits, NULL, &text, err, errlen);
}

int q36_dist_session_sync(q36_dist_session *s, q36_session *owner,
        const q36_tokens *checkpoint, const q36_tokens *prompt, float *logits,
        char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    pthread_mutex_lock(&d->mutex);
    bool replay = d->fd < 0 || s->generation != d->generation;
    int rc = dist_session_ready(s, owner, err, errlen);
    uint32_t start = replay ? 0 : (uint32_t)checkpoint->len;
    if (!rc) rc = dist_prompt(s, owner, prompt, start, logits, err, errlen);
    if (rc) {
        dist_disconnect(d);
        if (q36_session_distributed_cancelled(owner)) rc = Q36_SESSION_SYNC_INTERRUPTED;
    }
    pthread_mutex_unlock(&d->mutex);
    return rc;
}

int q36_dist_session_eval(q36_dist_session *s, q36_session *owner,
        const q36_tokens *checkpoint, int token, float *logits, char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    pthread_mutex_lock(&d->mutex);
    bool replay = d->fd < 0 || s->generation != d->generation;
    int rc = dist_session_ready(s, owner, err, errlen);
    if (!rc && replay) rc = dist_prompt(s, owner, checkpoint, 0, logits, err, errlen);
    q36_dist_vision text = {.rope_delta=s->rope_delta};
    if (!rc) rc = dist_eval_span(s, owner, &token, 1, (uint32_t)checkpoint->len,
        0, logits, NULL, s->image_count ? &text : NULL, err, errlen);
    if (rc) {
        dist_disconnect(d);
        if (q36_session_distributed_cancelled(owner)) rc = Q36_SESSION_SYNC_INTERRUPTED;
    }
    pthread_mutex_unlock(&d->mutex);
    return rc;
}

/* The caller holds the route lock. Only confirmed tokens cross the wire.
 * The prefix buffer can be reused as soon as its frame has been sent. */
int q36_dist_session_overlap(q36_dist_session *s, q36_session *owner,
        int token, uint32_t pos, float *prefix, float *target, float *logits,
        q36_dist_overlap_fn next, void *arg, char *err, size_t errlen) {
    q36_dist_engine *d=s->engine;
    if (d->fd<0 || s->generation!=d->generation) return 0;
    dist_prefill job={.input=prefix,.target=target,.final=true,.next=next,.arg=arg};
    if (dist_eval_span_body(s,owner,&token,1,pos,0,logits,NULL,&job,NULL,err,errlen)) {
        dist_disconnect(d);
        return -1;
    }
    return 1;
}

int q36_dist_session_verify_cap(q36_dist_session *s) {
    q36_dist_engine *d=s->engine;
    if (!d->info.lookup || !d->peer.lookup) return 2;
    uint32_t cap=d->info.prefill_cap;
    if (cap>d->peer.prefill_cap) cap=d->peer.prefill_cap;
    return cap>Q36_DIST_VERIFY_MAX ? Q36_DIST_VERIFY_MAX : cap;
}

/* The wire lock spans verification and commit: another session must never
 * interleave a transaction's saved recurrent frontier. */
int q36_dist_session_speculate(q36_dist_session *s, q36_session *owner,
        const q36_tokens *checkpoint, const int *tokens, uint32_t count,
        int eos, int excluded, float *logits, char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    uint32_t result_width = dist_result_width(&d->info);
    bool block = result_width > d->info.n_embd || d->info.mtp_worker;
    if (!d->info.mtp || !tokens || !logits || !checkpoint->len || !count ||
        (block && (count<2 || count>(uint32_t)q36_dist_session_verify_cap(s))) ||
        count > Q36_DIST_VERIFY_MAX || (uint32_t)checkpoint->len > s->ctx ||
        count > s->ctx - (uint32_t)checkpoint->len) {
        dist_error(err, errlen, "invalid pipeline speculative block");
        return -1;
    }
    dist_verify verify = {
        .hidden = malloc((size_t)count * result_width * sizeof(float)),
        .excluded = excluded, .eos = eos,
    };
    if (!verify.hidden) {
        dist_error(err, errlen, "pipeline verification allocation failed");
        return -1;
    }
    pthread_mutex_lock(&d->mutex);
    bool replay = d->fd < 0 || s->generation != d->generation;
    int rc = dist_session_ready(s, owner, err, errlen);
    uint32_t pos = (uint32_t)checkpoint->len;
    if (!rc && replay)
        rc = dist_eval_span(s, owner, checkpoint->v, pos, 0, 0, logits, NULL, NULL, err, errlen);
    if (!rc) rc = q36_session_pipeline_spec_begin(owner, err, errlen);
    double started = d->opt.debug ? dist_now() : 0;
    if (!rc) rc = dist_eval_span(s, owner, tokens, count, pos, 0, NULL, &verify, NULL, err, errlen);
    double verified = d->opt.debug ? dist_now() : 0;
    uint32_t commit = block ? verify.keep : 1u;
    if (!rc && !block) {
        while (commit < verify.count && tokens[commit - 1u] != eos) {
            if (verify.tops[commit - 1u] != tokens[commit]) break;
            commit++;
        }
    }
    if (!rc) {
        uint8_t data[8];
        dist_put(data, s->id);
        dist_put(data + 4, commit);
        /* Rebuild both frontiers concurrently; publish tokens after the ACK. */
        if (dist_send(d->fd, DIST_COMMIT, data, sizeof(data), owner) ||
            q36_session_pipeline_spec_commit(owner, commit, err, errlen) ||
            (!d->info.mtp_worker && q36_session_pipeline_mtp_catchup(owner, tokens, commit, pos,
                block && (count==2 || commit==count) ? NULL : verify.hidden, err, errlen)) ||
            q36_session_pipeline_read_logits(owner, logits, err, errlen) ||
            dist_result(s, owner, pos + commit, NULL, err, errlen)) rc = 1;
    }
    if (d->opt.debug && !rc) fprintf(stderr, "q36: pipeline MTP drafted=%u verified=%u committed=%u verify=%.2f ms commit=%.2f ms\n",
                                    count, verify.count, commit, (verified-started)*1000, (dist_now()-verified)*1000);
    if (rc) dist_disconnect(d);
    pthread_mutex_unlock(&d->mutex);
    free(verify.hidden);
    return rc ? -1 : (int)commit;
}

int q36_dist_session_draft(q36_dist_session *s, q36_session *owner,
        const q36_tokens *checkpoint, int token, float *hidden,
        char *err, size_t errlen) {
    q36_dist_engine *d = s->engine;
    bool replay = d->fd < 0 || s->generation != d->generation;
    int rc = dist_session_ready(s, owner, err, errlen);
    if (!rc && replay)
        rc = dist_eval_span(s, owner, checkpoint->v, checkpoint->len, 0, 0, NULL, NULL, NULL, err, errlen);
    uint8_t request[12];
    dist_put(request, s->id);
    dist_put(request + 4, (uint32_t)checkpoint->len);
    dist_put(request + 8, (uint32_t)token);
    double started = d->opt.debug ? dist_now() : 0;
    if (!rc && dist_send(d->fd, DIST_DRAFT, request, sizeof(request), owner))
        rc = dist_error(err, errlen, "pipeline draft send failed");
    if (!rc)
        rc = dist_result_rows(s, owner, checkpoint->len, NULL, hidden, 1, err, errlen);
    if (d->opt.debug && !rc) fprintf(stderr, "q36: pipeline draft at %d %.2f ms\n", checkpoint->len, (dist_now()-started)*1000);
    if (rc) dist_disconnect(d);
    return rc;
}

static int dist_worker_result(int fd, uint32_t id, uint32_t pos,
                              const float *hidden, uint32_t n_embd) {
    uint32_t bytes = 8u + (hidden ? n_embd * 4u : 0);
    uint8_t *data = malloc(bytes);
    if (!data) return 1;
    dist_put(data, id);
    dist_put(data + 4, pos);
    if (hidden) for (uint32_t j = 0; j < n_embd; j++)
        dist_put_float(data + 8u + 4u*j, hidden[j]);
    int rc = dist_send(fd, DIST_RESULT, data, bytes, NULL);
    free(data);
    return rc;
}

static int dist_worker_loop(q36_dist_engine *d, int fd, char *err, size_t errlen) {
    dist_worker_session *sessions = NULL;
    int rc = 0;
    for (;;) {
        if (err && errlen) err[0] = '\0';
        struct pollfd idle = {fd, POLLIN, 0};
        int ready;
        do { ready = poll(&idle, 1, -1); } while (ready < 0 && errno == EINTR);
        if (ready < 0) { rc = dist_error(err, errlen, "worker poll failed"); break; }
        uint32_t type, bytes;
        uint8_t *data;
        if (dist_recv(fd, &type, &data, &bytes, NULL, err, errlen)) { rc = 1; break; }
        uint32_t id = bytes >= 4 ? dist_get(data) : 0;
        dist_worker_session **link = &sessions;
        while (*link && (*link)->id != id) link = &(*link)->next;
        dist_worker_session *s = *link;
        if (!id) rc = dist_error(err, errlen, "missing pipeline session id");
        else if (type == DIST_CREATE && bytes == 8 && !s) {
            uint32_t ctx = dist_get(data + 4);
            if (!ctx || ctx > d->info.context_size) rc = dist_error(err, errlen, "worker context exceeded");
            else {
                s = calloc(1, sizeof(*s));
                if (!s || q36_session_create(&s->session, d->engine, (int)ctx)) {
                    free(s);
                    rc = dist_error(err, errlen, "cannot create worker session");
                } else {
                    s->id = id;
                    s->ctx = ctx;
                    *link = s;
                    rc = dist_worker_result(fd, id, 0, NULL, 0);
                }
            }
        } else if (type == DIST_FREE && bytes == 4 && s) {
            *link = s->next;
            q36_session_free(s->session);
            free(s);
            rc = dist_worker_result(fd, id, 0, NULL, 0);
        } else if (type==DIST_STATE_INFO && bytes==8 && s && !s->spec &&
                   d->info.qwen_state && d->peer.qwen_state) {
            uint8_t reply[24];
            uint32_t pos=dist_get(data+4);
            q36_slice_info info;
            rc=!pos || pos>=s->ctx || q36_session_qwen_state(s->session,pos,false,&info,NULL,NULL);
            if (!rc) {
                memcpy(reply,data,8);
                dist_put(reply+8,info.bytes>>32);
                dist_put(reply+12,info.bytes);
                dist_put(reply+16,info.layout>>32);
                dist_put(reply+20,info.layout);
                rc=dist_send(fd,DIST_STATE_INFO,reply,sizeof(reply),NULL);
            }
        } else if ((type==DIST_SAVE_STATE || type==DIST_LOAD_STATE) && bytes==8 &&
                   s && !s->spec && dist_has_state(d)) {
            uint32_t pos=dist_get(data+4);
            dist_state st={fd,type==DIST_LOAD_STATE};
            rc=!pos || pos>=s->ctx || (d->info.nano ?
                q36_session_nano_state(s->session,pos,st.load,dist_state_io,&st) :
                q36_session_qwen_state(s->session,pos,st.load,NULL,dist_state_io,&st));
            if (!rc) rc=dist_worker_result(fd,id,pos,NULL,0);
        } else if ((type == DIST_SAVE_PROMPT || type == DIST_RESTORE_PROMPT) &&
                   bytes == 8 && s && !s->spec && d->info.prompt && d->peer.prompt) {
            uint32_t pos = dist_get(data + 4);
            bool ok = pos && pos < s->ctx &&
                q36_session_layer_slice_prompt(s->session, pos, type == DIST_RESTORE_PROMPT);
            rc = dist_worker_result(fd, id, ok ? pos : 0, NULL, 0);
        } else if (type == DIST_COMMIT && bytes == 8 && s && s->spec) {
            uint32_t count = dist_get(data + 4);
            rc = q36_session_pipeline_spec_commit(s->session, count, err, errlen);
            if (!rc) {
                s->spec = false;
                rc = dist_worker_result(fd, id, s->spec_pos + count, NULL, 0);
            }
        } else if (type == DIST_DRAFT && bytes == 12 && s && !s->spec && d->info.mtp_worker) {
            uint32_t pos = dist_get(data + 4);
            float *hidden = malloc(d->info.n_embd * sizeof(float));
            double started = d->opt.debug ? dist_now() : 0;
            if (!hidden) rc = dist_error(err, errlen, "worker draft allocation failed");
            else rc = q36_session_pipeline_draft(s->session, pos, (int)dist_get(data + 8), hidden, err, errlen);
            if (d->opt.debug && !rc) fprintf(stderr, "q36: worker draft at %u %.2f ms\n", pos, (dist_now()-started)*1000);
            if (!rc) rc = dist_worker_result(fd, id, pos, hidden, d->info.n_embd);
            free(hidden);
        } else if (type == DIST_WORK && bytes >= 16 && s) {
            uint32_t pos = dist_get(data + 4), n = dist_get(data + 8), flags = dist_get(data + 12);
            bool has_vision = (flags & DIST_VISION) != 0;
            uint32_t header = dist_work_header(has_vision, d->peer.steering);
            q36_dist_vision vision = {0};
            if (has_vision && bytes >= header) {
                vision.image_start = dist_get(data + 16);
                vision.grid_width = dist_get(data + 20);
                vision.grid_height = dist_get(data + 24);
                vision.rope_delta = (int32_t)dist_get(data + 28);
            }
            uint64_t image_end = vision.image_start + (uint64_t)vision.grid_width * vision.grid_height;
            bool raw = !d->info.nano && !d->info.mtp_worker && (flags & DIST_ROWS) &&
                dist_hidden_width(&d->info) > d->info.n_embd;
            bool block = raw || d->info.mtp_worker;
            uint32_t limit=d->info.lookup && d->peer.lookup ? Q36_DIST_VERIFY_MAX : 2u;
            uint64_t expected = header + (uint64_t)n * (1u + dist_hidden_width(&d->info)) * 4u;
            if (!n || n > d->info.prefill_cap || expected != bytes ||
                pos > s->ctx || n > s->ctx - pos ||
                flags & ~(DIST_RESET | DIST_LOGITS | DIST_ROWS | DIST_SPEC | DIST_BEGIN | DIST_VISION) ||
                (has_vision && (!d->info.vision || !d->peer.vision || (flags & (DIST_ROWS | DIST_SPEC)) ||
                    vision.rope_delta > 0 || vision.rope_delta < -(int32_t)pos ||
                    (vision.image_start ? (!vision.grid_width || !vision.grid_height ||
                        vision.image_start > pos || vision.rope_delta < -(int32_t)vision.image_start ||
                        image_end > s->ctx || pos + n > image_end) :
                        (vision.grid_width || vision.grid_height)))) ||
                ((flags & DIST_RESET) && pos) ||
                ((flags & DIST_ROWS) && !d->peer.mtp) ||
                ((flags & DIST_BEGIN) && (!(flags & DIST_SPEC) || s->spec || !pos)) ||
                ((flags & DIST_SPEC) && (d->info.nano || !d->peer.mtp || !d->info.speculation ||
                    (block ? n<2 || n>limit : n!=1) ||
                    !(flags & DIST_ROWS) || (flags & DIST_RESET) || (!(flags & DIST_BEGIN) && !s->spec))) ||
                (block && (flags & DIST_SPEC) && !(flags & DIST_BEGIN)) ||
                (s->spec && !(flags & DIST_SPEC))) rc = dist_error(err, errlen, "invalid pipeline work shape");
            else if (d->peer.steering && q36_session_set_directional_steering(s->session,
                    dist_get_float(data + header - 8), dist_get_float(data + header - 4)))
                rc = dist_error(err, errlen, "invalid pipeline steering scales");
            else {
                int *tokens = malloc((size_t)n * sizeof(int));
                uint8_t *payload = data + header + 4u*n;
                float *hidden = (float *)(void *)payload;
                uint32_t returned = flags & DIST_ROWS ? n : flags & DIST_LOGITS ? 1u : 0u;
                uint32_t width = raw ? dist_hidden_width(&d->info) : d->info.n_embd;
                float *result = returned ? malloc((size_t)returned * width * sizeof(float)) : NULL;
                if (!tokens || (returned && !result)) rc = dist_error(err, errlen, "worker allocation failed");
                else {
                    for (uint32_t j = 0; j < n; j++) tokens[j] = (int)dist_get(data + header + 4u*j);
                    /* The frame owns the aligned activation rows through slice evaluation. */
                    for (uint64_t j = 0; j < (uint64_t)n * dist_hidden_width(&d->info); j++)
                        hidden[j] = dist_get_float(payload + 4u*j);
                    if (flags & DIST_RESET) rc = q36_session_layer_slice_reset(s->session, err, errlen);
                    if (!rc && (flags & DIST_BEGIN)) {
                        rc = q36_session_pipeline_spec_begin(s->session, err, errlen);
                        if (!rc) { s->spec = true; s->spec_pos = pos; }
                    }
                    if (!rc) rc = q36_session_eval_layer_slice(s->session, tokens, n, pos,
                            d->info.layer_start, d->info.layer_end, hidden, raw ? result : NULL,
                            false, NULL, has_vision ? &vision : NULL, err, errlen);
                    if (!rc && result && !raw) rc = flags & DIST_ROWS ?
                        q36_session_read_final_rows(s->session, n, result, err, errlen) :
                        q36_session_read_final_hidden(s->session, n, result, err, errlen);
                    if (!rc) rc = dist_worker_result(fd, id, pos + n, result, returned * width);
                    if (!rc && s->spec && d->info.mtp_worker)
                        rc = q36_session_pipeline_spec_draft_history(s->session, err, errlen);
                }
                free(result);
                free(tokens);
            }
        } else rc = dist_error(err, errlen, "invalid pipeline operation or session");
        free(data);
        if (rc) {
            char *message = err && errlen && err[0] ? err : "worker response failed";
            dist_send(fd, DIST_ERROR, message, (uint32_t)strlen(message), NULL);
            break;
        }
    }
    while (sessions) {
        dist_worker_session *next = sessions->next;
        q36_session_free(sessions->session);
        free(sessions);
        sessions = next;
    }
    return rc;
}

int q36_dist_run(q36_engine *engine) {
    q36_dist_engine *d = q36_engine_distributed(engine);
    if (!d || d->opt.role != Q36_DISTRIBUTED_WORKER) return 1;
    fprintf(stderr, "q36: pipeline worker layers %u:output, %s %s:%d\n",
            d->info.layer_start, d->opt.listen_host ? "listening on" : "coordinator",
            d->opt.listen_host ? d->opt.listen_host : d->opt.coordinator_host,
            d->opt.listen_host ? d->opt.listen_port : d->opt.coordinator_port);
    for (;;) {
        int fd = dist_peer(d);
        if (fd < 0) continue;
        char err[256] = {0};
        int hello = dist_hello(d, fd, NULL, err, sizeof(err));
        if (hello) {
            fprintf(stderr, "q36: %s\n", err);
            close(fd);
            if (hello == DIST_TRANSPORT_ERROR) {
                /* A proxy can accept TCP while its upstream is still down. */
                struct timespec t = {1, 0};
                nanosleep(&t, NULL);
                continue;
            }
            return 1;
        }
        if (d->info.nano && d->peer.mtp) dist_prefill_socket(fd);
        fprintf(stderr, "q36: pipeline worker connected%s\n", d->peer.steering ? " with steering" : "");
        dist_worker_loop(d, fd, err, sizeof(err));
        if (d->peer.steering) q36_engine_set_steering_bank(d->engine, NULL);
        close(fd);
        fprintf(stderr, "q36: pipeline disconnected: %s; waiting to reconnect\n", err);
    }
}

static bool dist_u32(const char *text, uint32_t *value) {
    if (!text || !*text) return false;
    uint64_t n = 0;
    for (const char *p = text; *p; p++) {
        if (*p < '0' || *p > '9') return false;
        n = n * 10u + (unsigned)(*p - '0');
        if (n > UINT32_MAX) return false;
    }
    *value = (uint32_t)n;
    return true;
}

void q36_dist_usage(FILE *fp) {
    fprintf(fp,
        "\nDistributed inference (two-stage TCP pipeline):\n"
        "  --role coordinator|worker\n"
        "  --layers A:B       Inclusive layers; use A:output for the worker.\n"
        "  --listen HOST PORT TCP bind address for either stage.\n"
        "  --coordinator HOST PORT  Worker connects to this IP or hostname.\n"
        "  --worker HOST PORT       Coordinator connects to this IP or hostname.\n"
        "  --dist-prefill-chunk N   Maximum tokens per pipeline chunk.\n"
        "  --dist-prefill-window N  Chunks in flight, 1..64 (default 2).\n"
        "  --mtp-worker             Run the Qwen4 predictor on the worker (set on both stages).\n"
        "  For Qwen4 steering, load --dir-steering-file on the coordinator only.\n"
        "  --debug            Report pipeline timing.\n");
}

q36_dist_cli_parse_result q36_dist_parse_cli_arg(const char *arg, int *index,
        int argc, char **argv, q36_dist_options *opt, char *err, size_t errlen) {
    bool role = !strcmp(arg, "--role"), layers = !strcmp(arg, "--layers");
    bool listen_arg = !strcmp(arg, "--listen"), coord = !strcmp(arg, "--coordinator");
    bool worker = !strcmp(arg, "--worker");
    bool chunk = !strcmp(arg, "--dist-prefill-chunk"), window = !strcmp(arg, "--dist-prefill-window");
    if (!strcmp(arg, "--debug")) { opt->debug = true; return Q36_DIST_CLI_MATCHED; }
    if (!strcmp(arg, "--mtp-worker")) { opt->mtp_worker = true; return Q36_DIST_CLI_MATCHED; }
    if (!role && !layers && !listen_arg && !coord && !worker && !chunk && !window) return Q36_DIST_CLI_NOT_MATCHED;
    int needed = listen_arg || coord || worker ? 2 : 1;
    if (*index + needed >= argc) goto invalid;
    const char *value = argv[++*index];
    uint32_t n;
    if (role) {
        if (opt->role) goto invalid;
        if (!strcmp(value, "coordinator")) opt->role = Q36_DISTRIBUTED_COORDINATOR;
        else if (!strcmp(value, "worker")) opt->role = Q36_DISTRIBUTED_WORKER;
        else goto invalid;
    } else if (layers) {
        const char *colon = strchr(value, ':');
        char start[16];
        if (!colon || colon == value || colon-value >= (int)sizeof(start) || opt->layers.set) goto invalid;
        memcpy(start, value, (size_t)(colon-value));
        start[colon-value] = 0;
        if (!dist_u32(start, &opt->layers.start)) goto invalid;
        opt->layers.has_output = !strcmp(colon + 1, "output");
        if (!opt->layers.has_output && (!dist_u32(colon + 1, &opt->layers.end) ||
            opt->layers.end < opt->layers.start)) goto invalid;
        opt->layers.set = true;
    } else if (listen_arg || coord || worker) {
        if (!*value || !dist_u32(argv[++*index], &n) || !n || n > 65535) goto invalid;
        if (opt->listen_host || opt->coordinator_host || opt->worker_host) goto invalid;
        if (listen_arg) {
            opt->listen_host = value; opt->listen_port = (int)n;
        } else if (coord) {
            opt->coordinator_host = value; opt->coordinator_port = (int)n;
        } else {
            opt->worker_host = value; opt->worker_port = (int)n;
        }
    } else {
        if (!dist_u32(value, &n) || !n || n > (window ? 64u : 8192u)) goto invalid;
        if (chunk) opt->prefill_chunk = n;
        else opt->prefill_window = n;
    }
    return Q36_DIST_CLI_MATCHED;
invalid:
    dist_error(err, errlen, "invalid or missing value for %s", arg);
    return Q36_DIST_CLI_ERROR;
}

int q36_dist_prepare_engine_options(const q36_dist_options *opt,
        q36_engine_options *engine, char *err, size_t errlen) {
    if (!opt) return 0;
    if (!q36_dist_enabled(opt)) {
        if (opt->layers.set || opt->listen_host || opt->coordinator_host || opt->worker_host ||
            opt->prefill_chunk || opt->prefill_window || opt->mtp_worker)
            return dist_error(err, errlen, "distributed options require --role");
        return 0;
    }
    if (!opt->layers.set || (opt->role != Q36_DISTRIBUTED_COORDINATOR && opt->role != Q36_DISTRIBUTED_WORKER) ||
        opt->prefill_window > 64 || opt->prefill_chunk > 8192)
        return dist_error(err, errlen, "pipeline role requires a valid --layers range");
    int port = opt->listen_host ? opt->listen_port :
               opt->worker_host ? opt->worker_port : opt->coordinator_port;
    if (!!opt->listen_host + !!opt->worker_host + !!opt->coordinator_host != 1 ||
        port < 1 || port > 65535)
        return dist_error(err, errlen, "provide one pipeline endpoint with a valid port");
    if (opt->role == Q36_DISTRIBUTED_COORDINATOR) {
        if (opt->coordinator_host || opt->layers.start || opt->layers.has_output)
            return dist_error(err, errlen, "coordinator requires --layers 0:N and --listen or --worker");
    } else if (opt->worker_host || !opt->layers.start || !opt->layers.has_output ||
               opt->prefill_chunk || opt->prefill_window)
        return dist_error(err, errlen, "worker requires --layers N:output and --listen or --coordinator");
    if (engine) engine->distributed = *opt;
    return 0;
}
