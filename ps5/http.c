#include "service.h"
#include "loader.h"
#include <netinet/in.h>
#include <stdlib.h>
#include <sys/socket.h>
#ifdef Q36_PS5_UI
#include "ui.h"
#include <sys/select.h>
#endif

static const char page[] =
"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
"<title>QuarkStar</title><style>body{max-width:44rem;margin:5vh auto;padding:0 1rem;background:#111720;"
"color:#eef4fc;font:17px/1.55 system-ui}textarea,input,button{box-sizing:border-box;font:inherit;"
"border:1px solid #495568;border-radius:.6rem;padding:.65rem;background:#1a2535;color:inherit}"
"textarea,input{width:100%}button{cursor:pointer}button:first-of-type{background:#a2e8de;color:#123238;"
"padding-inline:1.6rem}button:disabled{opacity:.5}p{white-space:pre-wrap;overflow-wrap:anywhere}"
"b{color:#a2e8de}#status{color:#f3c27b}</style><h2>QuarkStar</h2>"
"<input id=key type=password autocomplete=off placeholder='Access key' aria-label='Access key'>"
"<main aria-live=polite></main><p id=status role=status></p>"
"<textarea rows=4 placeholder='Message QuarkStar' aria-label='Message'></textarea><br>"
"<button id=chat>Send</button> <button id=reset>New chat</button>"
"<script>const q=s=>document.querySelector(s),box=q('textarea'),log=q('main'),msg=q('#status');"
"function add(w,t){let b=document.createElement('b'),p=document.createElement('p');"
"b.textContent=w;p.textContent=t;log.append(b,p)}"
"async function run(path){let body=path=='chat'?box.value:'';"
"if(!q('#key').value||path=='chat'&&!body.trim())return;"
"msg.textContent='Working…';document.querySelectorAll('button').forEach(b=>b.disabled=true);"
"try{let r=await fetch('/'+path,{method:'POST',headers:{Authorization:'Bearer '+q('#key').value},body});"
"let t=await r.text();if(!r.ok)throw Error(t);if(path=='reset')log.replaceChildren();"
"else{add('You',body);add('QuarkStar',t);box.value=''}msg.textContent='';box.focus()}"
"catch(e){msg.textContent=e.message}finally{document.querySelectorAll('button').forEach(b=>b.disabled=false)}}"
"q('#chat').onclick=()=>run('chat');q('#reset').onclick=()=>run('reset')</script>";

/* A stalled phone must not keep the only inference session busy. Some
 * runtimes support per-call nonblocking I/O but lack socket timeouts. */
static ssize_t transfer(int fd, void *data, size_t size, bool sending, uint64_t start) {
    while (ps5_now_ms()-start < 10000) {
        ssize_t n = sending ? send(fd, data, size, MSG_DONTWAIT | MSG_NOSIGNAL)
                            : recv(fd, data, size, MSG_DONTWAIT);
        if (n >= 0) return n;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) break;
        usleep(2000);
    }
    return -1;
}

static bool send_all(int fd, const char *p, size_t n) {
    uint64_t start = ps5_now_ms();
    while (n) {
        ssize_t sent = transfer(fd, (void *)p, n, true, start);
        if (sent <= 0) return false;
        p += sent;
        n -= sent;
    }
    return true;
}

static void respond(int fd, int code, const char *text, size_t len) {
    char header[320];
    int n = snprintf(header, sizeof(header),
        "HTTP/1.1 %d %s\r\nContent-Type: text/%s; charset=utf-8\r\nContent-Length: %zu\r\n"
        "Connection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
        "X-Frame-Options: DENY\r\n\r\n", code, code == 200 ? "OK" : "Error",
        text == page ? "html" : "plain", len);
    if (send_all(fd, header, n)) send_all(fd, text, len);
}

static bool header_is(const char *s, const char *lower) {
    while (*lower) {
        char ch = *s++;
        if (ch >= 'A' && ch <= 'Z') ch += 'a'-'A';
        if (ch != *lower++) return false;
    }
    return !*s;
}

/* Single user, one bounded request per connection. Never interpret a prompt
 * as a filename, option or command. Authentication precedes inference. */
static int request(int fd, const char *key, ps5_generate generate, void *state, ps5_reply *reply) {
    enum { HEADER = 4096 };
    char buf[HEADER+PS5_PROMPT_MAX+1], *body = NULL;
    size_t used = 0;
    uint64_t start = ps5_now_ms();
    while (!body) {
        if (used == HEADER) return 400;
        ssize_t n = transfer(fd, buf+used, HEADER-used, false, start);
        if (n <= 0 || memchr(buf+used, 0, n)) return 400;
        used += n;
        buf[used] = 0;
        body = strstr(buf, "\r\n\r\n");
    }
    body += 4;
    char *line = strstr(buf, "\r\n");
    *line = 0;
    line += 2;
    if (!strcmp(buf, "GET / HTTP/1.1") || !strcmp(buf, "GET / HTTP/1.0")) {
        respond(fd, 200, page, sizeof(page)-1);
        return 0;
    }
    if (strncmp(buf, "POST ", 5)) return 404;
    char *version = strchr(buf+5, ' ');
    if (!version || (strcmp(version, " HTTP/1.1") && strcmp(version, " HTTP/1.0"))) return 400;
    *version = 0;
    bool chat = !strcmp(buf+5, "/chat");
    bool stop = !strcmp(buf+5, "/shutdown");
    if (!chat && !stop && strcmp(buf+5, "/reset")) return 404;
    bool auth = false, size_set = false;
    size_t size = 0;
    while (line < body-2) {
        char *end = strstr(line, "\r\n");
        if (!end) return 400;
        *end = 0;
        char *value = strchr(line, ':');
        if (!value || value == line || value[-1] <= ' ' || *line <= ' ') return 400;
        *value++ = 0;
        while (*value == ' ' || *value == '\t') value++;
        if (header_is(line, "authorization")) {
            if (auth || strncmp(value, "Bearer ", 7) || strcmp(value+7, key)) return 401;
            auth = true;
        } else if (header_is(line, "content-length")) {
            if (size_set || !*value) return 400;
            size_set = true;
            while (*value) {
                if (*value < '0' || *value > '9') return 400;
                size = size*10 + (*value++-'0');
                if (size > PS5_PROMPT_MAX) return 413;
            }
        } else if (header_is(line, "transfer-encoding") || header_is(line, "expect")) return 400;
        line = end+2;
    }
    if (!auth) return 401;
    if (chat != (size > 0)) return 400;
    size_t have = used-(body-buf);
    if (have > size) return 400;
    while (have < size) {
        ssize_t n = transfer(fd, body+have, size-have, false, start);
        if (n <= 0) return 400;
        have += n;
    }
    if (memchr(body, 0, size)) return 400;
    body[size] = 0;
    reply->len = 0;
    if (!stop) {
        int rc = generate(state, chat ? body : NULL, reply);
        if (rc) return rc;
    }
    respond(fd, 200, reply->text, reply->len);
    return stop ? -1 : 0;
}

int ps5_serve(const ps5_config *cfg, ps5_generate generate, void *state) {
    int server = socket(AF_INET, SOCK_STREAM, 0);
    if (server < 0) {
        Q36_PS5_LOG("q36-ps5: socket error %d\n", errno);
        return 1;
    }
    int one = 1, rc = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr = {.sin_family=AF_INET, .sin_port=htons(cfg->port)};
#ifdef __FreeBSD__
    addr.sin_len = sizeof(addr);
#endif
    if (cfg->loopback) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ps5_reply reply = {.text=malloc(PS5_REPLY_MAX+1)};
    if (!reply.text || bind(server, (struct sockaddr *)&addr, sizeof(addr)) || listen(server, 4)) {
        Q36_PS5_LOG("q36-ps5: listen error %d\n", errno);
        goto done;
    }
    Q36_PS5_LOG("q36-ps5: HTTP ready on port %d, %s, one shared conversation\n",
                cfg->port, cfg->loopback ? "loopback" : "LAN");
#ifdef Q36_PS5_UI
    if (cfg->ui) ps5_ui_server_ready(cfg);
#endif
    for (;;) {
#ifdef Q36_PS5_UI
        if (cfg->ui) {
            if (ps5_ui_server_stop()) { rc=0; break; }
            if (server>=FD_SETSIZE) break;
            fd_set read_set;
            FD_ZERO(&read_set);
            FD_SET(server,&read_set);
            struct timeval timeout={.tv_usec=25000};
            int n=select(server+1,&read_set,NULL,NULL,&timeout);
            if (!n || (n<0 && errno==EINTR)) continue;
            if (n<0) break;
        }
#endif
        int fd = accept(server, NULL, NULL);
        if (fd < 0 && errno == EINTR) continue;
        if (fd < 0) break;
        int status = request(fd, cfg->key, generate, state, &reply);
        if (status==499) { close(fd); rc=0; break; }
        if (status > 0) {
            const char *msg = status == 401 ? "Check the access key." :
                              status == 413 ? "Shorten the message or start a new chat." :
                              status == 500 ? "Generation failed." : "Invalid request.";
            respond(fd, status, msg, strlen(msg));
        }
        close(fd);
        if (status < 0) { rc = 0; break; }
    }
done:
    free(reply.text);
    close(server);
    return rc;
}
