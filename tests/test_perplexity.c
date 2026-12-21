/* Run the real CLI parser and scorer against a byte sequence. The fixture
 * checks every prefill, target and decode, including across short windows. */
#define main q36_cli_main
#define q36_tokenize_text fixture_tokenize
#define q36_session_create fixture_create
#define q36_session_invalidate fixture_reset
#define q36_session_sync fixture_sync
#define q36_session_eval fixture_eval
#define q36_session_token_logprob fixture_logprob
#define q36_session_set_directional_steering_ffn fixture_steering
#define q36_session_free fixture_free
#include "../q36_cli.c"
#undef main
#include <assert.h>

struct q36_session {
    int capacity, scored, position;
};

static q36_tokens input;

void fixture_tokenize(q36_engine *e, const char *text, q36_tokens *out) {
    (void)e;
    for (; *text; text++) q36_tokens_push(out, (unsigned char)*text);
    input = *out;
}

int fixture_create(q36_session **out, q36_engine *e, int ctx) {
    (void)e;
    *out = calloc(1, sizeof(**out));
    (*out)->capacity = ctx;
    return 0;
}

void fixture_reset(q36_session *s) {
    assert(s->position == s->capacity - 1);
    s->position = 0;
}

int fixture_steering(q36_session *s, float scale) {
    (void)s;
    (void)scale;
    return 0;
}

int fixture_sync(q36_session *s, const q36_tokens *p, char *err, size_t len) {
    (void)err;
    (void)len;
    assert(!s->position && p->len == 32);
    assert(!memcmp(p->v, input.v + s->scored, 32 * sizeof(int)));
    s->position = p->len;
    return 0;
}

bool fixture_logprob(q36_session *s, int token, double *logprob) {
    assert(s->position == 32 + s->scored % (s->capacity - 32));
    assert(32 + s->scored < input.len && token == input.v[32 + s->scored]);
    s->scored++;
    *logprob = -token / 64.0;
    return token != 255;
}

int fixture_eval(q36_session *s, int token, char *err, size_t len) {
    (void)err;
    (void)len;
    assert(token == input.v[31 + s->scored]);
    s->position++;
    assert(s->position < s->capacity);
    return 0;
}

void fixture_free(q36_session *s) {
    free(s);
}

int main(int argc, char **argv) {
    cli_config cfg = parse_options(argc, argv);
    assert(cfg.gen.perplexity_file);
    return run_perplexity_file(NULL, &cfg);
}
