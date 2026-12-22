#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { PS5_PROMPT_MAX = 16384, PS5_REPLY_MAX = 1<<20 };
enum { PS5_UI_AUTO=-1, PS5_UI_OFF, PS5_UI_MENU, PS5_UI_AGENT };

typedef struct {
    const char *directory;
    char model[1024], key[97];
    int ctx, tokens, think, mtp, warmup, cache, tune, validate, port, loopback, ui;
    uint64_t start_ms;
} ps5_config;

typedef struct {
    char *text;
    size_t len;
} ps5_reply;

typedef int (*ps5_generate)(void *state, const char *prompt, ps5_reply *reply);

uint64_t ps5_now_ms(void);
bool ps5_write(int fd, const void *buf, size_t size);
int ps5_run(const ps5_config *cfg, const char *prompt);
int ps5_serve(const ps5_config *cfg, ps5_generate generate, void *state);
