#pragma once

#include "service.h"

enum { SCREEN_W = 1920, SCREEN_H = 1080 };
enum {
    OPTIONS = 8, UP = 16, RIGHT = 32, DOWN = 64, LEFT = 128,
    L2 = 256, R2 = 512, L1 = 1024, R1 = 2048,
    TRIANGLE = 4096, CIRCLE = 8192, CROSS = 16384, SQUARE = 32768
};

bool ps5_video_open(void);
bool ps5_present(const uint32_t *pixels);
void ps5_video_close(void);
unsigned ps5_buttons(void);

bool ps5_ui_open(const ps5_config *cfg);
bool ps5_ui_start(void);
void ps5_ui_close(void);
void ps5_ui_error(const char *message);
void ps5_ui_loading(const char *message, unsigned done, unsigned total);
int ps5_ui_session(const char *prompt, ps5_generate generate,
                   void *state, ps5_reply *reply);
bool ps5_ui_agent(void);
void ps5_ui_tool(const char *action, const char *name);
bool ps5_ui_review(const char *file, const char *text, bool replacing);
bool ps5_ui_stream(const ps5_reply *reply, unsigned tokens, uint64_t elapsed);
bool ps5_ui_server_stop(void);
void ps5_ui_server_ready(const ps5_config *cfg);

extern const char ps5_agent_system[];
enum { PS5_FILE_MAX=8192 };
enum { PS5_AGENT_TEXT, PS5_AGENT_RESULT, PS5_AGENT_DECLINED };
bool ps5_agent_pending(const char *text);
int ps5_agent_call(const char *directory, char *response, char *result, size_t cap);
