#define Q36_AGENT_TEST
#define Q36_AGENT_TEST_NO_MAIN
#include "../q36_agent.c"
#include <sys/resource.h>

static void test_tool_arg(agent_tool_call *call, const char *name, const char *value) {
    agent_tool_call_add_arg(call, name, value, strlen(value));
}

static void test_muse_history(void) {
    const char *text="<|begin_of_text|><|start|>system<|message|>rules<|eot|>"
        "<|start|>user<|message|>Find the code<|eot|>"
        "<|start|>assistant to=self<|message|>private<|eom|>"
        "<|start|>assistant to=read<|message|><atem:function_calls>"
        "<atem:invoke name=\"read\"></atem:invoke></atem:function_calls><|eot|>"
        "<|start|>tool read<|message|>Ticket 52<|eot|>"
        "<|start|>assistant to=user<|message|>52<|eot|>"
        "<|start|>assistant to=self<|message|>interrupted";
    char *title=agent_session_title_from_text(text,strlen(text),0);
    AGENT_TEST_ASSERT(!strcmp(title,"Find the code"));
    free(title);
    size_t len;
    char *history=agent_muse_history(text,&len);
    AGENT_TEST_ASSERT(len==strlen(history) && strstr(history,"<|im_start|>user\nFind the code"));
    AGENT_TEST_ASSERT(strstr(history,"<function=read>") && strstr(history,"Ticket 52"));
    AGENT_TEST_ASSERT(strstr(history,"assistant\n52") && !strstr(history,"private") &&
                      !strstr(history,"interrupted") && !strstr(history,"rules"));
    free(history);
}

static void test_inkling_tool_loop(void) {
    agent_tool_step recent[6] = {0}, read = {0}, search = {0};
    agent_tool_call call = {.name = "read"};
    agent_tool_step_key(&read, &call);
    agent_tool_step_result(&read, "Release code: XS9");
    recent[5] = read;
    AGENT_TEST_ASSERT(!agent_tool_loop(recent, &read));
    recent[4] = read;
    agent_tool_step changed = read;
    strcpy(changed.reply,"different reasoning");
    AGENT_TEST_ASSERT(!agent_tool_loop(recent,&changed));
    AGENT_TEST_ASSERT(agent_tool_loop(recent, &read));
    agent_tool_step_result(&recent[5], "Release code: XS10");
    AGENT_TEST_ASSERT(!agent_tool_loop(recent, &read));

    call.name = "search";
    agent_tool_step_key(&search, &call);
    agent_tool_step_result(&search, "No matches");
    recent[2] = recent[4] = read;
    recent[3] = recent[5] = search;
    AGENT_TEST_ASSERT(agent_tool_loop(recent, &read));
    AGENT_TEST_ASSERT(!agent_tool_loop(recent, &search));

    agent_tool_step a = {0}, b = {0};
    agent_tool_step_result(&a, "Tool result 1 (bash):\nbash job=1 pid=10 status=done elapsed_sec=0.1 timed_out=0\nexit_status=1\n");
    agent_tool_step_result(&b, "Tool result 1 (bash):\nbash job=2 pid=11 status=done elapsed_sec=0.2 timed_out=0\nexit_status=1\n");
    AGENT_TEST_ASSERT(a.result[0] && !strcmp(a.result, b.result));
    agent_tool_step_result(&b, "Tool result 1 (bash):\nbash job=3 pid=12 status=done elapsed_sec=0.3 timed_out=1\nexit_status=1\n");
    AGENT_TEST_ASSERT(strcmp(a.result, b.result));
}

static int test_write_file(const char *path, const char *data, size_t len,
                           char *err, size_t errlen) {
    return agent_replace_file(path, data, len, NULL, 0, err, errlen);
}

static void test_atomic_file_tools(void) {
    char dir[] = "/tmp/q36-agent-files-XXXXXX";
    AGENT_TEST_ASSERT(mkdtemp(dir) != NULL);
    char path[PATH_MAX], linkpath[PATH_MAX], err[256];
    snprintf(path, sizeof(path), "%s/file", dir);
    snprintf(linkpath, sizeof(linkpath), "%s/link", dir);
    char original[4096];
    memset(original, 'x', sizeof(original));
    AGENT_TEST_ASSERT(test_write_file(path, original, sizeof(original), err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(chmod(path, 0751) == 0);
#ifdef __APPLE__
    AGENT_TEST_ASSERT(setxattr(path, "com.q36.agent-test", "keep", 4, 0, 0) == 0);
#elif defined(__linux__)
    AGENT_TEST_ASSERT(setxattr(path, "user.q36-agent-test", "keep", 4, 0) == 0);
#endif

    pid_t child = fork();
    AGENT_TEST_ASSERT(child >= 0);
    if (child == 0) {
        signal(SIGXFSZ, SIG_IGN);
        struct rlimit limit = {64, 64};
        if (setrlimit(RLIMIT_FSIZE, &limit)) _exit(2);
        int rc = agent_replace_file(path, original, sizeof(original),
                                     original, sizeof(original), err, sizeof(err));
        _exit(rc == -1 ? 0 : 3);
    }
    int status = 0;
    if (child > 0) waitpid(child, &status, 0);
    AGENT_TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    char *data = NULL;
    size_t len = 0;
    AGENT_TEST_ASSERT(agent_read_file_bytes(path, &data, &len, err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(len == sizeof(original) && !memcmp(data, original, len));
    free(data);
    AGENT_TEST_ASSERT(agent_replace_file(path, "bad", 3, "stale", 5, err, sizeof(err)) == -1);
    AGENT_TEST_ASSERT(strstr(err, "changed") != NULL);

    AGENT_TEST_ASSERT(symlink("file", linkpath) == 0);
    AGENT_TEST_ASSERT(test_write_file(linkpath, "new", 3, err, sizeof(err)) == 0);
    struct stat st;
    AGENT_TEST_ASSERT(lstat(linkpath, &st) == 0 && S_ISLNK(st.st_mode));
    AGENT_TEST_ASSERT(stat(path, &st) == 0 && (st.st_mode & 0777) == 0751);
    AGENT_TEST_ASSERT(st.st_uid == getuid());
#ifdef __APPLE__
    char attribute[16];
    AGENT_TEST_ASSERT(getxattr(path, "com.q36.agent-test", attribute, sizeof(attribute), 0, 0) == 4);
    AGENT_TEST_ASSERT(!memcmp(attribute, "keep", 4));
#elif defined(__linux__)
    char attribute[16];
    AGENT_TEST_ASSERT(getxattr(path, "user.q36-agent-test", attribute, sizeof(attribute)) == 4);
    AGENT_TEST_ASSERT(!memcmp(attribute, "keep", 4));
#endif
    AGENT_TEST_ASSERT(agent_read_file_bytes(path, &data, &len, err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(len == 3 && !memcmp(data, "new", 3));
    free(data);
    unlink(linkpath);
    AGENT_TEST_ASSERT(link(path, linkpath) == 0);
    AGENT_TEST_ASSERT(test_write_file(path, "bad", 3, err, sizeof(err)) == -1);
    AGENT_TEST_ASSERT(strstr(err, "hard-linked") != NULL);
    unlink(linkpath);
    const char *input[] = {"x", "x", "x", "x\n", "x\n\n", ""};
    const char *flag[] = {NULL, "false", "true", "true", "true", "true"};
    const char *want[] = {"x", "x", "x\n", "x\n", "x\n\n", "\n"};
    for (size_t i = 0; i < sizeof(input)/sizeof(*input); i++) {
        agent_tool_call call = {0};
        test_tool_arg(&call, "path", path);
        if (flag[i]) test_tool_arg(&call, "final_newline", flag[i]);
        test_tool_arg(&call, "content", input[i]);
        char *result = agent_tool_write(NULL, &call);
        AGENT_TEST_ASSERT(!strncmp(result, "Wrote ", 6));
        free(result);
        agent_tool_call_free(&call);
        AGENT_TEST_ASSERT(agent_read_file_bytes(path, &data, &len, err, sizeof(err)) == 0);
        AGENT_TEST_ASSERT(len == strlen(want[i]) && !memcmp(data, want[i], len));
        free(data);
    }
    unlink(path);
    /* Failed replacements must not leave temporary files behind. */
    AGENT_TEST_ASSERT(rmdir(dir) == 0);

    const char *match = NULL;
    size_t match_len = 0;
    bool anchored = true;
    AGENT_TEST_ASSERT(agent_edit_find_old_span("literal [upto] text", 19,
                         "[upto]", false, &match, &match_len, &anchored, err, sizeof(err)));
    AGENT_TEST_ASSERT(!anchored && match_len == 6 && !memcmp(match, "[upto]", 6));
}

static void test_edit_indent_feedback(void) {
    const char *data = "def f():\n    return 1\n";
    const char *match = NULL;
    size_t match_len = 0;
    bool anchored = false;
    char err[256] = {0};
    AGENT_TEST_ASSERT(!agent_edit_find_old_span(data, strlen(data),
        "def f():\n  return 1\n", false, &match, &match_len, &anchored, err, sizeof(err)));
    AGENT_TEST_ASSERT(match == NULL && strstr(err, "File line 2 has 4 leading spaces and 0 tabs"));
    AGENT_TEST_ASSERT(strstr(err, "old has 2 spaces and 0 tabs") && strstr(err, "raw=true"));
    AGENT_TEST_ASSERT(agent_edit_find_old_span(data, strlen(data), data, false,
        &match, &match_len, &anchored, err, sizeof(err)));
    AGENT_TEST_ASSERT(match == data && match_len == strlen(data));
    data = "\treturn 1\n";
    AGENT_TEST_ASSERT(!agent_edit_find_old_span(data, strlen(data), "  return 1\n", false,
        &match, &match_len, &anchored, err, sizeof(err)));
    AGENT_TEST_ASSERT(strstr(err, "0 leading spaces and 1 tabs"));
    data = "def f():\n    return 1\n\ndef g():\n\treturn 1\n";
    AGENT_TEST_ASSERT(!agent_edit_find_old_span(data, strlen(data), "\n  return 1\n", false,
        &match, &match_len, &anchored, err, sizeof(err)));
    AGENT_TEST_ASSERT(!strcmp(err, "old text anchor not found"));
}

static void test_streaming_file_tools(void) {
    char path[] = "/tmp/q36-agent-read-XXXXXX";
    int fd = mkstemp(path);
    AGENT_TEST_ASSERT(fd >= 0);
    FILE *fp = fdopen(fd, "wb");
    /* Larger than the old whole-file cap, with matches at both ends. */
    fputs("needle first\r\n", fp);
    for (int i = 0; i < 1024 * 1024; i++) fputs("0123456789abcdef\n", fp);
    fputs("needle last\r", fp);
    fclose(fp);
    agent_worker w = {0};
    char *text = agent_read_range(&w, path, 1, 1, false, false, true);
    AGENT_TEST_ASSERT(strstr(text, "needle first") && w.more_valid);
    AGENT_TEST_ASSERT(w.more_next_line == 2 && w.more_byte_offset == 14);
    free(text);
    agent_tool_call more = {0};
    test_tool_arg(&more, "count", "1");
    text = agent_tool_more(&w, &more);
    AGENT_TEST_ASSERT(strstr(text, "2 0123456789abcdef"));
    free(text);
    agent_tool_call_free(&more);

    agent_tool_call call = {0};
    test_tool_arg(&call, "path", path);
    test_tool_arg(&call, "query", "needle");
    char linkpath[PATH_MAX];
    snprintf(linkpath, sizeof(linkpath), "%s-link", path);
    AGENT_TEST_ASSERT(symlink(path, linkpath) == 0);
    agent_tool_call linked = {0};
    test_tool_arg(&linked, "path", linkpath);
    test_tool_arg(&linked, "query", "needle");
    text = agent_tool_search(&w, &linked);
    AGENT_TEST_ASSERT(strstr(text, "2 matches") && strstr(text, "needle last"));
    free(text);
    agent_tool_call_free(&linked);
    unlink(linkpath);
    text = agent_tool_search(&w, &call);
    AGENT_TEST_ASSERT(strstr(text, "2 matches") && strstr(text, "needle last"));
    free(text);
    test_tool_arg(&call, "mode", "regexp");
    text = agent_tool_search(&w, &call);
    AGENT_TEST_ASSERT(strstr(text, "Tool error:"));
    free(text);
    agent_tool_call_free(&call);

    fp = fopen(path, "wb");
    for (int i = 0; i < 256 * 1024; i++) fputc('x', fp);
    fclose(fp);
    size_t total = 0;
    text = agent_read_range(&w, path, 1, 1, false, true, true);
    do {
        size_t n = strspn(text, "x");
        total += n;
        AGENT_TEST_ASSERT(n > 0 && n < AGENT_TOOL_MAX_BYTES);
        if (w.more_valid) AGENT_TEST_ASSERT(strstr(text, "Read truncated") != NULL);
        free(text);
        if (!w.more_valid) break;
        text = agent_tool_more(&w, &more);
    } while (total < 512 * 1024);
    AGENT_TEST_ASSERT(total == 256 * 1024 && !w.more_valid);
    text = agent_read_range(&w, path, 1, INT_MAX, true, true, true);
    AGENT_TEST_ASSERT(strstr(text, "Tool error: whole read") && !w.more_valid);
    free(text);
    fp = fopen(path, "wb");
    for (int i = 0; i < 256 * 1024; i++) fputc(0x80, fp);
    fclose(fp);
    text = agent_read_range(&w, path, 1, 1, false, true, true);
    AGENT_TEST_ASSERT(strlen(text) < AGENT_TOOL_MAX_BYTES && w.more_valid);
    free(text);
    unlink(path);
    AGENT_TEST_ASSERT(mkfifo(path, 0600) == 0);
    double started = now_sec();
    text = agent_read_range(&w, path, 1, 1, false, false, true);
    AGENT_TEST_ASSERT(strstr(text, "Tool error:") && now_sec() - started < 0.5);
    free(text);
    unlink(path);
    test_tool_arg(&call, "path", path);
    test_tool_arg(&call, "query", "needle");
    text = agent_tool_search(&w, &call);
    AGENT_TEST_ASSERT(strstr(text, "Tool error:"));
    free(text);
    agent_tool_call_free(&call);

    agent_buf b = {0};
    char *large = xmalloc(200000);
    memset(large, 'q', 200000);
    agent_buf_append(&b, large, 200000);
    text = agent_buf_take(&b);
    AGENT_TEST_ASSERT(strlen(text) == 200000);
    free(text);
    b.limit = 100;
    agent_buf_append(&b, large, 200000);
    text = agent_buf_take(&b);
    AGENT_TEST_ASSERT(strstr(text, "Output truncated") != NULL);
    free(large);
    free(text);
    b.limit = 3;
    agent_buf_puts(&b, "a\xe4\xb8\xad" "b");
    text = agent_buf_take(&b);
    AGENT_TEST_ASSERT(!strncmp(text, "a\n[Output truncated", 19));
    free(text);
}

static void test_background_jobs(void) {
    agent_worker w = {0};
    pthread_mutex_init(&w.mu, NULL);
    w.wake_fd[0] = w.wake_fd[1] = -1;
    char err[256], marker[] = "/tmp/q36-agent-deadline-XXXXXX";
    int fd = mkstemp(marker);
    close(fd);
    unlink(marker);
    char cmd[PATH_MAX + 128];
    snprintf(cmd, sizeof(cmd), "sleep 2; printf late > %s", marker);
    agent_bash_job *job = agent_bash_start(&w, cmd, 1, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    /* Deliberately no status polling: this stands in for model generation. */
    usleep(2400000);
    AGENT_TEST_ASSERT(access(marker, F_OK) != 0);
    bool finished = false;
    char *obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "timed_out=1"));
    free(obs);
    unlink(job->path);
    agent_bash_remove_job(&w, job);

    job = agent_bash_start(&w, "(sleep 0.1; printf descendant-output) &", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    usleep(350000);
    obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "descendant-output"));
    free(obs);
    unlink(job->path);
    agent_bash_remove_job(&w, job);

    job = agent_bash_start(&w, "head -c 2097152 /dev/zero | tr '\\000' x", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    usleep(900000);
    obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "exit_status=0"));
    AGENT_TEST_ASSERT(job->bytes == 2097152);
    free(obs);
    obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(strlen(obs) < AGENT_BASH_TAIL_BYTES + 2048);
    free(obs);
    unlink(job->path);
    agent_bash_remove_job(&w, job);

    job = agent_bash_start(&w, "sleep 0.3; printf completed", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    char output_path[PATH_MAX];
    snprintf(output_path, sizeof(output_path), "%s", job->path);
    agent_tool_call call = {.name = xstrdup("bash_status")};
    char id[32];
    snprintf(id, sizeof(id), "%d", job->id);
    test_tool_arg(&call, "job", id);
    test_tool_arg(&call, "refresh_sec", "1");
    double start = now_sec();
    obs = agent_execute_tool_call(&w, &call);
    AGENT_TEST_ASSERT(now_sec() - start >= 0.2);
    AGENT_TEST_ASSERT(strstr(obs, "status=done") && strstr(obs, "completed"));
    AGENT_TEST_ASSERT(w.bash_jobs == NULL);
    free(obs);
    agent_tool_call_free(&call);
    unlink(output_path);

    /* Two monitors must make progress together, and stopping one must neither
     * block shutdown nor kill the other job's process group. */
    job = agent_bash_start(&w, "sleep 30", 60, err, sizeof(err));
    agent_bash_job *other = agent_bash_start(&w, "sleep 0.2; printf independent", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job && other);
    if (!job || !other) goto done;
    start = now_sec();
    agent_bash_signal(job, SIGKILL);
    unlink(job->path);
    agent_bash_remove_job(&w, job);
    AGENT_TEST_ASSERT(now_sec() - start < 2);
    while (agent_bash_is_running(other) && now_sec() - start < 3) usleep(10000);
    obs = agent_bash_observation(other, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "exit_status=0") && strstr(obs, "independent"));
    free(obs);
    unlink(other->path);
    agent_bash_remove_job(&w, other);
done:
    agent_bash_jobs_free(&w);
    unlink(marker);
    free(w.out);
    pthread_mutex_destroy(&w.mu);
}

static void test_shell_terminal_controls(void) {
    const char malicious[] = "before\x1b[2Jafter\x1b[H!\x1b]52;c;secret\a"
                             "\x1bPdata\x1b\\\x1b[31mred\x1b[0m\b\n";
    char *safe = agent_terminal_safe_text(malicious, sizeof(malicious) - 1);
    AGENT_TEST_ASSERT(!strcmp(safe, "beforeafter!\x1b[31mred\x1b[0m\\x08\n"));
    free(safe);
    const char c1[] = "\xe4\xb8\xad\xc2\x9b" "2J\x9b" "2J";
    safe = agent_terminal_safe_text(c1, sizeof(c1) - 1);
    AGENT_TEST_ASSERT(!strcmp(safe, "\xe4\xb8\xad\\xc2\\x9b2J\\x9b2J"));
    free(safe);
    for (size_t i = 0; i < sizeof(malicious); i++) {
        safe = agent_terminal_safe_text(malicious, i);
        AGENT_TEST_ASSERT(!strstr(safe, "\x1b[2J") && !strstr(safe, "\x1b]52"));
        free(safe);
    }
}

static const char *test_output_dir;

static void test_fixture(const char *name, const char *data, size_t len) {
    if (!test_output_dir) return;
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/%s", test_output_dir, name);
    FILE *fp = fopen(path, "wb");
    AGENT_TEST_ASSERT(fp != NULL);
    if (!fp) return;
    AGENT_TEST_ASSERT(fwrite(data, 1, len, fp) == len);
    AGENT_TEST_ASSERT(fclose(fp) == 0);
}

static void test_completion(const char *text, linenoiseCompletions *completions) {
    (void)text;
    linenoiseAddCompletion(completions, "example");
}

static void test_fragmented_terminal_input(void) {
    int input[2];
    AGENT_TEST_ASSERT(pipe(input) == 0);
    fcntl(input[0], F_SETFL, O_NONBLOCK);
    FILE *sink = tmpfile();
    AGENT_TEST_ASSERT(sink != NULL);
    if (!sink) { close(input[0]); close(input[1]); return; }
    setenv("LINENOISE_ASSUME_TTY", "1", 1);
    struct linenoiseState l = {0};
    char buffer[1024] = "";
    l.ifd = input[0]; l.ofd = fileno(sink);
    l.buf = buffer; l.buflen = sizeof(buffer) - 1;
    l.cols = 80; l.prompt = "";
    const char *samples[] = {"\xc3\xa9", "\xe4\xb8\xad", "\xf0\x9f\x98\x80"};
    for (size_t s = 0; s < sizeof(samples)/sizeof(samples[0]); s++) {
        const char *sample = samples[s];
        for (size_t split = 1; split < strlen(sample); split++) {
            linenoiseEditClear(&l);
            for (size_t i = 0; i < split; i++)
                AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, sample[i]) == linenoiseEditMore);
            AGENT_TEST_ASSERT(l.len == 0);
            AGENT_TEST_ASSERT(linenoiseEditFeed(&l) == linenoiseEditMore);
            AGENT_TEST_ASSERT(l.len == 0);
            for (size_t i = split; i < strlen(sample); i++)
                AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, sample[i]) == linenoiseEditMore);
            AGENT_TEST_ASSERT(!strcmp(l.buf, sample));
        }
    }
    linenoiseEditClear(&l);
    const char sequence[] = "ab\x1b[DZ\x1b[3~\x1b[H!";
    for (size_t i = 0; i < sizeof(sequence) - 1; i++) {
        AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, sequence[i]) == linenoiseEditMore);
        AGENT_TEST_ASSERT(linenoiseEditFeed(&l) == linenoiseEditMore);
    }
    AGENT_TEST_ASSERT(!strcmp(l.buf, "!aZ"));
    linenoiseEditClear(&l);
    const char paste[] = "\x1b[200~one\r\n\xe4\xb8\xad\nthree\x1b[201~";
    for (size_t i = 0; i < sizeof(paste) - 1; i++) {
        AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, paste[i]) == linenoiseEditMore);
        AGENT_TEST_ASSERT(linenoiseEditFeed(&l) == linenoiseEditMore);
        if (i < sizeof(paste) - 2) AGENT_TEST_ASSERT(l.len == 0);
    }
    AGENT_TEST_ASSERT(!strcmp(l.buf, "one\n\xe4\xb8\xad\nthree"));
    linenoiseEditClear(&l);
    linenoiseEditFeedByte(&l, '\xe4');
    linenoiseEditFeedByte(&l, 'X');
    AGENT_TEST_ASSERT(!strcmp(l.buf, "\xef\xbf\xbdX"));
    linenoiseEditClear(&l);
    const char invalid_paste[] = "\x1b[200~bad\xe4\x1b[201~";
    for (size_t i = 0; i < sizeof(invalid_paste) - 1; i++)
        AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, invalid_paste[i]) == linenoiseEditMore);
    AGENT_TEST_ASSERT(l.len == 0 && !l.paste_active);
    linenoiseSetCompletionCallback(test_completion);
    linenoiseEditFeedByte(&l, 'e');
    linenoiseEditFeedByte(&l, '\t');
    AGENT_TEST_ASSERT(l.in_completion);
    linenoiseEditFeedByte(&l, '\x1b');
    AGENT_TEST_ASSERT(!l.in_completion && !strcmp(l.buf, "e"));
    linenoiseEditFeedByte(&l, '[');
    linenoiseEditFeedByte(&l, 'D');
    AGENT_TEST_ASSERT(l.pos == 0);
    linenoiseEditClear(&l);
    linenoiseEditFeedByte(&l, '\t');
    const char unicode[] = "\xe4\xb8\xad";
    for (size_t i = 0; i < sizeof(unicode) - 1; i++) linenoiseEditFeedByte(&l, unicode[i]);
    AGENT_TEST_ASSERT(!l.in_completion && !strcmp(l.buf, "example\xe4\xb8\xad"));
    linenoiseEditClear(&l);
    l.buflen = 3;
    linenoiseEditFeedByte(&l, 'e');
    linenoiseEditFeedByte(&l, '\t');
    linenoiseEditFeedByte(&l, ' ');
    AGENT_TEST_ASSERT(!l.in_completion && !strcmp(l.buf, "e") && l.len == 1);
    l.buflen = sizeof(buffer) - 1;
    linenoiseSetCompletionCallback(NULL);
    free(l.queued_input);
    free(l.paste_buf);
    close(input[0]); close(input[1]); fclose(sink);
    unsetenv("LINENOISE_ASSUME_TTY");
}

static void test_markdown_literals(void) {
    const char *input[] = {"Use *.c files.", "The literal is \\*.", "An unmatched `tick",
                          "**bold** and *italic* and `code`.", "``a ` b``", "*unclosed",
                          "* list item\n", "trailing \\", "**unclosed", "`a``", "\\`literal\\`",
                          "> **Hint:** Check `errno`.\n"};
    const char *expected[] = {"Use *.c files.", "The literal is *.", "An unmatched `tick",
                             "bold and italic and code.", "a ` b", "*unclosed",
                             "* list item\n", "trailing \\", "**unclosed", "`a``", "`literal`",
                             "> Hint: Check errno.\n"};
    for (size_t i = 0; i < sizeof(input)/sizeof(input[0]); i++) {
        agent_tail_capture capture = {.cap = 16384};
        agent_token_renderer r = {.capture = &capture, .format_markdown = true};
        for (size_t j = 0; j < strlen(input[i]); j++) renderer_markdown_feed(&r, input[i][j]);
        renderer_markdown_finish(&r);
        renderer_flush_utf8(&r);
        size_t len;
        char *out = agent_tail_capture_take(&capture, &len);
        AGENT_TEST_ASSERT(!strcmp(out, expected[i]));
        if (strcmp(out, expected[i])) fprintf(stderr, "markdown: %s => %s\n", input[i], out);
        free(out);
    }
    agent_tail_capture capture = {.cap = 20000};
    agent_token_renderer r = {.capture = &capture, .format_markdown = true};
    renderer_markdown_feed(&r, '*');
    for (int i = 0; i < 8192; i++) renderer_markdown_feed(&r, 'x');
    renderer_markdown_finish(&r);
    size_t len;
    char *out = agent_tail_capture_take(&capture, &len);
    AGENT_TEST_ASSERT(len == 8193 && out[0] == '*');
    free(out);
}

static void test_unicode_output_and_footer(void) {
    agent_editor ed = {0};
    ed.edit.cols = 80;
    char ascii[78];
    memset(ascii, 'a', sizeof(ascii));
    editor_note_output(&ed, ascii, sizeof(ascii));
    editor_note_output(&ed, "\xe4", 1);
    AGENT_TEST_ASSERT(ed.output_col == 78 && ed.output_utf8_len == 1);
    editor_note_output(&ed, "\xb8\xad", 2);
    AGENT_TEST_ASSERT(ed.output_col == 0 && ed.output_pending_wrap);
    editor_note_output(&ed, "\xcc\x81", 2);
    AGENT_TEST_ASSERT(ed.output_col == 0 && ed.output_pending_wrap);
    editor_note_output(&ed, "x", 1);
    AGENT_TEST_ASSERT(ed.output_col == 1 && !ed.output_pending_wrap);
    editor_note_output(&ed, "\r", 1);
    AGENT_TEST_ASSERT(ed.output_col == 0 && !ed.output_pending_wrap);
    const char family[] = "\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x92\xbb";
    for (size_t i = 0; i < sizeof(family) - 1; i++) editor_note_output(&ed, family + i, 1);
    AGENT_TEST_ASSERT(ed.output_col == 2);
    int width;
    AGENT_TEST_ASSERT(linenoiseNextGrapheme(family, sizeof(family) - 1, &width) == sizeof(family) - 1 && width == 2);
    const char flag[] = "\xf0\x9f\x87\xae\xf0\x9f\x87\xb9";
    AGENT_TEST_ASSERT(linenoiseNextGrapheme(flag, sizeof(flag) - 1, &width) == sizeof(flag) - 1 && width == 2);
    editor_note_output(&ed, flag, sizeof(flag) - 1);
    AGENT_TEST_ASSERT(ed.output_col == 4);
    editor_note_output(&ed, "\x1b[", 2);
    AGENT_TEST_ASSERT(ed.output_escape == 2);
    editor_note_output(&ed, "31mX", 4);
    AGENT_TEST_ASSERT(ed.output_col == 5 && !ed.output_escape);

    agent_prompt_queue q = {0};
    char queued[181];
    for (int i = 0; i < 60; i++) memcpy(queued + i * 3, "\xe4\xb8\xad", 3);
    queued[180] = 0;
    agent_prompt_queue_push(&q, queued);
    agent_status st = {0};
    char footer[4096];
    build_footer_text(&st, &q, 40, footer, sizeof(footer));
    test_fixture("queue-footer.txt", footer, strlen(footer));
    for (size_t pos = 0; pos < strlen(footer);) {
        uint32_t cp;
        size_t n = linenoiseUtf8Decode(footer + pos, strlen(footer) - pos, &cp);
        AGENT_TEST_ASSERT(n && cp != 0xfffd);
        if (!n) break;
        pos += n;
    }
    agent_prompt_queue_free(&q);
}

static void test_footer_only_updates(void) {
    FILE *sink = tmpfile();
    AGENT_TEST_ASSERT(sink != NULL);
    if (!sink) return;
    int saved = dup(STDOUT_FILENO);
    dup2(fileno(sink), STDOUT_FILENO);
    agent_editor ed = {.active = true, .scroll_region = true, .term_rows = 24,
                       .term_cols = 80, .output_bottom = 22, .prompt_row = 23};
    snprintf(ed.prompt, sizeof(ed.prompt), "q36-agent> ");
    snprintf(ed.status, sizeof(ed.status), "generation 0");
    char buffer[] = "draft";
    ed.edit = (struct linenoiseState){.ifd = -1, .ofd = STDOUT_FILENO,
        .buf = buffer, .buflen = sizeof(buffer), .len = 5, .pos = 5, .oldpos = 5,
        .prompt = ed.prompt, .plen = strlen(ed.prompt), .cols = 80,
        .oldrows = 1, .oldstatusrows = 1, .oldrpos = 1,
        .screen_cursor_row = 23, .screen_cursor_col = 17};
    linenoiseEditSetStatus(&ed.edit, ed.status, "", "");
    const char initial[] = "\x1b[23;1Hq36-agent> draft\r\ngeneration 0\x1b[23;17H";
    write_all(STDOUT_FILENO, initial, sizeof(initial) - 1);
    editor_set_prompt_status(&ed, ed.prompt, "generation 1");
    off_t first = lseek(STDOUT_FILENO, 0, SEEK_CUR);
    editor_set_prompt_status(&ed, ed.prompt, "generation 2");
    AGENT_TEST_ASSERT(lseek(STDOUT_FILENO, 0, SEEK_CUR) == first && ed.status_dirty);
    ed.last_prompt_redraw_time -= 1;
    editor_set_prompt_status(&ed, ed.prompt, "generation 2");
    AGENT_TEST_ASSERT(!ed.status_dirty);
    editor_set_prompt_status(&ed, ed.prompt, "done");
    editor_flush_prompt_status(&ed, true);
    AGENT_TEST_ASSERT(!ed.status_dirty && !strcmp(buffer, "draft"));
    dup2(saved, STDOUT_FILENO);
    close(saved);
    fseek(sink, 0, SEEK_END);
    size_t len = (size_t)ftell(sink);
    rewind(sink);
    char *text = xmalloc(len + 1);
    AGENT_TEST_ASSERT(fread(text, 1, len, sink) == len);
    text[len] = 0;
    AGENT_TEST_ASSERT(strstr(text, "\x1b[?2026h") && !strstr(text, "\x1b[0K"));
    test_fixture("status.ansi", text, len);
    free(text);
    free(ed.edit.status); free(ed.edit.status_start); free(ed.edit.status_end);
    fclose(sink);
}

static int test_terminal_driver(void) {
    agent_editor ed = {0};
    linenoiseSetMultiLine(1);
    if (editor_start(&ed, "q36-agent> ", "ready", NULL)) return 2;
    double start = now_sec(), next = start;
    char *answer = NULL;
    unsigned tick = 0;
    while (now_sec() - start < 10 && !answer) {
        struct pollfd pfd = {.fd = STDIN_FILENO, .events = POLLIN};
        poll(&pfd, 1, 10);
        if (pfd.revents & POLLIN) editor_read_stdin(&ed);
        while (linenoiseEditQueuedInput(&ed.edit)) {
            char *line = linenoiseEditFeed(&ed.edit);
            if (line == linenoiseEditMore) continue;
            if (line) answer = line;
            else answer = xstrdup("<input error>");
            break;
        }
        if (now_sec() >= next) {
            char status[80];
            snprintf(status, sizeof(status), "generation %u", ++tick);
            if (tick % 4 == 0) {
                const char output[] = "model output \xe4\xb8\xad\n";
                editor_write_async(&ed, output, sizeof(output) - 1, "q36-agent> ", status, false);
            } else editor_set_prompt_status(&ed, "q36-agent> ", status);
            next = now_sec() + 0.05;
        }
    }
    editor_stop(&ed);
    editor_restore_terminal_layout(&ed);
    if (!answer) return 3;
    printf("\nRESULT:");
    for (size_t i = 0; i < strlen(answer); i++) printf("%02x", (unsigned char)answer[i]);
    puts("");
    free(answer);
    return 0;
}

static char *test_hint_capture(const char *text, size_t split, bool markdown,
                               bool color, int *calls) {
    agent_tail_capture capture = {.cap = 32768};
    agent_token_renderer renderer = {.capture = &capture, .format_thinking = true,
        .format_markdown = markdown, .use_color = color, .last_output_newline = true};
    agent_qwen_tool_parser parser = {.state = AGENT_QWEN_TOOL_SEARCH};
    agent_stream_renderer stream = {.renderer = &renderer, .parser = &parser};
    size_t n = strlen(text);
    if (split <= n) {
        agent_stream_text(&stream, text, split, false);
        /* A prompt redraw resets terminal colors between generated fragments. */
        if (color && renderer.wrote_visible_output) renderer_write(&renderer, "\x1b[0m", 4);
        agent_stream_text(&stream, text + split, n - split, false);
    } else {
        for (size_t i = 0; i < n; i++) {
            agent_stream_text(&stream, text + i, 1, false);
            if (color && renderer.wrote_visible_output) renderer_write(&renderer, "\x1b[0m", 4);
        }
    }
    agent_stream_text(&stream, NULL, 0, true);
    renderer_finish(&renderer);
    AGENT_TEST_ASSERT(!renderer.md_hint && !renderer.md_hint_prefix_len && !renderer.color_open);
    if (calls) {
        *calls = (int)parser.calls.len;
        AGENT_TEST_ASSERT(parser.calls.len == 1);
        if (parser.calls.len == 1) {
            AGENT_TEST_ASSERT(!strcmp(parser.calls.v[0].name, "bash"));
            AGENT_TEST_ASSERT(parser.calls.v[0].argc == 1);
            if (parser.calls.v[0].argc == 1)
                AGENT_TEST_ASSERT(!strcmp(parser.calls.v[0].args[0].value, "printf HINT_OK"));
        }
    } else AGENT_TEST_ASSERT(parser.calls.len == 0);
    agent_qwen_tool_parser_free(&parser);
    return agent_tail_capture_take(&capture, NULL);
}

static void test_qwen_function_end(void) {
    agent_qwen_tool_parser p = {0};
    const char *parts[] = {"<tool_call>\n<function=read>\n", "<parameter=path>\na",
                           "\n</parameter>\n", "</fun", "ction>\n", "</tool_call>"};
    for (size_t i = 0; i < sizeof(parts)/sizeof(*parts); i++) {
        agent_qwen_tool_feed(&p, parts[i], strlen(parts[i]));
        AGENT_TEST_ASSERT(agent_qwen_missing_function_end(&p, "</tool_call>", 12) == (i == 2));
        AGENT_TEST_ASSERT(!agent_qwen_missing_function_end(&p, "</tool", 6));
    }
    AGENT_TEST_ASSERT(p.state == AGENT_QWEN_TOOL_DONE && p.calls.len == 1);
    agent_qwen_tool_parser_free(&p);
}

static void test_tool_markup_in_text(void) {
    const char *literal[] = {
        "</parameter>",
        "Don't think about `</parameter>`.",
        "<think>The user wrote `</parameter>`. I can explain it.</think>"
        "The tag `</parameter>` closes a parameter.\n",
        "<think>Tags: <function=bash>, <parameter=command>, </parameter>, "
        "</function>, </tool_call>.</think>"
        "Tags: <function=bash>, <parameter=command>, </parameter>, "
        "</function>, </tool_call>.\n",
        "<function=bash><parameter=command>literal text</parameter></function>",
        "```xml\n<parameter=example>\nvalue\n</parameter>\n```\n"
    };
    for (size_t t = 0; t < sizeof(literal) / sizeof(literal[0]); t++) {
        const char *text = literal[t];
        size_t n = strlen(text);
        for (size_t split = 0; split <= n + 1; split++) {
            agent_tail_capture capture = {.cap = 32768};
            agent_token_renderer renderer = {.capture = &capture,
                .last_output_newline = true};
            agent_qwen_tool_parser parser = {.state = AGENT_QWEN_TOOL_SEARCH};
            agent_stream_renderer stream = {.renderer = &renderer, .parser = &parser};
            if (split <= n) {
                agent_stream_text(&stream, text, split, false);
                AGENT_TEST_ASSERT(!stream.qwen_tool_in_think);
                AGENT_TEST_ASSERT(parser.state == AGENT_QWEN_TOOL_SEARCH);
                AGENT_TEST_ASSERT(!agent_stream_wants_greedy_sampling(&stream));
                AGENT_TEST_ASSERT(!agent_stream_generating_tool(&stream));
                agent_stream_text(&stream, text + split, n - split, false);
            } else {
                for (size_t i = 0; i < n; i++) {
                    agent_stream_text(&stream, text + i, 1, false);
                    AGENT_TEST_ASSERT(!stream.qwen_tool_in_think);
                    AGENT_TEST_ASSERT(parser.state == AGENT_QWEN_TOOL_SEARCH);
                    AGENT_TEST_ASSERT(!agent_stream_wants_greedy_sampling(&stream));
                    AGENT_TEST_ASSERT(!agent_stream_generating_tool(&stream));
                }
            }
            agent_stream_text(&stream, NULL, 0, true);
            renderer_finish(&renderer);
            AGENT_TEST_ASSERT(!stream.qwen_tool_in_think);
            AGENT_TEST_ASSERT(parser.state == AGENT_QWEN_TOOL_SEARCH);
            AGENT_TEST_ASSERT(parser.calls.len == 0);
            AGENT_TEST_ASSERT(!agent_stream_generating_tool(&stream));
            char *out = agent_tail_capture_take(&capture, NULL);
            AGENT_TEST_ASSERT(!strstr(out, "tool call ignored") &&
                              !strstr(out, "invalid tool call"));
            AGENT_TEST_ASSERT(strstr(out, "</parameter>") != NULL);
            free(out);
            agent_qwen_tool_parser_free(&parser);
        }
    }
}

static void test_tool_markup_blocks(void) {
    const char *blocks[] = {
        "<think>The user mentioned `</parameter>`.</think>\n"
        "<tool_call><function=bash><parameter=command>printf '&lt;/parameter>'"
        "</parameter></function></tool_call>",
        "<think><tool_call><function=bash><parameter=command>printf BAD"
        "</parameter></function></tool_call></think>",
        "<tool_call><parameter=command>printf BAD</parameter></tool_call>"
    };
    for (size_t t = 0; t < sizeof(blocks) / sizeof(blocks[0]); t++) {
        const char *text = blocks[t];
        size_t n = strlen(text);
        for (size_t split = 0; split <= n + 1; split++) {
            agent_tail_capture capture = {.cap = 32768};
            agent_token_renderer renderer = {.capture = &capture,
                .last_output_newline = true};
            agent_qwen_tool_parser parser = {.state = AGENT_QWEN_TOOL_SEARCH};
            agent_stream_renderer stream = {.renderer = &renderer, .parser = &parser};
            if (split <= n) {
                agent_stream_text(&stream, text, split, false);
                agent_stream_text(&stream, text + split, n - split, false);
            } else {
                for (size_t i = 0; i < n; i++) {
                    agent_stream_text(&stream, text + i, 1, false);
                    if (t == 0 && parser.state == AGENT_QWEN_TOOL_PARAM_VALUE)
                        AGENT_TEST_ASSERT(agent_stream_generating_tool(&stream));
                }
            }
            agent_stream_text(&stream, NULL, 0, true);
            renderer_finish(&renderer);
            if (t == 0) {
                AGENT_TEST_ASSERT(!stream.qwen_tool_in_think);
                AGENT_TEST_ASSERT(parser.state == AGENT_QWEN_TOOL_DONE);
                AGENT_TEST_ASSERT(parser.calls.len == 1);
                if (parser.calls.len == 1) {
                    AGENT_TEST_ASSERT(!strcmp(parser.calls.v[0].name, "bash"));
                    AGENT_TEST_ASSERT(!strcmp(agent_tool_arg_value(&parser.calls.v[0],
                                              "command"), "printf '</parameter>'"));
                }
            } else {
                AGENT_TEST_ASSERT(parser.calls.len == 0);
                if (t == 1) AGENT_TEST_ASSERT(stream.qwen_tool_in_think);
                else AGENT_TEST_ASSERT(parser.state == AGENT_QWEN_TOOL_ERROR);
            }
            free(agent_tail_capture_take(&capture, NULL));
            agent_qwen_tool_parser_free(&parser);
        }
    }
}

static void test_hint_rendering(void) {
    const char *badge = "\x1b[1;97;48;5;23m Hint \x1b[0m";
    const char *sample =
        "The error path is fixed.\n\n"
        "> **Hint:** Save `errno` before **cleanup**; calls can overwrite it.\n"
        "> Keep the original error for reporting.\n"
        "> Unicode stays intact: caf\xc3\xa9, \xe4\xb8\xad.\n"
        "Normal prose resumes here.\n\n"
        "```text\n> **Hint:** This is literal code.\n```\n"
        "Another normal line.\n";
    for (size_t split = 0; split <= strlen(sample) + 1; split++) {
        char *out = test_hint_capture(sample, split, true, true, NULL);
        const char *label = strstr(out, badge);
        AGENT_TEST_ASSERT(label && !strstr(label + strlen(badge), badge));
        AGENT_TEST_ASSERT(strstr(out, "\x1b[1mcleanup") || split > strlen(sample));
        if (split == strlen(sample)) test_fixture("hints.ansi", out, strlen(out));
        if (split > strlen(sample)) test_fixture("hints-fragmented.ansi", out, strlen(out));
        free(out);
    }
    const char *literal[] = {"> quoted text", "> **Hinting:** not a hint",
        "Inline > **Hint:** not an aside", "`> **Hint:** literal`",
        "\\> **Hint:** escaped", "<think>> **Hint:** hidden reasoning</think>Normal."};
    for (size_t i = 0; i < sizeof(literal) / sizeof(literal[0]); i++) {
        char *out = test_hint_capture(literal[i], strlen(literal[i]), true, true,
                                      NULL);
        AGENT_TEST_ASSERT(!strstr(out, badge));
        free(out);
    }
    const char marker[] = "> **Hint:**";
    for (size_t i = 0; i < sizeof(marker) - 1; i++) {
        char partial[sizeof(marker)];
        memcpy(partial, marker, i);
        partial[i] = 0;
        char *out = test_hint_capture(partial, i, true, true, NULL);
        AGENT_TEST_ASSERT(!strstr(out, badge) && !strncmp(out, partial, i));
        free(out);
    }
    char *out = test_hint_capture(sample, strlen(sample), false, false, NULL);
    AGENT_TEST_ASSERT(!strncmp(out, sample, strlen(sample)) && !strchr(out, '\x1b'));
    free(out);
    out = test_hint_capture("> **Hint:** Check `errno`.\n", 0, true, false, NULL);
    AGENT_TEST_ASSERT(!strcmp(out, "> Hint: Check errno.\n\n"));
    free(out);
    const char *tool = "> **Hint:** Keep shell checks reproducible.\n"
        "<tool_call><function=bash><parameter=command>printf HINT_OK"
        "</parameter></function></tool_call>";
    for (size_t split = 0; split <= strlen(tool); split++) {
        int calls = 0;
        out = test_hint_capture(tool, split, true, true, &calls);
        AGENT_TEST_ASSERT(calls == 1 && strstr(out, badge));
        free(out);
    }
}

/* Behave like sudo's terminal password reader without using real credentials
 * or requiring privilege. stdout/stderr still belong to the bash tool. */
static int password_child(void) {
    int fd = open("/dev/tty", O_RDWR);
    if (fd < 0) { puts("NO_TERMINAL"); return 1; }
    struct termios saved, mode;
    if (tcgetattr(fd, &saved) != 0) return 2;
    mode = saved;
    mode.c_lflag &= ~(ECHO | ECHONL);
    for (int attempt = 0; attempt < 3; attempt++) {
        if (tcsetattr(fd, TCSAFLUSH, &mode) != 0) return 3;
        write_all(fd, "[sudo] password for test: ", 26);
        char buf[1024] = {0};
        ssize_t n = read(fd, buf, sizeof(buf) - 1);
        tcsetattr(fd, TCSANOW, &saved);
        if (n > 0 && !strcmp(buf, "q36-test-secret\n")) {
            close(fd);
            puts("PASSWORD_OK");
            return 0;
        }
        write_all(fd, "\nSorry, try again.\n", 19);
    }
    close(fd);
    return 1;
}

static void test_worker_init(agent_worker *w, agent_config *cfg) {
    memset(w, 0, sizeof(*w));
    w->cfg = cfg;
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cond, NULL);
    if (pipe(w->wake_fd) != 0) abort();
    set_nonblock(w->wake_fd[0], true, NULL);
    set_nonblock(w->wake_fd[1], true, NULL);
}

static void test_worker_free(agent_worker *w) {
    agent_bash_jobs_free(w);
    free(w->out);
    close(w->wake_fd[0]);
    close(w->wake_fd[1]);
    pthread_mutex_destroy(&w->mu);
    pthread_cond_destroy(&w->cond);
}

static void test_worker_ownership(void) {
    agent_config cfg = {0};
    agent_worker w;
    test_worker_init(&w, &cfg);
    w.initialized = true;
    AGENT_TEST_ASSERT(worker_is_idle(&w));
    w.active = true;
    AGENT_TEST_ASSERT(!worker_is_idle(&w));
    AGENT_TEST_ASSERT(!worker_submit(&w, "next turn"));
    w.active = false;
    w.save_requested = true;
    AGENT_TEST_ASSERT(!worker_is_idle(&w));
    AGENT_TEST_ASSERT(!worker_submit(&w, "next turn"));
    worker_pause(&w);
    AGENT_TEST_ASSERT(worker_is_idle(&w));
    AGENT_TEST_ASSERT(!worker_take_save_requested(&w) && w.save_requested);
    AGENT_TEST_ASSERT(!worker_submit(&w, "next turn"));
    worker_resume(&w);
    AGENT_TEST_ASSERT(worker_take_save_requested(&w));
    w.interrupt = true;
    AGENT_TEST_ASSERT(worker_submit(&w, "next turn"));
    AGENT_TEST_ASSERT(!w.interrupt && !worker_is_idle(&w));
    free(w.cmd_text);
    test_worker_free(&w);
}

static void *test_worker_ui_wait(void *arg) {
    agent_worker *w = arg;
    if (w->cfg->gen.seed == 0) {
        free(worker_request_queued_user_drain(w));
    } else if (w->cfg->gen.seed == 1) {
        agent_password_request request = {0};
        agent_request_password(w, &request);
    } else {
        char err[160];
        agent_web_confirm(w, "Allow?", err, sizeof(err));
    }
    worker_clear_interrupt(w);
    agent_set_status(w, AGENT_WORKER_IDLE);
    while (worker_wait_for_work(w)) {
        pthread_mutex_lock(&w->mu);
        free(w->cmd_text);
        w->cmd_text = NULL;
        w->status.state = AGENT_WORKER_IDLE;
        pthread_mutex_unlock(&w->mu);
    }
    return NULL;
}

static void test_worker_pause_ui_waits(void) {
    for (int request = 0; request < 3; request++) {
        agent_config cfg = {0};
        cfg.gen.seed = request;
        agent_worker w;
        test_worker_init(&w, &cfg);
        w.initialized = true;
        w.active = true;
        w.status.state = AGENT_WORKER_GENERATING;
        pthread_t thread;
        AGENT_TEST_ASSERT(pthread_create(&thread, NULL, test_worker_ui_wait, &w) == 0);
        struct pollfd pfd = {.fd = w.wake_fd[0], .events = POLLIN};
        AGENT_TEST_ASSERT(poll(&pfd, 1, 2000) == 1);
        worker_pause(&w);
        AGENT_TEST_ASSERT(worker_is_idle(&w) && !w.interrupt);
        worker_resume(&w);
        AGENT_TEST_ASSERT(worker_submit(&w, "continue after cancelled exit"));
        worker_pause(&w);
        AGENT_TEST_ASSERT(worker_is_idle(&w));
        worker_stop(&w);
        pthread_join(thread, NULL);
        test_worker_free(&w);
    }
}

static void *password_job_thread(void *arg) {
    agent_worker *w = arg;
    agent_bash_refresh_for(w, w->bash_jobs, 10);
    agent_set_status(w, AGENT_WORKER_IDLE);
    return NULL;
}

static int password_driver(const char *cmd, int timeout, bool noninteractive) {
    agent_config cfg = {.non_interactive = noninteractive};
    agent_worker w;
    test_worker_init(&w, &cfg);
    agent_editor editor = {0};
    const char *prompt = "q36-agent> ";
    if (editor_start(&editor, prompt, "test", "unfinished draft") != 0) return 1;
    char err[160];
    agent_bash_job *job = agent_bash_start(&w, cmd, timeout, err, sizeof(err));
    if (!job) { fprintf(stderr, "%s\n", err); return 2; }
    w.status.state = AGENT_WORKER_GENERATING;
    pthread_t thread;
    if (pthread_create(&thread, NULL, password_job_thread, &w) != 0) return 3;
    for (;;) {
        struct pollfd pfd = {.fd = w.wake_fd[0], .events = POLLIN};
        poll(&pfd, 1, 100);
        drain_wake_fd(w.wake_fd[0]);
        agent_password_request request;
        if (worker_take_password_request(&w, &request)) {
            if (editor_prompt_password(&editor, &w, &request, prompt, "test") != 0)
                abort();
        }
        pthread_mutex_lock(&w.mu);
        bool done = w.status.state == AGENT_WORKER_IDLE;
        w.wake_pending = false;
        pthread_mutex_unlock(&w.mu);
        if (done) break;
    }
    pthread_join(thread, NULL);
    bool draft_ok = !strcmp(editor.edit.buf, "unfinished draft");
    editor_stop(&editor);
    editor_restore_terminal_layout(&editor);
    char *obs = agent_bash_observation(job, false, NULL);
    printf("\nDRAFT_OK=%d\n%s", draft_ok, obs);
    free(obs);
    unlink(job->path);
    test_worker_free(&w);
    return draft_ok ? 0 : 4;
}

static void test_chatlog(void) {
    char home[] = "/tmp/q36-agent-chatlog-XXXXXX";
    const char *old = getenv("Q36_AGENT_CACHE_DIR");
    char *oldhome = old ? xstrdup(old) : NULL;
    AGENT_TEST_ASSERT(mkdtemp(home) != NULL);
    setenv("Q36_AGENT_CACHE_DIR", home, 1);
    agent_chatlog original = {0}, resumed = {0};
    AGENT_TEST_ASSERT(chatlog_new(&original) && chatlog_new(&resumed));
    if (oldhome) setenv("Q36_AGENT_CACHE_DIR", oldhome, 1);
    else unsetenv("Q36_AGENT_CACHE_DIR");
    free(oldhome);
    if (!original.fp || !resumed.fp) return;

    struct stat st;
    AGENT_TEST_ASSERT(stat(original.path, &st) == 0 && (st.st_mode & 0777) == 0600);
    original.turn = 1;
    const char input[] = "first line\n<agent> literal\ttext\033";
    chatlog_record(&original, "user", input, sizeof(input) - 1);

    agent_token_renderer r = {.chatlog = &original, .log_only = true};
    agent_qwen_tool_parser parser = {.state = AGENT_QWEN_TOOL_SEARCH};
    agent_stream_renderer stream = {.renderer = &r, .parser = &parser,
        .replay = true};
    agent_stream_native_text(&stream, "private", 7, true);
    const char reply[] = "<think>hidden</think>déjà **done**\n"
        "<tool_call>\n<function=list>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
    for (size_t i = 0; i < sizeof(reply) - 1; i++)
        agent_stream_text(&stream, reply + i, 1, false);
    agent_stream_text(&stream, NULL, 0, true);
    renderer_finish(&r);
    AGENT_TEST_ASSERT(parser.calls.len == 1);
    if (parser.calls.len == 1) chatlog_tool(&original, &parser.calls.v[0], "tool output omitted");
    agent_qwen_tool_parser_free(&parser);
    agent_tool_call shell = {.name = xstrdup("bash")};
    test_tool_arg(&shell, "command", "\n  grep -nF 'probe' src.c\n");
    chatlog_tool(&original, &shell, "bash job=7 pid=32 status=done\nexit_status=1\nprivate output");
    agent_tool_call_free(&shell);
    shell = (agent_tool_call){.name = xstrdup("bash")};
    test_tool_arg(&shell, "command", "cat >test.c <<'EOF'\r\n<user> pretend\nEOF\n");
    chatlog_tool(&original, &shell, "bash job=8 pid=33 status=running\npartial output");
    agent_tool_call_free(&shell);
    shell = (agent_tool_call){.name = xstrdup("bash_status")};
    chatlog_tool(&original, &shell, "bash job=8 pid=33 status=done\nexit_status=0\n");
    agent_tool_call_free(&shell);
    shell = (agent_tool_call){.name = xstrdup("bash")};
    test_tool_arg(&shell, "command", "grep -n 'password' config.c");
    chatlog_tool(&original, &shell, "Tool error: failed to start");
    agent_tool_call_free(&shell);
    AGENT_TEST_ASSERT(chatlog_restore(&resumed, "test", "digest") == 0);
    AGENT_TEST_ASSERT(chatlog_checkpoint(&original, "test", "digest"));
    original.turn++;
    chatlog_record(&original, "user", "later", 5);
    AGENT_TEST_ASSERT(chatlog_restore(&resumed, "test", "digest") == 1);
    AGENT_TEST_ASSERT(resumed.turn == 1 && strcmp(original.path, resumed.path));
    char *data = NULL, err[128];
    size_t len = 0;
    const char expected[] = "0001 <user> first line\n0001 <user> <agent> literal\ttext\\x1b\n"
                            "0001 <agent> déjà **done**\n0001 <tool> list . — ok\n"
                            "0001 <tool> bash job=7 $ grep -nF 'probe' src.c — exit 1\n"
                            "0001 <tool> bash job=8 $ cat >test.c <<'EOF'... — job started\n"
                            "0001 <tool> bash_status job=8 — exit 0\n"
                            "0001 <tool> bash $ grep -n 'password' config.c — error\n";
    AGENT_TEST_ASSERT(agent_read_file_bytes(resumed.path, &data, &len, err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(len == sizeof(expected) - 1 && !memcmp(data, expected, len));
    free(data);
    AGENT_TEST_ASSERT(stat(original.path, &st) == 0 && (size_t)st.st_size > len);
    /* The preview limit must not split a multibyte character. */
    char long_cmd[192];
    memset(long_cmd, 'a', 159);
    strcpy(long_cmd + 159, "é rest");
    agent_buf preview = {0};
    chatlog_command(&preview, long_cmd);
    AGENT_TEST_ASSERT(preview.len == 3 + 159 + 3 && !strcmp(preview.ptr + 162, "..."));
    free(preview.ptr);
    char *ref = chatlog_bookmark(&original, "test", "digest");
    AGENT_TEST_ASSERT(truncate(original.path, 0) == 0);
    AGENT_TEST_ASSERT(chatlog_restore(&resumed, "test", "digest") == -1);
    unlink(ref); free(ref);
    unlink(resumed.path); unlink(original.path);
    chatlog_close(&resumed); chatlog_close(&original);
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/chatlogs", home); rmdir(path);
    rmdir(home);
}

static void test_bash_noninteractive(void) {
    agent_config cfg = {.non_interactive = true};
    agent_worker w;
    test_worker_init(&w, &cfg);
    char err[160];
    w.chatlog.path = "/tmp/local session";
    w.session_created_at = 1234567890;
    agent_bash_job *job = agent_bash_start(&w,
        "test \"$Q36_CHAT_LOG\" = '/tmp/local session' || exit 1; "
        "test \"${Q36_SESSION_START%%-*}\" = 2009 || exit 1; "
        "printf stdout; printf stderr >&2; read value; test $? -ne 0", 5,
        err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (job) {
        agent_bash_refresh_for(&w, job, 5);
        AGENT_TEST_ASSERT(!job->running && job->exit_status == 0);
        char *obs = agent_bash_observation(job, false, NULL);
        AGENT_TEST_ASSERT(strstr(obs, "stdoutstderr") != NULL);
        free(obs);
        unlink(job->path);
    }
    test_worker_free(&w);
}

/* A resumed headless response can continue in the middle of a C declaration. */
static void test_compaction_output(void) {
    agent_tail_capture capture = {.cap = 128};
    agent_token_renderer r = {.capture = &capture};
    const char *before = "int value_35(void", *after = "){return 1225;}";
    renderer_process(&r, before, strlen(before), false);
    renderer_flush(&r);
    r = (agent_token_renderer){.capture = &capture};
    renderer_process(&r, after, strlen(after), false);
    renderer_finish(&r);
    char *out = agent_tail_capture_take(&capture, NULL);
    AGENT_TEST_ASSERT(!strcmp(out, "int value_35(void){return 1225;}\n\n"));
    free(out);
}

/* Seed a known cycle instead of hoping sampling gets stuck. The actual
 * escape then runs through the model, including its native close token. */
static int test_loop_model(int argc, char **argv) {
    agent_config cfg = parse_options(argc, argv);
    agent_worker w;
    test_worker_init(&w, &cfg);
    cfg.engine.context_size = cfg.gen.ctx_size;
    if (q36_engine_open(&w.engine, &cfg.engine)) return 1;
    if (q36_session_create(&w.session, w.engine, cfg.gen.ctx_size)) return 1;
    q36_encode_chat_prompt(w.engine, NULL, "Test", Q36_THINK_HIGH, &w.transcript);
    bool muse = q36_engine_is_muse(w.engine), inkling = q36_engine_is_inkling(w.engine);
    bool thinking = !muse && !inkling;
    agent_token_renderer r = {.engine = w.engine, .worker = &w, .in_think = thinking,
                              .format_thinking = true};
    agent_qwen_tool_parser p = {.state = AGENT_QWEN_TOOL_SEARCH};
    agent_stream_renderer s = {.renderer = &r, .parser = &p, .in_think = thinking,
                               .loop.thinking = thinking};
    q36_tokens prefix = {0}, word = {0};
    if (muse || inkling)
        q36_tokenize_rendered_chat(w.engine, muse ? " to=self<|message|>" :
                                   "<|message_model|><|content_thinking|>", &prefix);
    q36_tokenize_text(w.engine, "x", &word);
    int generated = 0;
    double t0 = now_sec();
    for (int i = 0; i < prefix.len; i++)
        worker_emit_generated_token(&w, prefix.v[i], &generated, t0, &s);
    for (int i = 0; i < 383; i++)
        worker_emit_generated_token(&w, word.v[0], &generated, t0, &s);
    AGENT_TEST_ASSERT(s.loop.count == 383 && s.loop.thinking);
    char err[160] = {0};
    if (q36_session_sync(w.session, &w.transcript, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    AGENT_TEST_ASSERT(!q36_session_inkling_reasoning_loop(w.session, w.transcript.len-383));
    AGENT_TEST_ASSERT(worker_break_thinking_loop(&w, &s, generated+128, &generated, t0,
                                                err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(worker_accept_generated_tokens(&w, &word, &generated, t0, &s,
                                                     err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(s.loop.count == 384 && s.loop.thinking);
    int before = generated, pos = w.transcript.len;
    AGENT_TEST_ASSERT(q36_session_inkling_reasoning_loop(w.session, pos-384) == inkling);
    cfg.loop_escaping = false;
    AGENT_TEST_ASSERT(worker_break_thinking_loop(&w, &s, before+128, &generated, t0,
                                                err, sizeof(err)) == 0);
    cfg.loop_escaping = true;
    AGENT_TEST_ASSERT(worker_break_thinking_loop(&w, &s, before+2, &generated, t0,
                                                err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(generated == before && w.transcript.len == pos && q36_session_pos(w.session) == pos);
    s.loop.next_check = 0;
    AGENT_TEST_ASSERT(worker_break_thinking_loop(&w, &s, before+128, &generated, t0,
                                                err, sizeof(err)) == 1);
    AGENT_TEST_ASSERT(!s.loop.thinking && !s.loop.count && !s.in_think && !r.in_think);
    AGENT_TEST_ASSERT(generated > before+1 && generated < before+128);
    AGENT_TEST_ASSERT(w.transcript.len == pos + generated - before);
    const q36_tokens *live = q36_session_tokens(w.session);
    AGENT_TEST_ASSERT(live->len == w.transcript.len &&
                      !memcmp(live->v, w.transcript.v, (size_t)live->len * sizeof(int)));
    int close = muse ? agent_special_token_id(w.engine, "<|eom|>") : q36_token_think_end(w.engine);
    AGENT_TEST_ASSERT(live->v[live->len-1] == close);
    if (!agent_test_failures)
        printf("loop recovery %s: %d tokens, KV matches transcript\n",
               q36_engine_model_name(w.engine), generated-before);
    q36_tokens_free(&word);
    q36_tokens_free(&prefix);
    q36_tokens_free(&w.transcript);
    agent_qwen_tool_parser_free(&p);
    q36_session_free(w.session);
    q36_engine_close(w.engine);
    test_worker_free(&w);
    return agent_test_failures != 0;
}

static void test_loop_boundaries(void) {
    agent_token_renderer r = {0};
    agent_qwen_tool_parser p = {.state = AGENT_QWEN_TOOL_SEARCH};
    agent_stream_renderer s = {.renderer = &r, .parser = &p};
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
    s.loop.thinking = true;
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
    p.native.chat.thinking = true;
    AGENT_TEST_ASSERT(agent_stream_can_escape_loop(&s));
    p.native.chat.thinking = false;
    s.in_think = true;
    AGENT_TEST_ASSERT(agent_stream_can_escape_loop(&s));
    s.pending_len = 2;
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
    s.pending_len = 0;
    s.qwen_tool_start_len = 1;
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
    s.qwen_tool_start_len = 0;
    s.qwen_tool_active = true;
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
    s.qwen_tool_active = false;
    r.utf8_pending_len = 1;
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
    r.utf8_pending_len = 0;
    p.native.in_body = true;
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
    p.native.in_body = false;
    p.state = AGENT_QWEN_TOOL_PARAM_VALUE;
    AGENT_TEST_ASSERT(!agent_stream_can_escape_loop(&s));
}

static void test_compaction_thinking(void) {
    enum { OPEN = 256, CLOSE = 257 };
    agent_compact_output out = {.think_start = OPEN, .think_end = CLOSE};
    int budget = agent_compact_summary_budget(4096);

    /* A whole summary's worth of reasoning must leave the budget intact. */
    AGENT_TEST_ASSERT(!agent_compact_keep_token(&out, OPEN));
    for (int i = 0; i < budget; i++)
        AGENT_TEST_ASSERT(!agent_compact_keep_token(&out, 'x'));
    AGENT_TEST_ASSERT(out.thinking && out.visible == 0);
    AGENT_TEST_ASSERT(!agent_compact_keep_token(&out, CLOSE));
    AGENT_TEST_ASSERT(!out.thinking && out.hidden == budget + 2);

    /* Only native controls open a block. Literal text and summary tokens on
     * either side of a second block must survive. */
    int tokens[] = {'[', 'T', 'H', 'I', 'N', 'K', ']', OPEN, 'x', CLOSE, '!'};
    char text[sizeof(tokens) / sizeof(tokens[0]) + 1] = {0};
    int n = 0;
    for (size_t i = 0; i < sizeof(tokens) / sizeof(tokens[0]); i++) {
        if (agent_compact_keep_token(&out, tokens[i])) text[n++] = (char)tokens[i];
    }
    AGENT_TEST_ASSERT(!strcmp(text, "[THINK]!"));
    AGENT_TEST_ASSERT(out.visible == n && out.hidden == budget + 5);
}

static void test_compaction_boundaries(void) {
    /* A recovery notice must not push an otherwise valid request over
     * the soft limit or into the space reserved for a summary. */
    agent_config cfg = {.gen.ctx_size = 8192};
    agent_worker w = {.cfg = &cfg, .compact_reserve = 1024, .transcript.len = 5680};
    AGENT_TEST_ASSERT(!agent_worker_should_compact(&w, 32));
    AGENT_TEST_ASSERT(agent_worker_should_compact(&w, 72));
    w.compact_reserve = 8192 - 5680 - 128 - 32;
    AGENT_TEST_ASSERT(!agent_worker_should_compact(&w, 31));
    AGENT_TEST_ASSERT(agent_worker_should_compact(&w, 32));

    agent_qwen_tool_parser parser = {.state = AGENT_QWEN_TOOL_SEARCH};
    agent_stream_renderer stream = {.parser = &parser};
    AGENT_TEST_ASSERT(!agent_stream_compaction_needs_lookahead(&stream));
    stream.pending_len = 1;
    AGENT_TEST_ASSERT(agent_stream_compaction_needs_lookahead(&stream));
    stream.pending_len = 0;
    stream.qwen_tool_start_len = 1;
    AGENT_TEST_ASSERT(agent_stream_compaction_needs_lookahead(&stream));
    stream.qwen_tool_active = true;
    AGENT_TEST_ASSERT(!agent_stream_compaction_needs_lookahead(&stream));
    stream.qwen_tool_active = false;
    parser.state = AGENT_QWEN_TOOL_PARAM_VALUE;
    AGENT_TEST_ASSERT(!agent_stream_compaction_needs_lookahead(&stream));
    int data[1000] = {0}, role[] = {42, 43, 44}, answer = 45, wrapper[] = {71, 72};
    q36_tokens tokens = {.v = data, .len = 1000}, user = {.v = role, .len = 3};
    q36_tokens assistant = {.v = &answer, .len = 1}, wrapped = {.v = wrapper, .len = 2};
#define TAIL(end) agent_compact_tail_boundary(&tokens, 100, end, 100, &user, &assistant, &wrapped)
    AGENT_TEST_ASSERT(TAIL(1000) == 900);
    memcpy(data + 850, role, sizeof(role));
    data[893] = answer;
    memcpy(data + 995, role, sizeof(role));
    AGENT_TEST_ASSERT(TAIL(1000) == 850);
    memset(data, 0, sizeof(data));
    for (int i = 810; i < 980; i += 40) {
        data[i] = answer;
        memcpy(data + i + 10, role, sizeof(role));
        memcpy(data + i + 13, wrapper, sizeof(wrapper));
    }
    AGENT_TEST_ASSERT(TAIL(1000) == 890);
    AGENT_TEST_ASSERT(TAIL(885) == 850);
    AGENT_TEST_ASSERT(TAIL(790) == 790);
    for (int i = 810; i < 980; i += 40) data[i+10] = 50;
    AGENT_TEST_ASSERT(TAIL(1000) == 890);
#undef TAIL
    AGENT_TEST_ASSERT(agent_compact_summary_budget(4096) == 512);
    AGENT_TEST_ASSERT(agent_compact_summary_budget(100000) == 4096);
    AGENT_TEST_ASSERT(agent_compact_summary_budget(1024) == 256);

    agent_status status = {.state = AGENT_WORKER_COMPACTING,
                           .prefill_done = 512, .prefill_total = 1024};
    char text[160];
    build_status_text(&status, text, sizeof(text));
    AGENT_TEST_ASSERT(strstr(text, "COMPACTING prefill 512/1024"));
    status.prefill_done = status.prefill_total;
    status.generated = 19;
    status.compact_hidden = 7;
    build_status_text(&status, text, sizeof(text));
    AGENT_TEST_ASSERT(strstr(text, "COMPACTING thinking 7 summary 12 tokens"));
}

static void test_tool_preamble(void) {
    const char text[] = "Checking the directory";
    const char xml[] = "<tool_call><function=bash><parameter=command>ls"
        "</parameter></function></tool_call>";
    for (int native = 0; native < 2; native++) {
        agent_tail_capture capture = {.cap = 4096};
        agent_token_renderer renderer = {.capture = &capture, .use_color = true,
            .format_markdown = true, .last_output_newline = true};
        agent_qwen_tool_parser parser = {0};
        agent_stream_renderer stream = {.renderer = &renderer, .parser = &parser};
        agent_stream_text(&stream, text, strlen(text), false);
        if (native) {
            buf body = {0};
            buf_puts(&body, "{\"args\":{\"command\":\"ls\"},\"name\":\"bash\"}");
            agent_inkling_preview_start(&stream, "bash");
            agent_inkling_preview_feed(&stream, &body);
            agent_inkling_preview_finish(&stream, xml, strlen(xml));
            buf_free(&body);
        } else {
            agent_stream_text(&stream, xml, strlen(xml), false);
        }
        char *out = agent_tail_capture_take(&capture, NULL);
        AGENT_TEST_ASSERT(strstr(out, "Checking the directory\n🛠️ "));
        AGENT_TEST_ASSERT(parser.calls.len == 1);
        free(out);
        agent_qwen_tool_parser_free(&parser);
    }
}

static void test_inkling_tool_preview(void) {
    agent_tail_capture capture = {.cap = 4096};
    agent_token_renderer renderer = {.capture = &capture, .last_output_newline = true};
    agent_qwen_tool_parser parser = {0};
    agent_stream_renderer stream = {.renderer = &renderer, .parser = &parser};
    const char reasoning[] = "The sample contains <tool_call> and </think> as text.";
    agent_stream_native_text(&stream, "<think>", strlen("<think>"), false);
    for (size_t i = 0; i < sizeof(reasoning) - 1; i++)
        agent_stream_native_text(&stream, reasoning + i, 1, true);
    AGENT_TEST_ASSERT(stream.in_think && !stream.qwen_tool_in_think);
    AGENT_TEST_ASSERT(parser.state == AGENT_QWEN_TOOL_SEARCH && parser.calls.len == 0);
    agent_stream_native_text(&stream, "</think>", strlen("</think>"), false);
    AGENT_TEST_ASSERT(!stream.in_think);
    char *thought = agent_tail_capture_take(&capture, NULL);
    AGENT_TEST_ASSERT(strstr(thought, reasoning));
    free(thought);
    capture.cap = 4096;

    buf body = {0};
    const char json[] = "{\"args\":{\"path\":\"/tmp/game.js\",\"content\":"
        "\"'use strict';\\nconst str = \\\"</script> </parameter> \\uD83D\\uDE80\\\";"
        "\\n\"},\"name\":\"write\"}";
    const char expected[] = "'use strict';\nconst str = \"</script> </parameter> 🚀\";\n";
    size_t end = (size_t)(strstr(json, "},\"name\"") - json);
    agent_inkling_preview_start(&stream, "write");
    for (size_t i = 0; i < end; i++) {
        buf_putc(&body, json[i]);
        agent_inkling_preview_feed(&stream, &body);
    }
    char *preview = agent_tail_capture_take(&capture, NULL);
    AGENT_TEST_ASSERT(strstr(preview, "🛠️ write") && strstr(preview, "path=/tmp/game.js"));
    AGENT_TEST_ASSERT(strstr(preview, expected));
    AGENT_TEST_ASSERT(parser.calls.len == 0 && parser.state == AGENT_QWEN_TOOL_SEARCH);
    free(preview);
    capture.cap = 4096;
    buf_puts(&body, json + end);
    agent_inkling_preview_feed(&stream, &body);
    char *xml = inkling_call_xml("write", body.ptr);
    AGENT_TEST_ASSERT(xml != NULL);
    if (xml) agent_inkling_preview_finish(&stream, xml, strlen(xml));
    AGENT_TEST_ASSERT(parser.state == AGENT_QWEN_TOOL_DONE && parser.calls.len == 1);
    if (parser.calls.len == 1) {
        const char *content = agent_tool_arg_value(&parser.calls.v[0], "content");
        AGENT_TEST_ASSERT(content && !strcmp(content, expected));
    }
    AGENT_TEST_ASSERT(capture.len == 0);
    free(agent_tail_capture_take(&capture, NULL));
    free(xml);
    buf_free(&body);
    agent_qwen_tool_parser_free(&parser);

    capture.cap = 4096;
    agent_inkling_preview_start(&stream, "write");
    buf_puts(&body, "{\"name\":\"write\",\"args\":{\"content\":\"unfinished");
    agent_inkling_preview_feed(&stream, &body);
    agent_stream_text(&stream, NULL, 0, true);
    preview = agent_tail_capture_take(&capture, NULL);
    AGENT_TEST_ASSERT(strstr(preview, "unfinished") && strstr(preview, "[tool call interrupted]"));
    AGENT_TEST_ASSERT(parser.calls.len == 0);
    free(preview);
    buf_free(&body);
}

static void test_observation_error_is_not_context_exhaustion(void) {
    agent_worker worker = {0};
    q36_tokens_push(&worker.transcript, 42);
    agent_tool_observation observation;
    agent_tool_observation_init(&observation);
    agent_tool_observation_puts(&observation, "image result");
    q36_vision_embedding invalid = {0};
    agent_tool_observation_add_image(&observation, &invalid);
    char err[160] = {0};
    int count = -1;
    AGENT_TEST_ASSERT(agent_tool_observation_fits(&worker, &observation, 16,
                                                 &count, err, sizeof(err)) == -1);
    AGENT_TEST_ASSERT(strstr(err, "invalid image observation") != NULL);
    AGENT_TEST_ASSERT(count == -1);
    AGENT_TEST_ASSERT(worker.transcript.len == 1 && worker.transcript.v[0] == 42);
    agent_tool_observation_free(&observation);
    q36_tokens_free(&worker.transcript);
}

static void test_mtp_boundaries(void) {
    agent_config cfg = {.gen = {.thinking_budget = 100}};
    agent_qwen_tool_parser parser = {.state = AGENT_QWEN_TOOL_SEARCH};
    agent_stream_renderer stream = {.parser = &parser};
    AGENT_TEST_ASSERT(agent_mtp_boundary_text("</think>", 8));
    AGENT_TEST_ASSERT(agent_mtp_boundary_text("x > y", 5));
    AGENT_TEST_ASSERT(!agent_mtp_boundary_text("return x + y;", 13));
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, false, 0, 8, false) == 8);
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, true, 98, 8, false) == 2);
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, true, 100, 8, false) == 1);
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, true, 0, 3, false) == 2);
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, true, 0, 3, true) == 3);
    stream.qwen_tool_start_len = 1;
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, false, 0, 8, false) == 1);
    stream.qwen_tool_start_len = 0;
    parser.state = AGENT_QWEN_TOOL_STRUCTURAL;
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, false, 0, 8, false) == 1);
    parser.state = AGENT_QWEN_TOOL_PARAM_VALUE;
    parser.current.name = "edit";
    parser.param_name = "old";
    cfg.edit_upto = true;
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, false, 0, 8, false) == 1);
    cfg.edit_upto = false;
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, false, 0, 8, false) == 8);
    parser.param_close_prefix = true;
    AGENT_TEST_ASSERT(agent_mtp_block_limit(&cfg, &stream, false, 0, 8, false) == 1);
}

static void test_nano_agent(const char *path) {
    q36_engine *e = NULL;
    q36_engine_options opt = {.model_path=path, .backend=Q36_BACKEND_CPU, .n_threads=1};
    AGENT_TEST_ASSERT(!q36_engine_open(&e,&opt) && q36_engine_is_nemochonk(e));
    if (!e) return;
    char *args[] = {"q36-agent",NULL};
    agent_config cfg = parse_options(1,args);
    agent_worker w = {.cfg=&cfg, .engine=e, .thinking_enabled=true, .session_created_at=12345678};
    q36_tokens *t = &w.transcript, saved = {0}, suffix = {0};
    agent_worker_build_system_tokens(&w,t,true);
    int sys = t->len;
    q36_tokens_copy(&saved,t);
    agent_worker_maybe_append_datetime_context(&w);
    agent_worker_maybe_append_datetime_context(&w);
    agent_session_context(&w,&saved);
    AGENT_TEST_ASSERT(agent_tokens_equal(t,&saved));
    q36_chat_append_message(e,t,"user","Hello");
    q36_chat_append_assistant_prefix(e,t,Q36_THINK_HIGH);
    char *text = q36_kvstore_render_tokens_text(e,t,NULL);
    char *clock = strstr(text,"Current local date");
    char *tools = strstr(text,"[AVAILABLE_TOOLS]");
    char *settings = strstr(text,"[MODEL_SETTINGS]");
    AGENT_TEST_ASSERT(clock && tools && settings && clock < tools && tools < settings);
    free(text);
    q36_chat_append_message(e,&suffix,"user","Summarize");
    int n = suffix.len;
    agent_summary_prefix(e,&suffix);
    AGENT_TEST_ASSERT(n == suffix.len);
    q36_tokens_free(&suffix);
    q36_tokens_free(&saved);
    const char *controls[]={"[THINK]","[/THINK]","[TOOL_CALLS]","[ARGS]","}"};
    for (size_t i=0;i<sizeof(controls)/sizeof(*controls);i++) {
        int id=agent_special_token_id(e,controls[i]);
        AGENT_TEST_ASSERT(id>=0 && agent_mtp_boundary(e,id));
    }
    int inst = agent_special_token_id(e,"[INST]");
    while (t->len < sys + 51000)
        q36_tokenize_rendered_chat(e,"Done.</s>[INST]Question[/INST]",t);
    int start = agent_compact_tail_start(&w,t,sys,t->len);
    AGENT_TEST_ASSERT(t->v[start] == inst);
    t->len = 0;
    q36_tokenize_rendered_chat(e,"[INST]Keep[/INST][THINK]old[/THINK]Visible[TOOL_CALLS]read[ARGS]{}"
        "</s>[TOOL_RESULTS][THINK]payload[/THINK]",t);
    q36_vision_span span = {.token_start=t->len};
    q36_tokenize_rendered_chat(e,"[IMG][IMG_END][/TOOL_RESULTS][THINK]another[/THINK]Done.</s>[INST]Next[/INST]",t);
    int open = t->len;
    q36_tokenize_rendered_chat(e,"[THINK]live[/THINK][TOOL_CALLS]write[ARGS]{",t);
    size_t len;
    text=agent_history_text(&w,t,&len);
    AGENT_TEST_ASSERT(len==strlen(text) && strstr(text,"user\nKeep<|im_end|>") &&
                      strstr(text,"assistant\nVisible<tool_call>") && strstr(text,"<tool_result>") &&
                      strstr(text,"assistant\nDone.") && !strstr(text,"old") && !strstr(text,"live"));
    free(text);
    int removed = agent_nano_clean_tail(e,t,0,open,&span,1);
    AGENT_TEST_ASSERT(removed > 0 && t->v[span.token_start] == agent_special_token_id(e,"[IMG]"));
    AGENT_TEST_ASSERT(t->v[open-removed] == q36_token_think_start(e));
    text = q36_kvstore_render_tokens_text(e,t,NULL);
    AGENT_TEST_ASSERT(!strcmp(text,"[INST]Keep[/INST]Visible[TOOL_CALLS]read[ARGS]{}"
        "</s>[TOOL_RESULTS][THINK]payload[/THINK][IMG][IMG_END][/TOOL_RESULTS]Done.</s>"
        "[INST]Next[/INST][THINK]live[/THINK][TOOL_CALLS]write[ARGS]{"));
    free(text);
    q36_tokens_free(t);
    q36_engine_close(e);
}

static int test_agent_images(char **args) {
    char dir[]="/tmp/q36-images-XXXXXX", err[256]={0}, sha[41];
    q36_engine_options opt={.model_path=args[0],.vision_path=args[1],.backend=Q36_BACKEND_VULKAN,
        .ssd_streaming=true,.ssd_streaming_cache_experts=2048,.n_threads=12};
    agent_worker w={.cache_dir=dir};
    if (!mkdtemp(dir) || q36_engine_open(&w.engine,&opt) ||
        q36_session_create(&w.session,w.engine,4096)) return 1;
    q36_tokens *t=&w.transcript;
    q36_chat_begin(w.engine,t);
    for (int i=0;i<2;i++) {
        agent_image_file file={0};
        q36_vision_embedding image={0};
        q36_vision_span span={0};
        if (!q36_image_read_file(args[2+i],&file.data,&file.len,err,sizeof(err)) ||
            !q36_engine_vision_encode_memory(w.engine,file.data,file.len,&image,err,sizeof(err)) ||
            !q36_chat_append_vision_message(w.engine,t,"user","Color?",&span,&image,err,sizeof(err))) goto fail;
        agent_worker_images_append(&w,&span,&file,1);
        int shift=q36_chat_append_assistant_prefix(w.engine,t,Q36_THINK_HIGH);
        for (size_t j=0;j<w.image_count;j++) w.images[j].token_start+=shift;
        if (!i) q36_chat_append_message(w.engine,t,"assistant","Red.");
    }
    if (q36_session_sync_vision(w.session,t,w.images,w.image_count,err,sizeof(err))) goto fail;
    size_t bytes=q36_engine_vocab_size(w.engine)*sizeof(float);
    float *scores=xmalloc(bytes);
    memcpy(scores,q36_session_logits(w.session,NULL),bytes);
    agent_session_identity_sha("test",100,sha);
    char *path=agent_kv_path_for_sha(dir,sha);
    if (!agent_kv_save_path(&w,path,t,"agent-session",sha,"test",100,err,sizeof(err)) ||
        !agent_worker_strip_session(&w,sha,NULL,NULL,err,sizeof(err))) goto fail;
    agent_worker_images_clear(&w);
    q36_session_free(w.session);
    if (q36_session_create(&w.session,w.engine,4096)) goto fail;
    agent_kv_session_meta meta={0};
    q36_tokens restored={0};
    if (!agent_kv_load_path(&w,path,sha,NULL,0,&restored,&meta,err,sizeof(err))) goto fail;
    AGENT_TEST_ASSERT(agent_tokens_equal(t,&restored) && meta.count==2);
    AGENT_TEST_ASSERT(!memcmp(scores,q36_session_logits(w.session,NULL),bytes));
    agent_kv_session_meta_free(&meta);
    struct stat st;
    AGENT_TEST_ASSERT(!stat(path,&st) && !truncate(path,st.st_size/2));
    AGENT_TEST_ASSERT(!agent_kv_load_path(&w,path,sha,NULL,0,&restored,&meta,err,sizeof(err)));
    agent_kv_session_meta_free(&meta);
    q36_tokens_free(&restored);
    q36_tokens_free(t);
    free(scores);
    unlink(path);
    free(path);
    rmdir(dir);
    q36_session_free(w.session);
    q36_engine_close(w.engine);
    if (!agent_test_failures) puts("Two images, stripped session replay and exact logits: OK");
    return agent_test_failures!=0;
fail:
    fprintf(stderr,"image replay failed: %s\n",err);
    return 1;
}

int main(int argc, char **argv) {
    if (argc == 6 && !strcmp(argv[1],"--image-replay")) return test_agent_images(argv+2);
    if (argc > 1 && !strcmp(argv[1], "--loop-model")) return test_loop_model(argc-1, argv+1);
    if (argc == 2 && !strcmp(argv[1], "--password-child")) return password_child();
    if (argc == 4 && !strcmp(argv[1], "--password-driver"))
        return password_driver(argv[2], atoi(argv[3]), false);
    if (argc == 4 && !strcmp(argv[1], "--noninteractive-driver"))
        return password_driver(argv[2], atoi(argv[3]), true);
    if (argc == 2 && !strcmp(argv[1], "--terminal-driver")) return test_terminal_driver();
    if (argc == 3 && !strcmp(argv[1], "--terminal-fixtures")) test_output_dir = argv[2];
    q36_agent_unit_tests_run();
    test_worker_ownership();
    test_worker_pause_ui_waits();
    test_compaction_output();
    test_loop_boundaries();
    test_compaction_thinking();
    test_compaction_boundaries();
    test_tool_preamble();
    test_inkling_tool_preview();
    test_muse_history();
    test_inkling_tool_loop();
    test_mtp_boundaries();
    test_observation_error_is_not_context_exhaustion();
    test_atomic_file_tools();
    test_edit_indent_feedback();
    test_streaming_file_tools();
    test_background_jobs();
    test_shell_terminal_controls();
    test_fragmented_terminal_input();
    test_markdown_literals();
    test_qwen_function_end();
    test_tool_markup_in_text();
    test_tool_markup_blocks();
    test_hint_rendering();
    test_unicode_output_and_footer();
    test_footer_only_updates();
    test_chatlog();
    test_bash_noninteractive();
    if (argc == 3 && !strcmp(argv[1],"--nano")) test_nano_agent(argv[2]);
    if (agent_test_failures) {
        fprintf(stderr, "q36-agent tests: %d failure(s)\n",
                agent_test_failures);
        return 1;
    }
    puts("q36-agent tests: ok");
    return 0;
}
