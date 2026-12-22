#include <assert.h>
#include "../ps5/ui.c"
#include "../ps5/agent.c"

static unsigned keys[128];
static int next, count, turns, resets, servers;
static char tmpdir[]="/tmp/q36-ui-XXXXXX";

static void tap(unsigned button) {
    assert(count+2<128);
    keys[count++]=0;
    keys[count++]=button;
}

unsigned ps5_buttons(void) {
    assert(next<count);
    return keys[next++];
}

bool ps5_video_open(void) { return true; }
void ps5_video_close(void) {}
bool ps5_present(const uint32_t *p) { return p && p[0]==(0xff000000|NIGHT); }
uint64_t ps5_now_ms(void) { return 1000; }
void q36_ps5_log(const char *msg) { (void)msg; }
bool ps5_write(int fd,const void *buf,size_t n) { return write(fd,buf,n)==(ssize_t)n; }

static int simulate(void *state,const char *prompt,ps5_reply *reply) {
    assert(!state);
    if (!prompt) { resets++; return 0; }
    assert(ps5_ui_agent());
    assert(!strcmp(prompt,turns ? "A!" : "List the files in the workspace."));
    turns++;
    strcpy(reply->text,"OK");
    reply->len=2;
    return 0;
}

int ps5_serve(const ps5_config *cfg,ps5_generate generate,void *state) {
    assert(!ps5_ui_agent() && cfg->port==8080 && strlen(cfg->key)==16);
    assert(generate==simulate && !state);
    servers++;
    return 0;
}

static void session(void) {
    tap(DOWN); tap(CROSS);
    tap(R2); tap(R2); tap(OPTIONS);
    tap(CROSS);
    tap(L1); tap(DOWN); tap(CROSS);
    tap(R1); tap(UP); tap(UP); tap(CROSS); tap(OPTIONS);
    tap(CIRCLE);
    tap(DOWN); tap(CROSS); tap(CIRCLE);

    char buf[64];
    ps5_reply reply={.text=buf};
    assert(ps5_ui_start());
    assert(!ps5_ui_session("example",simulate,NULL,&reply));
    assert(next==count && turns==2 && resets==2 && servers==1);
}

static void call(const char *body,const char *expected) {
    char response[1024],result[PS5_FILE_MAX+1];
    snprintf(response,sizeof(response),"<tool_call>\n%s\n</tool_call>",body);
    int rc=ps5_agent_call(tmpdir,response,result,sizeof(result));
    assert(rc==(!strcmp(expected,"declined") ? PS5_AGENT_DECLINED : PS5_AGENT_RESULT));
    assert(strstr(result,expected));
}

#define PATH "<parameter=path>\na.c\n</parameter>"
#define WRITE "<function=write>" PATH "<parameter=content>abc</parameter></function>"
#define EDIT "<function=edit>" PATH "<parameter=old>b</parameter><parameter=new>B</parameter></function>"
#define READ "<function=read>" PATH "</function>"

int main(void) {
    assert(mkdtemp(tmpdir) && !chdir(tmpdir));
    ps5_config cfg={.directory=tmpdir,.ctx=2048,.ui=1};
    keys[count++]=0;
    assert(ps5_ui_open(&cfg));
    session();
    call("<function=list></function>","Empty");
    call("<function=read><parameter=path>../a</parameter></function>","simple filename");
    call("<function=write>" PATH PATH "</function>","Invalid");
    call(WRITE "extra","Invalid");
    keys[count++]=OPTIONS;
    tap(CIRCLE);
    call(WRITE,"declined");
    call(READ,"not found");
    tap(OPTIONS);
    call(WRITE,"saved");
    assert(!strcmp(activity,"Saved a.c"));
    call("<function=list></function>","a.c\n");
    call(READ,"abc");
    assert(!strcmp(activity,"Read a.c"));
    tap(CIRCLE);
    call(EDIT,"declined");
    call(READ,"abc");
    tap(OPTIONS);
    call(EDIT,"saved");
    call(READ,"aBc");
    call(EDIT,"match exactly once");

    assert(!unlink("workspace/a.c"));
    assert(!symlink("../outside","workspace/a.c"));
    call(READ,"Cannot read");
    call(WRITE,"Cannot read");
    assert(!unlink("workspace/a.c"));
    char lines[18];
    memset(lines,'\n',17);
    lines[17]=0;
    tap(OPTIONS); tap(DOWN); tap(OPTIONS);
    assert(ps5_ui_review("file",lines,false));
    assert(next==count);
    ps5_ui_close();
    cfg.ui=PS5_UI_AGENT;
    keys[count++]=0;
    assert(ps5_ui_open(&cfg) && ps5_ui_start() && mode==AGENT);
    ps5_ui_close();
    assert(!rmdir("workspace") && !chdir("/") && !rmdir(tmpdir));
    puts("PS5 UI and workspace tests passed");
}
