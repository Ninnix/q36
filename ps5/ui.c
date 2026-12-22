#include "ui.h"
#include "loader.h"
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>

/* Five columns, low bit at the top. */
static const uint8_t font[][5] = {
    {0}, {0,0,95}, {0,7,0,7}, {20,127,20,127,20}, {36,42,127,42,18},
    {35,19,8,100,98}, {54,73,85,34,80}, {0,0,7}, {0,28,34,65}, {0,65,34,28},
    {20,8,62,8,20}, {8,8,62,8,8}, {0,80,48}, {8,8,8,8,8}, {0,96,96}, {32,16,8,4,2},
    {62,81,73,69,62}, {0,66,127,64}, {98,81,73,73,70}, {34,65,73,73,54},
    {24,20,18,127,16}, {39,69,69,69,57}, {60,74,73,73,48}, {1,113,9,5,3},
    {54,73,73,73,54}, {6,73,73,41,30}, {0,54,54}, {0,86,54}, {8,20,34,65},
    {20,20,20,20,20}, {0,65,34,20,8}, {2,1,81,9,6}, {62,65,93,85,94},
    {126,9,9,9,126}, {127,73,73,73,54}, {62,65,65,65,34}, {127,65,65,34,28},
    {127,73,73,73,65}, {127,9,9,9,1}, {62,65,73,73,122}, {127,8,8,8,127},
    {65,65,127,65,65}, {32,64,65,63,1}, {127,8,20,34,65}, {127,64,64,64,64},
    {127,2,12,2,127}, {127,4,8,16,127}, {62,65,65,65,62}, {127,9,9,9,6},
    {62,65,81,33,94}, {127,9,25,41,70}, {38,73,73,73,50}, {1,1,127,1,1},
    {63,64,64,64,63}, {31,32,64,32,31}, {127,32,24,32,127}, {99,20,8,20,99},
    {3,4,120,4,3}, {97,81,73,69,67}, {0,127,65,65}, {2,4,8,16,32}, {0,65,65,127},
    {4,2,1,2,4}, {64,64,64,64,64}, {0,1,2}, {32,84,84,84,120}, {127,72,68,68,56},
    {56,68,68,68,32}, {56,68,68,72,127}, {56,84,84,84,24}, {8,126,9,1,2},
    {12,82,82,82,62}, {127,8,4,4,120}, {0,68,125,64}, {32,64,68,61}, {127,16,40,68},
    {0,65,127,64}, {124,4,24,4,120}, {124,8,4,4,120}, {56,68,68,68,56},
    {124,20,20,20,8}, {8,20,20,24,124}, {124,8,4,4,8}, {72,84,84,84,36},
    {4,63,68,64,32}, {60,64,64,32,124}, {28,32,64,32,28}, {60,64,48,64,60},
    {68,40,16,40,68}, {12,80,80,80,60}, {68,100,84,76,68}, {0,8,54,65}, {0,0,127},
    {0,65,54,8}, {8,4,8,16,8}
};

enum {
    NIGHT=0x080e1b, PANEL=0x121e32, EDGE=0x273b54, DIM=0x9caec9,
    WHITE=0xf0f6ff, MINT=0x71f4cd, AMBER=0xffc780, BLUE=0x88baff
};
enum { CLI, AGENT, SERVER };
static const char *names[] = {"Chat CLI","QuarkStar Agent","HTTP server"};
static uint32_t *screen;
static const ps5_config *config;
static int mode;
static unsigned held;
static uint64_t repeat;
static bool active, failed;

static void rect(int x, int y, int w, int h, unsigned color) {
    if (x<0 || y<0 || x+w>SCREEN_W || y+h>SCREEN_H) return;
    for (int j=0;j<h;j++) {
        uint32_t *row=screen+(y+j)*SCREEN_W+x;
        for (int i=0;i<w;i++) row[i]=0xff000000|color;
    }
}

static void text(int x,int y,int scale,unsigned color,const char *s) {
    for (;*s && x+5*scale<=SCREEN_W;s++) {
        unsigned c=(unsigned char)*s;
        if ((c&192)==128) continue;
        if (c<32 || c>126) c='?';
        for (int col=0;col<5;col++) {
            unsigned bits=font[c-32][col];
            for (int row=0;bits;row++,bits>>=1)
                if (bits&1) rect(x+scale*col,y+scale*row,scale,scale,color);
        }
        x+=6*scale;
    }
}

static void star(int x,int y,int r,unsigned color) {
    for (int i=0;i<r;i++) {
        int n=(r-i)*(r-i)/(2*r);
        rect(x-n,y-i,n*2+1,1,color);
        rect(x-n,y+i,n*2+1,1,color);
        rect(x-i,y-n,1,n*2+1,color);
        rect(x+i,y-n,1,n*2+1,color);
    }
}

static void header(const char *title) {
    rect(0,0,SCREEN_W,SCREEN_H,NIGHT);
    star(121,94,42,MINT);
    text(189,72,6,WHITE,"QuarkStar");
    text(555,85,3,EDGE,"/");
    text(599,85,3,DIM,title);
    char info[80];
    snprintf(info,sizeof(info),"CTX %d   MTP %d   %s",config->ctx,config->mtp,
             config->tune ? "TUNED" : "AUTO");
    text(1824-18*strlen(info),85,3,MINT,info);
    rect(96,158,1728,2,EDGE);
    rect(96,927,1728,2,EDGE);
}

static void show(void) {
    if (!failed && !ps5_present(screen)) failed=true;
}

static unsigned key(void) {
    if (failed) return CIRCLE;
    unsigned buttons=ps5_buttons(), pressed=buttons&~held;
    uint64_t now=ps5_now_ms();
    if (buttons!=held) repeat=now+380;
    else if (now>=repeat) {
        pressed|=buttons&(UP|DOWN|LEFT|RIGHT|SQUARE);
        repeat=now+90;
    }
    held=buttons;
    return pressed;
}

static unsigned wait_key(void) {
    show();
    for (;;) {
        unsigned button=key();
        if (button) return button;
        usleep(12000);
    }
}

static void orbit(void) {
    unsigned seed=3617;
    for (int i=0;i<380;i++) {
        seed=1664525*seed+1013904223;
        int x=1080+(seed>>16)%746;
        seed=1664525*seed+1013904223;
        int y=220+(seed>>16)%636;
        if (i%43==0) star(x,y,5+i%9,BLUE);
        else rect(x,y,2,2,i%5 ? EDGE : DIM);
    }
    int x=1448,y=543;
    for (int ring=0;ring<3;ring++) {
        double angle=ring*1.0472-0.42, c=cos(angle), s=sin(angle);
        for (int i=0;i<2800;i++) {
            double t=i*0.002244, u=320*cos(t), v=112*sin(t);
            int px=x+(int)(u*c-v*s), py=y+(int)(v*c+u*s);
            rect(px,py,2,2,i<900 ? 0x4ea897 : 0x2a5265);
            if (i==180+ring*773) star(px,py,16,MINT);
        }
    }
    star(x,y,92,MINT);
    star(x,y,52,WHITE);
}

static void menu(bool loaded) {
    static const char *desc[]={"Message the model locally","Read and edit workspace files","Chat from a phone or PC"};
    static const char *symbol[]={">_","{}","//"};
    header("Launcher");
    const char *file=strrchr(config->model,'/');
    file=file ? file+1 : config->model;
    char label[94];
    snprintf(label,sizeof(label),"%.87s%s",file,strlen(file)>87 ? "..." : "");
    text(100,217,3,DIM,label);
    for (int i=0;i<3;i++) {
        int y=302+i*186;
        bool on=i==mode;
        rect(96,y,915,160,on ? MINT : PANEL);
        text(142,y+56,6,on ? NIGHT : MINT,symbol[i]);
        text(264,y+33,5,on ? NIGHT : WHITE,names[i]);
        text(264,y+99,3,on ? 0x14564f : DIM,desc[i]);
        text(938,y+63,5,on ? NIGHT : EDGE,">");
    }
    orbit();
    text(98,980,3,WHITE,"D-pad  Select     X  Open     O  Exit");
    text(1498,980,3,MINT,loaded ? "Model loaded" : "Local inference");
}

static bool choose(bool loaded) {
    for (;;) {
        menu(loaded);
        unsigned b=wait_key();
        if (b&CIRCLE) return false;
        if (b&CROSS) return true;
        if (b&(UP|LEFT)) mode=(mode+2)%3;
        if (b&(DOWN|RIGHT)) mode=(mode+1)%3;
    }
}

bool ps5_ui_open(const ps5_config *cfg) {
    config=cfg;
    mode=cfg->ui==PS5_UI_AGENT ? AGENT : CLI;
    active=failed=false;
    /* The last scan-out tile extends past the visible bottom edge. */
    screen=calloc(SCREEN_W*((SCREEN_H+127)&~127),sizeof(*screen));
    if (!screen || !ps5_video_open()) {
        free(screen);
        screen=NULL;
        return false;
    }
    held=ps5_buttons();
    return true;
}

void ps5_ui_close(void) {
    if (!screen) return;
    ps5_video_close();
    free(screen);
    screen=NULL;
}

void ps5_ui_loading(const char *message, unsigned done, unsigned total) {
    if (!screen || failed) return;
    header(names[mode]);
    text(100,385,6,WHITE,message);
    rect(100,510,1710,12,EDGE);
    if (total) {
        rect(100,510,(int)(1710ull*done/total),12,MINT);
        char value[80];
        snprintf(value,sizeof(value),"%u / %u tensors",done,total);
        text(100,579,4,MINT,value);
    }
    text(100,980,3,DIM,"The first launch can take longer while shaders compile.");
    show();
}

void ps5_ui_error(const char *message) {
    if (!screen || failed) return;
    header("Diagnostics");
    text(100,382,4,AMBER,message);
    text(100,485,3,DIM,"See smoke.log in the data directory.");
    text(100,980,3,WHITE,"O  Back");
    while (!(wait_key()&(CIRCLE|CROSS))) {}
}

bool ps5_ui_start(void) {
    if (mode!=AGENT && !choose(false)) return false;
    ps5_ui_loading("Opening model",0,0);
    return true;
}

bool ps5_ui_agent(void) { return active && mode==AGENT; }

enum { COLS=92, LINES=16 };

/* Keep a window of wrapped rows. A long reply never needs a second copy. */
static bool page(const char *s,int skip,int top,int rows) {
    char lines[LINES][COLS+1];
    int count=0;
    while (*s) {
        char *line=lines[count%rows];
        int n=0;
        while (*s && *s!='\n' && n<COLS) {
            unsigned ch=(unsigned char)*s++;
            if ((ch&192)==128) continue;
            if (ch=='\r') continue;
            if (ch=='\t') {
                do line[n++]=' '; while (n%4 && n<COLS);
            } else line[n++]=ch<32 || ch>126 ? '?' : (char)ch;
        }
        if (*s=='\n') s++;
        line[n]=0;
        count++;
        if (skip>=0 && count>=skip+rows) break;
    }
    int start=skip<0 ? (count>rows ? count-rows : 0) : skip;
    for (int i=start;i<count;i++) text(115,top+(i-start)*39,3,WHITE,lines[i%rows]);
    return *s!=0;
}

static uint64_t refresh;
static char speed[80], activity[80];

void ps5_ui_tool(const char *action,const char *name) {
    snprintf(activity,sizeof(activity),"%s %s",action,name ? name : "");
    refresh=0;
}

static void reply_header(void) {
    header(names[mode]);
    text(115,200,3,MINT,activity[0] ? activity : speed);
    if (activity[0] && strlen(activity)+strlen(speed)<92)
        text(1810-18*strlen(speed),200,3,DIM,speed);
}

bool ps5_ui_stream(const ps5_reply *reply,unsigned tokens,uint64_t elapsed) {
    if (!active) return true;
    if (key()&CIRCLE) return false;
    if (mode==SERVER) return true;
    snprintf(speed,sizeof(speed),"%u tokens    %.1f t/s",tokens,
             elapsed ? 1000.0*tokens/elapsed : 0);
    uint64_t now=ps5_now_ms();
    if (now<refresh) return true;
    refresh=now+200;
    reply_header();
    const char *body=reply->text;
    if (ps5_ui_agent() && ps5_agent_pending(body))
        body="Preparing a workspace request...";
    page(body,-1,266,LINES);
    text(98,980,3,DIM,"O  Stop and clear chat");
    show();
    return true;
}

bool ps5_ui_review(const char *file,const char *body,bool replacing) {
    int scroll=0;
    /* A button held before the preview appeared cannot approve it. */
    held|=OPTIONS;
    char title[96];
    snprintf(title,sizeof(title),"%s  %s",replacing ? "REPLACE" : "CREATE",file);
    for (;;) {
        header("Review file");
        text(115,200,3,AMBER,title);
        bool more=page(*body ? body : "[empty file]",scroll,266,LINES);
        text(98,980,3,WHITE,more ? "D-pad  Scroll     O  Decline     Read to the end to save" :
                                   "D-pad  Scroll     O  Decline     OPTIONS  Save file");
        unsigned b=wait_key();
        if (b&CIRCLE) return false;
        if ((b&OPTIONS) && !more) return true;
        if ((b&DOWN) && more) scroll++;
        if ((b&UP) && scroll) scroll--;
    }
}

static const char *layout[]={
    "1234567890" "qwertyuiop" "asdfghjkl-" "zxcvbnm.,?",
    "1234567890" "QWERTYUIOP" "ASDFGHJKL_" "ZXCVBNM:;!",
    "!@#$%^&*()" "[]{}<>=+~|" "/\\\"'\x60_:;?-" "0123456789"
};

static bool compose(char *line,const char *prompt) {
    int x=0,y=1,board=0,example=0;
    const char *presets[]={ps5_ui_agent() ?
        "Create hello.c with a simple Hello World program in C." : "Explain what a radix tree is.",
        ps5_ui_agent() ? "List the files in the workspace." : "Write a C function to reverse a string.",
        ps5_ui_agent() ? "Read hello.c and explain what it does." : "Give me a shorter example.",
        prompt};
    size_t n=strlen(line);
    for (;;) {
        header(names[mode]);
        text(102,202,3,MINT,ps5_ui_agent() ? "Workspace   /   list   read   write   edit" : "Message");
        rect(96,258,1728,144,PANEL);
        page(*line ? line : "Type a message or press R2 for a prompt.",-1,278,3);
        for (int row=0;row<4;row++) for (int col=0;col<10;col++) {
            bool on=x==col && y==row;
            int px=96+col*174,py=438+row*94;
            rect(px,py,162,82,on ? MINT : PANEL);
            char label[]={layout[board][10*row+col],0};
            text(px+70,py+23,5,on ? NIGHT : WHITE,label);
        }
        text(100,825,3,DIM,"X  Type      Square  Erase      Triangle  Space      L2  Clear");
        text(100,875,3,DIM,"L1  Case     R1  Symbols        R2  Examples / prompt.txt");
        text(100,979,3,WHITE,"D-pad  Move     O  Back");
        text(1454,975,4,MINT,"OPTIONS  Send");
        unsigned b=wait_key();
        if (b&CIRCLE) return false;
        if ((b&OPTIONS) && n) return true;
        if (b&UP) y=(y+3)%4;
        if (b&DOWN) y=(y+1)%4;
        if (b&LEFT) x=(x+9)%10;
        if (b&RIGHT) x=(x+1)%10;
        if (b&L1) board=board==1 ? 0 : 1;
        if (b&R1) board=board==2 ? 0 : 2;
        if (b&R2) {
            strcpy(line,presets[example++%4]);
            n=strlen(line);
        }
        if (b&L2) n=0;
        if ((b&SQUARE) && n) {
            n--;
            while (n && (line[n]&192)==128) n--;
        }
        if ((b&(CROSS|TRIANGLE)) && n<PS5_PROMPT_MAX)
            line[n++]=(b&TRIANGLE) ? ' ' : layout[board][y*10+x];
        line[n]=0;
    }
}

static void chat(const char *prompt,ps5_generate generate,void *state,ps5_reply *reply) {
    char line[PS5_PROMPT_MAX+1]={0};
    while (compose(line,prompt)) {
        reply->len=0;
        refresh=0;
        speed[0]=activity[0]=0;
        header(names[mode]);
        text(115,225,4,MINT,"Reading prompt...");
        page(line,-1,320,12);
        show();
        int rc=generate(state,line,reply);
        if (rc) {
            generate(state,NULL,NULL);
            if (rc!=499) ps5_ui_error(rc==413 ? "Context full. Chat cleared." : "Generation failed.");
            continue;
        }
        int scroll=0;
        for (;;) {
            reply_header();
            bool more=page(reply->len ? reply->text : "[empty response]",scroll,266,LINES);
            text(98,980,3,WHITE,"D-pad  Scroll     X  Reply     Triangle  New chat     O  Menu");
            if (more) text(1674,980,3,MINT,"More v");
            unsigned b=wait_key();
            if (b&CIRCLE) return;
            if (b&(CROSS|TRIANGLE)) {
                if (b&TRIANGLE) generate(state,NULL,NULL);
                line[0]=0;
                break;
            }
            if ((b&DOWN) && more) scroll++;
            if ((b&UP) && scroll) scroll--;
        }
    }
}

static bool temporary_key(char *out) {
    unsigned char bytes[16];
    int fd=open("/dev/urandom",O_RDONLY);
    if (fd<0) return false;
    ssize_t n=read(fd,bytes,sizeof(bytes));
    close(fd);
    if (n!=sizeof(bytes)) return false;
    for (unsigned i=0;i<sizeof(bytes);i++)
        out[i]="ABCDEFGHJKLMNPQRSTUVWXYZ23456789"[bytes[i]&31];
    out[sizeof(bytes)]=0;
    return true;
}

bool ps5_ui_server_stop(void) {
    return key()&CIRCLE;
}

void ps5_ui_server_ready(const ps5_config *cfg) {
    header(names[SERVER]);
    text(110,248,4,MINT,cfg->loopback ? "ONLINE   /   This device" : "ONLINE   /   Local network");
    char url[96];
    snprintf(url,sizeof(url),"http://%s:%d/",cfg->loopback ? "127.0.0.1" : "<PS5-IP>",cfg->port);
    text(110,356,6,WHITE,url);
    if (!cfg->loopback) text(110,468,3,DIM,"Use the console address from Network settings.");
    text(110,596,3,DIM,"Access key");
    text(110,666,5,WHITE,config->key[0] ? "Use the key in config.txt" : cfg->key);
    text(110,819,3,AMBER,"Plain HTTP. Use a trusted network only.");
    text(110,977,3,WHITE,"O  Stop server and return to menu");
    show();
}

static void server(ps5_generate generate,void *state) {
    ps5_config cfg=*config;
    if (!cfg.port) cfg.port=8080;
    if (!cfg.key[0] && !temporary_key(cfg.key)) {
        ps5_ui_error("Set a 16-96 character key in config.txt.");
        return;
    }
    if (ps5_serve(&cfg,generate,state)) ps5_ui_error("Could not run HTTP server.");
}

int ps5_ui_session(const char *prompt,ps5_generate generate,
                   void *state,ps5_reply *reply) {
    do {
        active=true;
        Q36_PS5_LOG("q36-ps5: opened %s\n",names[mode]);
        if (mode==SERVER) server(generate,state);
        else chat(prompt,generate,state,reply);
        active=false;
        generate(state,NULL,NULL);
    } while (choose(true));
    return failed ? 1 : 0;
}
