#include "ui.h"
#include "loader.h"
#include <ps5platform/kernel.h>
#include <ps5platform/videoout.h>

int sceUserServiceInitialize(const void *);
int sceUserServiceGetInitialUser(int *);
int scePadInit(void);
int scePadOpen(int, int, int, const void *);
int scePadReadState(int, void *);
int scePadClose(int);

enum { ALIGNMENT = 2<<20, FRAME = 10<<20, TILES = SCREEN_W/128 };
_Static_assert(SCREEN_W%128 == 0 && TILES*((SCREEN_H+127)/128)*65536 <= FRAME,
               "display allocation must cover all the tiles");
static int video = -1, pad = -1;
static int64_t physical = -1, flip;
static void *frames;
static bool registered;

/* VideoOut scans 128x128 BGRA tiles in SW_64KB_R_X order. Cache the
 * inverse permutation so stores to write-combined memory are sequential. */
static unsigned source[128*128];
static unsigned slot(unsigned x, unsigned y) {
    return (x&3) ^ ((y&7)<<2) ^ ((x&28)<<3) ^ ((y&120)<<3) ^
           ((x&64)<<2) ^ ((x&32)<<4) ^ ((y&8)<<7) ^
           ((x&80)<<7) ^ ((y&64)<<6);
}

void ps5_video_close(void) {
    if (pad >= 0) scePadClose(pad);
    if (video >= 0) {
        if (registered) sceVideoOutUnregisterBuffers(video,0);
        sceVideoOutClose(video);
    }
    if (frames) sceKernelMunmap(frames,FRAME*2);
    if (physical >= 0) sceKernelReleaseDirectMemory(physical,FRAME*2);
    video = pad = -1;
    registered = false;
    frames = NULL;
    physical = -1;
}

bool ps5_video_open(void) {
    int user, rc = sceUserServiceInitialize(NULL);
    Q36_PS5_LOG("q36-ps5: user service %x\n",rc);
    if ((rc=sceUserServiceGetInitialUser(&user)) < 0) goto fail;
    scePadInit();
    pad = scePadOpen(user,0,0,NULL);
    if (pad < 0) { rc=pad; goto fail; }
    video = sceVideoOutOpen(PS5_VIDEO_OUT_USER_SYSTEM,0,0,NULL);
    if (video < 0) { rc=video; goto fail; }
    rc = sceKernelAllocateDirectMemory(0,sceKernelGetDirectMemorySize(),FRAME*2,
                                       ALIGNMENT,3,&physical);
    if (rc < 0) goto fail;
    rc = sceKernelMapDirectMemory(&frames,FRAME*2,0x33,0,physical,ALIGNMENT);
    if (rc < 0) goto fail;
    for (unsigned y=0;y<128;y++) for (unsigned x=0;x<128;x++)
        source[slot(x,y)] = y*SCREEN_W+x;
    struct ps5_video_out_buffer buffers[] = {{.data=frames}, {.data=(char *)frames+FRAME}};
    _Alignas(16) unsigned char attr[PS5_VIDEO_OUT_ATTRIBUTE_BYTES] = {0};
    sceVideoOutSetBufferAttribute2(attr,PS5_VIDEO_OUT_PIXEL_FORMAT_B8G8R8A8_SDR,
        PS5_VIDEO_OUT_TILING_64KB_R_X,SCREEN_W,SCREEN_H,0,0,0);
    rc = sceVideoOutRegisterBuffers2(video,0,0,buffers,2,attr,0,NULL);
    if (rc < 0) goto fail;
    registered = true;
    flip = 0;
    Q36_PS5_LOG("q36-ps5: display %dx%d, controller open\n",SCREEN_W,SCREEN_H);
    return true;
fail:
    Q36_PS5_LOG("q36-ps5: display or controller initialization failed %x\n",rc);
    ps5_video_close();
    return false;
}

bool ps5_present(const uint32_t *pixels) {
    int page = flip & 1;
    uint32_t *dst = (uint32_t *)((char *)frames+page*FRAME);
    /* Never write the buffer still on screen. */
    for (int i=0;flip && sceVideoOutIsFlipPending(video)>0;i++) {
        if (i==250) return false;
        usleep(1000);
    }
    for (int y=0;y<SCREEN_H;y+=128) for (int x=0;x<SCREEN_W;x+=128) {
        const uint32_t *tile = pixels+y*SCREEN_W+x;
        for (unsigned i=0;i<128*128;i++) *dst++=tile[source[i]];
    }
    __asm__ volatile("sfence" ::: "memory");
    int rc = sceVideoOutSubmitFlip(video,page,PS5_VIDEO_OUT_FLIP_VSYNC,++flip);
    if (rc < 0) Q36_PS5_LOG("q36-ps5: display flip failed %x\n",rc);
    return rc >= 0;
}

unsigned ps5_buttons(void) {
    /* Only the button word and left stick are needed. Leave room for
     * the aligned motion samples, touch data and extended pad fields. */
    _Alignas(16) struct { uint32_t buttons; uint8_t x,y,rest[250]; } p = {0};
    if (scePadReadState(pad,&p) < 0) return 0;
    if (p.x || p.y) {
        if (p.x<48) p.buttons|=LEFT;
        if (p.x>207) p.buttons|=RIGHT;
        if (p.y<48) p.buttons|=UP;
        if (p.y>207) p.buttons|=DOWN;
    }
    return p.buttons;
}
