#include "ui.h"
#include "loader.h"
#include "../q36_tool_text.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>

/* Use the same Qwen function and parameter format as q36-agent. The
 * console has no shell and only exposes a single flat workspace. */
const char ps5_agent_system[] =
    "You are QuarkStar Agent, a coding agent on a PS5. Work in the user's workspace. "
    "You can call list (no arguments), read (path), write (path, content), "
    "or edit (path, old, new) to replace one unique occurrence. "
    "Use simple filenames only. For a tool call output only this XML, for example:\n"
    "<tool_call>\n<function=write>\n<parameter=path>\nhello.c\n</parameter>\n"
    "<parameter=content>\nint main(void) { return 0; }\n</parameter>\n"
    "</function>\n</tool_call>\n"
    "Wait for the tool result. The user reviews changes. Never claim a change without success. "
    "Answer briefly when done. You cannot run programs.";

static const char declined[]="User declined.";

static bool filename(const char *p) {
    if (!p || !*p || *p=='.' || strlen(p)>64) return false;
    for (;*p;p++) if (!((*p>='a' && *p<='z') || (*p>='A' && *p<='Z') ||
        (*p>='0' && *p<='9') || strchr("-_.",*p))) return false;
    return true;
}

static bool printable(const char *s) {
    for (;*s;s++) if ((*s<32 || *s>126) && *s!='\n' && *s!='\t') return false;
    return true;
}

/* Return 0 for a new file, 1 for a snapshot and -1 for an unsafe target. */
static int snapshot(const char *path,char *data) {
    int fd=open(path,O_RDONLY|O_NOFOLLOW|O_NONBLOCK);
    if (fd<0) return errno==ENOENT ? 0 : -1;
    struct stat st;
    size_t n=0;
    bool ok=!fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size<=PS5_FILE_MAX;
    while (ok && n<=PS5_FILE_MAX) {
        ssize_t got=read(fd,data+n,PS5_FILE_MAX+1-n);
        if (got<0 && errno==EINTR) continue;
        if (got<=0) { ok=got==0; break; }
        n+=got;
    }
    close(fd);
    if (!ok || n>PS5_FILE_MAX || memchr(data,0,n)) return -1;
    data[n]=0;
    return printable(data) ? 1 : -1;
}

static const char *change(const char *path,const char *name,int exists,
                          const char *before,const char *after) {
    if (!printable(after) || strlen(after)>PS5_FILE_MAX) return "Only ASCII text up to 8192 bytes is supported.";
    if (!ps5_ui_review(name,after,exists)) return declined;
    char check[PS5_FILE_MAX+1], tmp[512];
    if (snapshot(path,check)!=exists || (exists && strcmp(before,check)))
        return "File changed during review. No changes applied.";
    snprintf(tmp,sizeof(tmp),"%s.tmp-",path);
    int fd=open(tmp,O_CREAT|O_EXCL|O_WRONLY,0600);
    if (fd<0) return "Cannot stage the file.";
    bool ok=ps5_write(fd,after,strlen(after));
    if (close(fd) || !ok || rename(tmp,path)) {
        unlink(tmp);
        return "Could not save file.";
    }
    ps5_ui_tool("Saved",name);
    return "File saved.";
}

static const char *tool(const char *directory,const char *op,const char *name,
                        const char *content,const char *old,const char *next,
                        char *out,size_t cap) {
    char dir[320], path[400], data[PS5_FILE_MAX+1];
    if (snprintf(dir,sizeof(dir),"%s/workspace",directory)>=(int)sizeof(dir))
        return "Workspace path too long.";
    if (mkdir(dir,0700) && errno!=EEXIST) return "Cannot create workspace.";
    int folder=open(dir,O_RDONLY|O_DIRECTORY|O_NOFOLLOW);
    if (folder<0) return "Cannot open workspace directory.";
    if (!strcmp(op,"list")) {
        DIR *d=fdopendir(folder);
        if (!d) { close(folder); return "Cannot list workspace."; }
        size_t n=0;
        struct dirent *entry;
        errno=0;
        while ((entry=readdir(d))) {
            if ((entry->d_type!=DT_REG && entry->d_type!=DT_UNKNOWN) || !filename(entry->d_name)) continue;
            if (n+strlen(entry->d_name)+2>cap) break;
            n+=snprintf(out+n,cap-n,"%s\n",entry->d_name);
        }
        bool failed=!entry && errno;
        closedir(d);
        if (failed) return "Cannot list workspace.";
        ps5_ui_tool("Listed workspace",NULL);
        return n ? NULL : "Empty workspace.";
    }
    close(folder);
    if (!filename(name)) return "Use a simple filename without directories.";
    snprintf(path,sizeof(path),"%s/%s",dir,name);
    int exists=snapshot(path,data);
    if (exists<0) return "Cannot read file. Use ASCII text up to 8192 bytes.";
    if (!strcmp(op,"write") && content) return change(path,name,exists,data,content);
    if (!exists) return "File not found.";
    if (!strcmp(op,"read")) {
        snprintf(out,cap,"%s",data);
        ps5_ui_tool("Read",name);
        return NULL;
    }
    if (!strcmp(op,"edit") && old && *old && next) {
        char *at=strstr(data,old);
        if (!at || strstr(at+1,old)) return "Old text must match exactly once.";
        char *end=at+strlen(old);
        *at=0;
        char result[PS5_FILE_MAX+1];
        if (snprintf(result,sizeof(result),"%s%s%s",data,next,end)>PS5_FILE_MAX)
            return "Edited file too large.";
        *at=*old;
        return change(path,name,1,data,result);
    }
    return "Unsupported tool or missing arguments.";
}

static char *skip_space(char *p) {
    while (*p && strchr(" \r\n\t",*p)) p++;
    return p;
}

bool ps5_agent_pending(const char *text) {
    while (*text && strchr(" \r\n\t",*text)) text++;
    return !strncmp(text,"<tool_call>",11);
}

int ps5_agent_call(const char *directory,char *response,char *result,size_t cap) {
    char *p=skip_space(response);
    if (strncmp(p,"<tool_call>",11)) return PS5_AGENT_TEXT;
    ps5_ui_tool("No change",NULL);
    snprintf(result,cap,"Invalid tool call. Use a single complete XML call.");
    p=skip_space(p+11);
    if (strncmp(p,"<function=",10)) return PS5_AGENT_RESULT;
    char *op=p+10, *end=strchr(op,'>');
    if (!end) return PS5_AGENT_RESULT;
    *end=0;
    p=skip_space(end+1);
    const char *names[]={"path","content","old","new"};
    char *args[4]={0};
    while (!strncmp(p,"<parameter=",11)) {
        char *name=p+11;
        end=strchr(name,'>');
        if (!end) return PS5_AGENT_RESULT;
        *end=0;
        unsigned i=0;
        while (i<4 && strcmp(name,names[i])) i++;
        if (i==4 || args[i]) return PS5_AGENT_RESULT;
        char *value=end+1;
        if (*value=='\n') value++;
        end=strstr(value,"</parameter>");
        if (!end) return PS5_AGENT_RESULT;
        p=skip_space(end+12);
        if (end>value && end[-1]=='\n') end--;
        *end=0;
        q36_tool_text_unescape(value,"</parameter>");
        args[i]=value;
    }
    if (strncmp(p,"</function>",11)) return PS5_AGENT_RESULT;
    p=skip_space(p+11);
    if (strncmp(p,"</tool_call>",12) || *skip_space(p+12)) return PS5_AGENT_RESULT;
    const char *msg=tool(directory,op,args[0],args[1],args[2],args[3],result,cap);
    if (msg) snprintf(result,cap,"%s",msg);
    return msg==declined ? PS5_AGENT_DECLINED : PS5_AGENT_RESULT;
}
