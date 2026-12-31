static void muse_message_begin(q36_engine *e,q36_tokens *t,const char *role) {
    q36_tokens_push(t,e->vocab.im_start_id);
    q36_tokenize_text(e,!strcmp(role,"assistant") ? "assistant to=user" : role,t);
    q36_tokens_push(t,e->vocab.content_text_id);
}

static void muse_text(q36_engine *e,q36_tokens *t,const char *content) {
    char *text=xmalloc(2*strlen(content)+1), *p=text;
    while (*content) {
        *p++=*content++;
        if (p[-1]=='<' && (*content=='|' || !strncmp(content,"image>",6) ||
                           !strncmp(content,"video>",6))) *p++=' ';
    }
    *p=0;
    q36_tokenize_text(e,text,t);
    free(text);
}

static void muse_message(q36_engine *e,q36_tokens *t,const char *role,const char *content) {
    muse_message_begin(e,t,role);
    muse_text(e,t,content);
    q36_tokens_push(t,e->vocab.eos_id);
}

/* Fold the first system message into the native header once, when we know
 * the requested effort. Muse always reasons, including at the lowest level. */
int q36_muse_prepare_system(q36_engine *e,q36_tokens *t,q36_think_mode mode,const char *first_tool) {
    if (!q36_engine_is_muse(e)) return 0;
    int shift=0;
    if (t->len && t->v[0]==e->vocab.bos_id) {
        q36_tokens prefix={0};
        int at=1;
        if (t->len>=4 && t->v[1]==e->vocab.im_start_id &&
            t->v[2]==vocab_lookup(&e->vocab,"system") && t->v[3]==e->vocab.content_text_id) {
            at=4;
            while (at<t->len && t->v[at]!=e->vocab.eos_id) at++;
            if (at<t->len) at++;
        }
        /* Restored turns keep the date on which the conversation began. */
        q36_tokenize_rendered_chat(e,"<|begin_of_text|><|start|>system<|message|>"
                 "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                 "Knowledge cutoff: 2026-02-28.\n\nCurrent date:",&prefix);
        bool installed=at>=prefix.len && !memcmp(t->v,prefix.v,prefix.len*sizeof(int));
        const char *level=mode==Q36_THINK_MEDIUM ? "32" : mode==Q36_THINK_HIGH ? "256" :
                          mode==Q36_THINK_XHIGH || mode==Q36_THINK_MAX ? "512" : "8";
        if (installed) {
            /* Each strength is one token. The last label in the system
             * message follows any instructions supplied by the user. */
            int start=prefix.len;
            prefix.len=0;
            q36_tokenize_text(e,"Reasoning strength: ",&prefix);
            for (int i=at-1-prefix.len;i>=start;i--) {
                if (memcmp(t->v+i,prefix.v,prefix.len*sizeof(int))) continue;
                t->v[i+prefix.len]=vocab_lookup(&e->vocab,level);
                break;
            }
            q36_tokens_free(&prefix);
        } else {
            char text[64];
            time_t now=time(NULL);
            struct tm tm;
            localtime_r(&now,&tm);
            strftime(text,sizeof(text)," %Y-%m-%d.\n\n",&tm);
            q36_tokenize_text(e,text,&prefix);
            if (at>5) {
                for (int i=4;i<at-1;i++) q36_tokens_push(&prefix,t->v[i]);
                q36_tokenize_text(e,"\n\n",&prefix);
            }
            snprintf(text,sizeof(text),"Reasoning strength: %s.\n\n",level);
            q36_tokenize_text(e,text,&prefix);
            const char *recipients=
                "Use the appropriate recipient for each message:\n\n"
                "- \"self\": private reasoning and tool planning.\n"
                "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
                "%s- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply.\n"
                "\n# Valid recipients: \"self\", \"commentary\", %s%s%s\"user\".";
            const char *tool=first_tool ? "- \"tool\" or \"[tool name]\": the name of the tool to call.\n" : "";
            size_t n=strlen(recipients)+strlen(tool)+(first_tool ? strlen(first_tool) : 0)+32;
            char *rules=xmalloc(n);
            snprintf(rules,n,recipients,tool,first_tool ? "\"[func_name] (e.g., " : "",
                     first_tool ? first_tool : "",first_tool ? ")\", " : "");
            muse_text(e,&prefix,rules);
            free(rules);
            q36_tokens_push(&prefix,e->vocab.eos_id);
            shift=prefix.len-at;
            for (int i=at;i<t->len;i++) q36_tokens_push(&prefix,t->v[i]);
            q36_tokens_free(t);
            *t=prefix;
        }
    }
    return shift;
}

bool q36_muse_message_boundary(void *engine,int token) {
    q36_engine *e=engine;
    return token==e->vocab.im_end_id || token==e->vocab.eos_id || token==e->vocab.im_start_id;
}

/* The recipient is ordinary BPE text. Interpret it only between the start
 * of the assistant header and the message delimiter. */
char *q36_chat_stream_text(q36_engine *e,int token,bool show,q36_chat_stream *s,size_t *len) {
    if (!q36_engine_is_muse(e)) return q36_chat_token_text(e,token,show,&s->thinking,len);
    q36_vocab *v=&e->vocab;
    const char *piece="";
    if (q36_muse_message_boundary(e,token)) {
        if (s->body && s->thinking && show) piece="</think>";
        *s=(q36_chat_stream){0};
    } else if (!s->body) {
        static const char self[]="=self";
        if (token==v->content_text_id) {
            s->body=true;
            s->thinking=s->self_prefix==sizeof(self)-1;
            if (s->thinking && show) piece="<think>";
        } else {
            size_t n;
            char *text=q36_token_text(e,token,&n);
            for (size_t i=0;i<n;i++) {
                unsigned char c=text[i];
                if (isspace(c)) continue;
                if (c=='=') s->self_prefix=1;
                else if (s->self_prefix<sizeof(self)-1 && c==self[s->self_prefix]) s->self_prefix++;
                else s->self_prefix=0;
            }
            free(text);
        }
    } else if (show || !s->thinking) {
        return q36_token_text(e,token,len);
    }
    if (len) *len=strlen(piece);
    return q36_strdup(piece);
}
