static void muse_message(q36_engine *e,q36_tokens *t,const char *role,const char *content) {
    q36_tokens_push(t,e->vocab.im_start_id);
    q36_tokenize_text(e,!strcmp(role,"assistant") ? "assistant to=user" : role,t);
    q36_tokens_push(t,e->vocab.content_text_id);
    char *text=xmalloc(2*strlen(content)+1), *p=text;
    while (*content) {
        *p++=*content++;
        if (p[-1]=='<' && (*content=='|' || !strncmp(content,"image>",6) ||
                           !strncmp(content,"video>",6))) *p++=' ';
    }
    *p=0;
    q36_tokenize_text(e,text,t);
    free(text);
    q36_tokens_push(t,e->vocab.eos_id);
}

/* Fold the first system message into the native header once, when we know
 * the requested effort. Muse always reasons, including at the lowest level. */
static int muse_assistant(q36_engine *e,q36_tokens *t,q36_think_mode mode) {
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
        char date[16], text[256];
        time_t now=time(NULL);
        struct tm tm;
        localtime_r(&now,&tm);
        strftime(date,sizeof(date),"%Y-%m-%d",&tm);
        int level=mode==Q36_THINK_MEDIUM ? 32 : mode==Q36_THINK_HIGH ? 256 :
                  mode==Q36_THINK_XHIGH || mode==Q36_THINK_MAX ? 512 : 8;
        snprintf(text,sizeof(text),"<|begin_of_text|><|start|>system<|message|>"
                 "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                 "Knowledge cutoff: 2026-02-28.\n\nCurrent date: %s.\n\n",date);
        q36_tokenize_rendered_chat(e,text,&prefix);
        /* A previous turn has already installed the header. */
        bool installed=at>=prefix.len && !memcmp(t->v,prefix.v,prefix.len*sizeof(int));
        if (!installed) {
            if (at>5) {
                for (int i=4;i<at-1;i++) q36_tokens_push(&prefix,t->v[i]);
                q36_tokenize_text(e,"\n\n",&prefix);
            }
            snprintf(text,sizeof(text),"Reasoning strength: %d.\n\n",level);
            q36_tokenize_text(e,text,&prefix);
            q36_tokenize_rendered_chat(e,
                "Use the appropriate recipient for each message:\n\n"
                "- \"self\": private reasoning and tool planning.\n"
                "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
                "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply.\n"
                "\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>",&prefix);
            shift=prefix.len-at;
            for (int i=at;i<t->len;i++) q36_tokens_push(&prefix,t->v[i]);
            q36_tokens_free(t);
            *t=prefix;
        } else q36_tokens_free(&prefix);
    }
    q36_tokenize_rendered_chat(e,"<|start|>assistant",t);
    return shift;
}

/* The recipient is ordinary BPE text. Interpret it only between the start
 * of the assistant header and the message delimiter. */
char *q36_chat_stream_text(q36_engine *e,int token,bool show,bool *thinking,bool *body,size_t *len) {
    if (!q36_engine_is_muse(e)) return q36_chat_token_text(e,token,show,thinking,len);
    q36_vocab *v=&e->vocab;
    const char *piece="";
    if (token==v->im_end_id || token==v->eos_id || token==v->im_start_id) {
        if (*body && *thinking && show) piece="</think>";
        *thinking=*body=false;
    } else if (!*body) {
        if (token==v->content_text_id) {
            *body=true;
            if (*thinking && show) piece="<think>";
        } else if (token==vocab_lookup(v,"=self")) *thinking=true;
    } else if (show || !*thinking) {
        return q36_token_text(e,token,len);
    }
    if (len) *len=strlen(piece);
    return q36_strdup(piece);
}
