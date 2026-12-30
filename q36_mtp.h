#ifndef Q36_MTP_H
#define Q36_MTP_H

#include <stdbool.h>
#include <string.h>

/* Below this top-two logit gap, verify one proposal before drafting further. */
#define Q36_MTP_PROBE_MARGIN 1.0f

/* The target supplied first, which is not in history yet. Among the
 * longest suffix matches, keep only the continuation they share. */
static inline int q36_mtp_match(const int *history, int len, int first,
                                int *draft, int cap, int limit, int *matches, bool qwen4) {
    int minimum = qwen4 ? 4 : 12;
    if (!history || !draft || cap < 2 || len < 13 || cap > len - (minimum-1)) return 0;
    int best = -1, longest = minimum-1, common = cap, count = 0;
    int start = len > 65536 ? len - 65536 : minimum-1;
    for (int pos = start; pos <= len - cap; pos++) {
        if (history[pos] != first) continue;
        int n = 1;
        while (n < limit && n <= pos && history[pos-n] == history[len-n]) n++;
        if (n < minimum || n < longest) continue;
        if (n > longest) {
            best = pos;
            longest = n;
            common = cap;
            count = 0;
        } else {
            for (int i = 1; i < common; i++)
                if (history[best+i] != history[pos+i]) common = i;
        }
        count++;
    }
    if (best < 0) return 0;
    /* A short suffix is useful only when several occurrences agree on
     * the entire draft. Longer matches can stop at the first branch. */
    if (qwen4) {
        if (longest < 12 && (count < 2 || common < cap)) return 0;
        if (common < cap && common < 4) return 0;
    } else if (common < cap && longest <= 16) return 0;
    if (matches) *matches = count;
    memcpy(draft, history + best, (size_t)common * sizeof(int));
    return common;
}

static inline int q36_mtp_lookup(const int *history, int len, int first,
                                 int *draft, int cap) {
    return q36_mtp_match(history,len,first,draft,cap,16,NULL,false);
}

/* DSpark can verify a shorter block up to the point where repeated
 * passages diverge. After a rejection, require two agreeing occurrences
 * before retrying early. Otherwise let the head propose fresh tokens. */
static inline int q36_dspark_lookup(const int *history, int len, int first,
                                    int *draft, int cap, unsigned *skip) {
    if (cap < 3) return 0;
    int matches = 0;
    int n = q36_mtp_match(history,len,first,draft,cap,128,&matches,false);
    if (n < 3) return 0;
    if (*skip && (matches < 2 || n < cap)) {
        (*skip)--;
        return 0;
    }
    return n;
}

/* Qwen4 can verify the whole passage at once. If a 16-token suffix
 * repeats closer than one draft width, the continuation overlaps the
 * frontier. Extend that local period instead of copying a stale ending
 * from a more distant match. The target still checks every token. */
static inline int q36_q4_mtp_lookup(const int *history, int len, int first,
                                     int *draft, int cap) {
    if (!history || !draft || cap<2) return 0;
    for (int period=1;period<cap && period<=8 && len>=15+period;period++) {
        int pos=len-period;
        if (history[pos]!=first || memcmp(history+pos-15,history+len-15,15*sizeof(int))) continue;
        for (int i=0;i<cap;i++) draft[i]=history[pos+i%period];
        return cap;
    }
    return q36_mtp_match(history,len,first,draft,cap,16,NULL,true);
}

/* The first token came from the target. Each following token must be the
 * best allowed token of the preceding verified row. */
static inline int q36_mtp_accepted_prefix(const int *tokens,const int *tops,
                                          int count,int eos,int excluded) {
    if (!count) return 0;
    int n=1;
    while (n<count && tokens[n-1]!=eos) {
        int top=tops[2*(n-1)];
        if (top==excluded) top=tops[2*(n-1)+1];
        if (top!=tokens[n]) break;
        n++;
    }
    return n;
}
#endif
