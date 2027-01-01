# Native Coding Agent

[README](../README.md#native-agent) | [Server clients](CLIENTS.md)

`q36-agent` runs inference directly, without a separate HTTP server. It
keeps the transcript and live model state together, shows prefill progress,
and uses the loaded model's native tool format. Built-in tools cover files,
search, shell commands, processes, and the web.

The `write` tool preserves `content` byte for byte by default. Set
`final_newline` to `true` to add a line feed if the content lacks one.
This keeps the file ending independent of the line break that separates
a tool argument from its closing tag.

Start the agent in your project:

```sh
./q36-agent --chdir /path/to/project
```

Omit `--chdir` to work in the current directory. Use `-m FILE` to choose
another [supported model](MODELS.md). For a single task:

```sh
./q36-agent --non-interactive -p "Inspect the tests and fix the failure."
```

For [Muse Glimmer](MODELS.md#muse-glimmer-15-30b) on Vulkan, pass `--vision FILE`
to enable `view_image` and `--mtp FILE` to use the DFlash2 head.

For [NemoChonk Nano](MODELS.md#nemochonk-nano-95b-a7b) on one BC-250,
start with SSD streaming. Press Tab at an idle prompt to change
[reasoning effort](#generation-and-thinking).

```sh
./q36-agent --vulkan --ssd-streaming --think-low --ctx 32768 \
  -m gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
```

## Optional Chat Completions endpoint

Local inference is the default. When libcurl is available at build time,
the agent can also use an OpenAI-compatible Chat Completions base URL.
Set `AGENT_CURL_LIBS=` at build time to omit this client.

```sh
./q36-agent --api http://127.0.0.1:8080/v1 -m MODEL_ID
```

With `--api`, the agent reads an optional bearer token from `Q36_API_KEY`.
Use HTTPS for authenticated remote connections. At an idle prompt, switch
with `/connect BASE_URL MODEL_ID` or `/connect HOST PORT`. Add
`@Q36_API_KEY` to the URL form to use the environment key. A bare
`/connect` reuses the last endpoint. Keep secrets out of the command line.

**Only connect to a trusted service.** The next request sends the retained
conversation, including tool results and images. Tools still read files,
write files and run shell commands on this computer. The API prompt shows
`[API]`. Use `/new` before the next request to start a fresh chat.

Use `/local` to resume the loaded model, or `/local FILE.gguf` if you
started with `--api`. The agent imports new messages without executing past
tool calls. Use `/compact` if the conversation exceeds the local context.
Saving requires a local model. An API-only chat ends when the process exits.

## Generation and thinking

`--mtp` uses the same Vulkan verifier as the CLI and server. The agent streams
accepted tokens individually and decodes tags, thinking closure, and automatic
edit-old shortening one token at a time. Tool calls therefore finish before
the next assistant round, and the transcript stays aligned with the live KV.

Adaptive thinking closure starts after 50000 thinking tokens by default. For
budgets of at least 8000, its allowed `</think>` rank rises to the top 64 over
the next `min(N/2, 8192)` tokens, where `N` is `--thinking-budget`. Smaller
budgets keep the previous ranking schedule. The rank can rise further if
thinking continues. This is a soft budget; `--tokens` is the hard output limit.

The agent also checks for exact repetition within each thinking block.
A cycle of up to 2,048 tokens must repeat at least three times and cover
at least 384 consecutive tokens. All models use the same threshold.
The check runs about every 32 tokens, between decode batches.

When a loop is detected, the agent adds a brief reminder inside the
reasoning block and closes it using the model's own control token. Both
count toward `--tokens`. The agent skips the intervention if there is
insufficient room to resume. Each new thinking block starts a fresh check.
Replies and tool arguments are excluded.

Use `/loop-escaping` to check the setting or `/loop-escaping on` and
`/loop-escaping off` to change it while the agent is working. Recovery
starts enabled unless you pass `--no-loop-escaping`.

The agent also compares consecutive rounds of one to three tool calls.
When the assistant repeats a cycle twice with identical replies and results,
the next matching call is skipped. Another immediate repeat stops the turn.
Image reads, running jobs, job control and paginated output are exempt.

Press **Tab** at an empty idle prompt to cycle the model's supported thinking levels.
The footer shows the selected level and, while thinking is on, the budget.
Tab leaves `--thinking-budget` unchanged.

| Model | Tab cycle |
|---|---|
| Qwen4-35B-A3B | off → low → high → xhigh → off |
| Qwen3.8, Muse Glimmer 1.5 | low → medium → high → xhigh → low |
| Inkling 2 Mini | off → minimal → low → medium → high → xhigh → off |
| NemoChonk Nano | low → high → max → low |
| Qwen3.6 | off ↔ on |

NemoChonk starts at `high`. Select `--think-low`, `--think` or `--think-max`
at startup. Its native `max` works at any context size. `--nothink` hides
reasoning and requests `low` because the model has no native off level.
Tab updates the settings before the first user message on the next turn,
so changing effort can require another prefill of the conversation.

Qwen4 starts at `high`. Use `--nothink`, `--think-low`, `--think` or
`--think-xhigh` to choose the initial level. Qwen4 maps `--think-minimal`
to low, `--think-medium` to high and `--think-max` to xhigh. Qwen4,
Muse and Inkling put effort near the start of the prompt. After a change the next
reply can take longer because the model reads the conversation again.

With Qwen3.8-27B, `--thinking-budget` selects `low` through 8000 tokens,
`medium` through 16000, `high` through 24000 and `xhigh` above 24000.
The default is `xhigh` with a 50000-token closure target. `high` uses
Qwen3.8's native `xhigh` instruction. An explicit `--think-low`,
`--think-medium`, `--think` or `--think-xhigh` overrides the starting mode
without changing the budget.

Agent user and system messages accept `<|think_on|>` and `<|think_off|>`.
The marker is removed before rendering and remains in effect for later turns.
Historical thinking stays in the append-only transcript until compaction.

## Context and runtime

The default context is 100,000 tokens. Use `--ctx` to change it.
Nano always uses [FP8 K, V and index keys](KV_CACHE.md#nemochonk-nano)
on Vulkan, including SSD streaming. Leave `-ctk` and `-ctv` unset for Nano.

Other models use [resident Vulkan defaults](KV_CACHE.md#precision) or F16
KV with SSD streaming. Pass `-ctk q8_0 -ctv q4_0` to force that pair on
models with configurable KV. CPU uses F16. Resident Metal uses Q8_0 keys,
Q4_0 values and an automatic prefill width of 1,024 tokens.
See [Metal](METAL.md#server-and-agent) for Apple Silicon examples.

`q36-agent --chdir` loads its model and runtime assets from the launch directory,
then changes to the requested project for agent tools. Built-in path tools also
expand `~` to the current user's home directory.

## Compaction and recall

The agent normally compacts at 70% context use or when it needs space for
the next operation. Use `/compact` to request it sooner. The summary starts
with the current objective, latest evidence and next step. Hidden reasoning
uses only spare space outside the summary budget. The agent keeps recent turns
and prefers boundaries that keep tool calls with their results.
On NemoChonk the agent keeps a single settings block and places the
session clock before the native tool list. It drops completed assistant
reasoning from the retained history and preserves unfinished calls.
There is no periodic system prompt reminder.
Compaction messages and summaries stay out of redirected stdout.

The agent leaves oversized messages out of the conversation. Before the
next accepted request, it reminds Qwen4 how to call tools and that the
rejected message was discarded. Repeated rejections share one reminder.
The agent skips it if it would trigger compaction. Starting or loading a
session clears any pending reminder.

If a long tool call reaches the context reserve, the agent can compact earlier
turns once and resume the same call with the original token limit. If this
cannot free enough space, the agent discards the unfinished call before
asking the model to retry. Only complete calls can run.

After Qwen4 opens a tool call, the agent supplies the newline and
`<function` prefix. If the model closes the call directly after a complete
parameter, the agent can insert the missing `</function>` tag. These tokens
count toward the generation limit. An unfinished parameter still fails.

The agent's bash tool receives `Q36_CHAT_LOG`, the absolute path to the
current conversation log. The agent can look up an earlier request after
compaction with a command like

```sh
grep -nF -- 'cache size' "$Q36_CHAT_LOG" | tail -10
```

Each line has a turn number and a role. Logs include user messages, visible
replies, tool summaries and interruption events. They omit hidden reasoning
and tool output. Prompts, replies, paths and short command previews can still
contain secrets. Logs are private plaintext files under `~/.q36/chatlogs`
or `$Q36_AGENT_CACHE_DIR/chatlogs` when the cache directory is overridden.
They persist even if you decline to save a session or use `/del`.

New Qwen4 sessions leave the timestamp out of the prompt so the same input
produces the same prompt tokens at different times. The bash tool receives
the session start time in `Q36_SESSION_START`. Run `date` for the current time.

## Terminal input

When a command such as `sudo` requests a terminal password, the interactive
agent opens a private prompt with input hidden. Type the password there;
Ctrl+C cancels the command. Password input is sent directly to the command,
without entering chat history, traces, or captured tool output. Other command
stdin reads receive EOF; `--non-interactive` cannot prompt for passwords.

## Hints and prefix files

Use `/hints on` for occasional short explanations of programming concepts behind
the current work, rendered as teal blockquotes. `/hints off` disables them. This
setting lasts for the current process and is reapplied after context compaction.

Both `q36` and `q36-agent` accept `--prefix-file FILE`. The file contains alternating
`USER:` and `ASSISTANT:` lines, starting with a user and ending with an assistant.
Turn content may span multiple lines. The CLI prefills this conversation before
the first interactive prompt; the agent keeps it through reset and compaction.
For example:

```text
USER: Our project uses C99 and has no external dependencies.
ASSISTANT: I will follow those constraints.
```

## Saved sessions

Sessions are stored in `~/.q36/kvcache`. Use `/save` to persist the current
session, `/list` to show saved sessions, and `/switch <sha>` to resume one.
The session ID remains stable across later saves. `/del <sha>` removes a saved
session. `/strip <sha>` keeps its transcript and title but removes the KV
payload. Switching to a stripped session rebuilds the KV cache from the
saved conversation. All single-device Vulkan models and
[two-board Vulkan pipelines](DISTRIBUTED.md#disk-checkpoints) support
[direct text checkpoint restore](KV_CACHE.md#what-restores-without-prefill)
with matching weights, layout and draft configuration. Loading a token-only
checkpoint rebuilds the context. Use `/save` to upgrade it.

`/save` also bookmarks the current log position. `/switch` copies the log
up to that point into a fresh file, so messages written after the save stay
on their original branch. For older saves or missing logs, the agent rebuilds
what it can from the saved transcript and marks the gap.

Exiting during generation stops the worker before asking whether to save.
Image sessions save the original image bytes and exact token positions.
The save file contains a copy of each retained image, including after
`/strip`. Reopen with the same model and `--vision FILE`. The agent
re-encodes the images and rebuilds the KV cache even if the original paths
are gone. Declining to exit after a save failure returns to the current chat.
