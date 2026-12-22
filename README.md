# Anthropic Manifold Pipe for Open WebUI

![Version](https://img.shields.io/badge/version-0.22.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)

This pipe provides seamless integration with Anthropic's Claude models for Open WebUI, enabling advanced capabilities like web search, secure code execution, and extended thinking.

## Features

- **Open WebUI Tools**: Tools enabled for a chat in Open WebUI (workspace tools, MCP servers, tool servers, and Open WebUI's builtin tools) are offered to Claude through native function calling, Open WebUI's default mode. Claude's tool calls are handed back to Open WebUI, which runs them, shows them in the chat, and calls the pipe again with the results.
- **Web Search**: Enable Claude to search the web for real-time information. On Claude 4.6+ models the pipe uses the dynamic-filtering tool version, so Claude filters results with code before they reach the context window (fewer input tokens on search-heavy turns).
- **Web Fetch**: Fetch and process content from specific URLs for deeper analysis, with the same dynamic filtering on Claude 4.6+ models.
- **Code Execution**: Run Python code in Anthropic's secure sandbox environment for calculations, data analysis, and more.
- **Extended Thinking**: Leverage Claude's extended thinking for complex problem-solving. Newer models (Opus 5.6, Sonnet 5.6, Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1, Opus 5, Fable 5, Sonnet 5, Opus 4.8/4.7/4.6, Sonnet 4.6) use **adaptive thinking** (Claude decides when and how much to think); older models use a configurable token budget. On Haiku 5.5, Opus 5 and Sonnet 5 thinking is on by default at the API level, so `ENABLE_THINKING=false` is sent as an explicit disabled config. Sonnet 5.5 rejects a disabled config, so there `ENABLE_THINKING=false` sends its lowest setting, `between_tools`: no up-front thinking, though it still thinks between tool calls. Opus 5.6 and Sonnet 5.6 always think and reject both settings, so there `ENABLE_THINKING=false` sends effort `low` (the `EFFORT` valve is ignored) and hides the reasoning. On Fable 5.2, Opus 5.5, Fable 5.1 and Fable 5 thinking cannot be turned off at all, and the valve changes nothing except hiding the reasoning.
- **Effort Control**: Guide how much adaptive-thinking models reason via the `EFFORT` valve (`low`, `medium`, `high`, `xhigh`, `max`). `xhigh` is available everywhere except Opus 4.6 / Sonnet 4.6. Leaving the valve empty uses the API default: `high` on most models, `medium` on Opus 5.6, Sonnet 5.6, Opus 5.5 and Haiku 5.5. The valve only applies while thinking is on.
- **Thinking Display**: Reasoning is streamed into Open WebUI's collapsible Thoughts section, never into the reply text. Adaptive-thinking reasoning defaults to `summarized` via the `THINKING_DISPLAY` valve; set to `omitted` for lower latency (the Thoughts section then shows a short note instead). On Opus 5.6 and Sonnet 5.6 each summary arrives only when that stretch of thinking ends, so the chat shows nothing until then. This overrides the API-level `omitted` default on Opus 5.6, Sonnet 5.6, Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1, Opus 5, Fable 5, Sonnet 5 and Opus 4.8/4.7 so it's visible the model thought. `omitted` also hides the progress notes a model writes between tool calls.
- **Thinking Across Turns**: Each thinking block's signature is sent to Open WebUI as structured `reasoning_details`, which Open WebUI stores and passes back on later requests to the same model, so thinking blocks are replayed to Claude, including through tool calls, without the signature ever appearing in the chat.
- **Preserved Thinking**: On Claude Opus 5.6, Sonnet 5.6, Fable 5.2, Fable 5.1, Opus 5.5, Sonnet 5.5 and Haiku 5.5 each thinking block is bound to the conversation prefix that produced it, so editing or regenerating an earlier message would otherwise fail the next request with a 400 (on Opus 5.6, Sonnet 5.6 and Fable 5.2, on every account). The pipe opts into `prefix_mismatch_behavior: drop_block`, and the API drops invalidated blocks (unbilled) instead of rejecting the request. Sonnet 5.5 and Haiku 5.5 with `ENABLE_THINKING=false` (`between_tools` / `disabled`) can't carry that opt-in, so the pipe doesn't replay thinking blocks there.
- **Refusal Handling**: Requests declined by Anthropic's safety classifiers (`stop_reason: "refusal"`, returned as a normal HTTP 200) surface a notice with the refusal category instead of an empty reply.
- **Prompt Caching**: Automatic caching of the conversation prefix (`ENABLE_PROMPT_CACHING` valve, on by default). Follow-up turns re-read prior history at ~10% of the input price instead of reprocessing it in full (2.5% on Fable 5.2 and 5.1, 5% on Opus 5.6, Opus 5.5, Sonnet 5.6 and Sonnet 5.5). The `CACHE_TTL` valve selects a `5m` (default) or `1h` cache lifetime.
- **Fast Mode**: Optional `FAST_MODE` valve (off by default) runs Claude Opus 5.5 and Claude Fable 5.2 with up to 2.5x faster output at twice the token price. If fast mode is out of capacity, the request is retried at standard speed instead of failing. Opus 5.6 ignores the valve, because the Claude API doesn't offer fast mode on it yet.
- **Image Processing**: Analyze images with support for both URL and base64 inputs (up to 5MB).
- **Streaming Support**: Real-time streaming of responses, including thinking blocks and code execution outputs.
- **Cost Tracking**: Track and display the cost of requests in real-time, including per-model cache-read rates, fast mode prices, and Claude Haiku 5.5's higher rate card for prompts over 100K tokens.
- **Flexible Configuration**: Manage capabilities globally with Valves, and let each user override them, including with their own API key, through User Valves.

## Supported Models

The pipe automatically handles capabilities for various Claude models, including:

- **Claude Fable** (`claude-fable-5-2`, `claude-fable-5-1`, `claude-fable-5`)
- **Claude Opus** (`claude-opus-5-6`, `claude-opus-5-5`, `claude-opus-5`, `claude-opus-4-8`, `claude-opus-4-7`, `claude-opus-4-6`, `claude-opus-4-5-20251101`)
- **Claude Sonnet** (`claude-sonnet-5-6`, `claude-sonnet-5-5`, `claude-sonnet-5`, `claude-sonnet-4-6`, `claude-sonnet-4-5-20250929` (retires 30 November 2026))
- **Claude Haiku** (`claude-haiku-5-5`, `claude-haiku-4-5-20251001`)

The model picker lists Opus 5.6, Opus 5.5, Fable 5.2, Sonnet 5.6 and Haiku 5.5. The others are commented out in `get_anthropic_models()`.

Claude Opus 5.6 (`claude-opus-5-6`) is the recommended starting point for most workloads: same prices, context window and output limit as Opus 5.5, always-on adaptive thinking and effort `medium` by default. It requires 30-day data retention, and the Claude API doesn't offer fast mode on it yet. See Anthropic's [Claude Opus 5.6 migration guide](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide).

Claude Sonnet 5.6 (`claude-sonnet-5-6`) is the fast, lower-cost tier at the same prices as Sonnet 5.5. Two things differ from Sonnet 5.5: thinking can't be turned off (`ENABLE_THINKING=false` sends effort `low`), and effort defaults to `medium` instead of `high`. See Anthropic's [Claude Sonnet 5.6 migration guide](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide).

Claude Opus 5.5 (`claude-opus-5-5`) remains available: a 1M-token context window and 128K max output, **always-on adaptive thinking** (effort defaults to `medium`), and a lower price than Opus 5 ($4/$20 per MTok, cache reads $0.20 per MTok). Like Fable 5.2, its thinking blocks are bound to the conversation prefix, which the pipe handles, and it supports fast mode ($8/$40 per MTok) — see [What's new in Claude Opus 5.5](docs/claude_opus_5-5.md).

Claude Fable 5.2 (`claude-fable-5-2`) is the highest-capability tier: 1M-token context, 128K max output, always-on adaptive thinking (effort defaults to `high`), and a lower price than Fable 5.1 ($8/$40 per MTok, cache reads $0.20 per MTok). Its thinking blocks are bound to the conversation prefix on every account, which the pipe handles, and it supports fast mode — see [What's new in Claude Fable 5.2](docs/claude_fable_5-2.md). Claude Fable 5.1 remains available.

Claude Sonnet 5.5 (`claude-sonnet-5-5`) remains available: a 1M-token context window and 128K max output, adaptive thinking on by default (effort defaults to `high`), and the same input and output price as Sonnet 5 ($2/$10 per MTok) with cheaper cache reads ($0.10 per MTok). It has no disabled thinking config, so `ENABLE_THINKING=false` sends `between_tools` instead, and like Opus 5.5 its thinking blocks are bound to the conversation prefix, which the pipe handles — see [What's new in Claude Sonnet 5.5](docs/claude_sonnet_5-5.md). Claude Sonnet 5 remains available at the same input and output price.

Claude Haiku 5.5 (`claude-haiku-5-5`) is the fastest, lowest-cost tier: 1M-token context, 128K max output, adaptive thinking on by default (effort defaults to `medium`), and $0.10/$0.50 per MTok for prompts up to 100K tokens ($0.50/$2.50 above that, cache included). With `ENABLE_THINKING=false` the pipe sends `disabled`, and like Sonnet 5.5 its thinking blocks are bound to the conversation prefix — see [What's new in Claude Haiku 5.5](docs/claude_haiku_5-5.md). Claude Haiku 4.5 remains available.

Claude Opus 5 (`claude-opus-5`) remains available: adaptive thinking on by default (can be disabled at effort `high` or below), the full `low`-`max` effort range, and $5/$25 per MTok. See [What's new in Claude Opus 5](docs/claude_opus_5.md).

Claude Fable 5.1 (`claude-fable-5-1`, $10/$50 per MTok, cache reads $0.25 per MTok) and Claude Fable 5 remain available — see [What's new in Claude Fable 5.1](docs/claude_fable_5-1.md).

Claude Opus 4.8 remains available; see [What's new in Claude 4.8](docs/claude_4-8.md).

## Configuration

You can configure the pipe using **Valves** (set by the admin in **Admin Panel** -> **Functions**) and **User Valves** (set by each user in a chat's **Controls** panel, under **Valves**; admins can hide that panel from users with the chat valves permission).

User valves override the admin valves of the same name for that user only: `ANTHROPIC_API_KEY`, `MAX_TOKENS`, `ENABLE_THINKING`, `EFFORT`, `THINKING_DISPLAY`, `THINKING_BUDGET`, `ENABLE_PROMPT_CACHING` and `CACHE_TTL`. A user valve left at **Default** uses the admin's setting; only a valve switched to **Custom** overrides it. A `max_tokens` set in a model's advanced parameters takes precedence over both.

A user's own `ANTHROPIC_API_KEY` is used instead of the admin's key. With the admin valve `REQUIRE_USER_API_KEY` on, the admin's key is never used: a user without their own key gets a message asking them to add one. `FAST_MODE` and `REQUIRE_USER_API_KEY` are admin-only.

## Installation

1. Open your Open WebUI instance.
2. Go to **Admin Panel** -> **Functions**.
3. Click the **+ New Function** button.
4. Import the `anthropic_manifold.py` file or paste its content.
5. Save and activate the function.

## Usage

### Extended Thinking
When using a supported model, the model may utilize "thinking" blocks to reason through complex problems before answering. The reasoning streams into Open WebUI's collapsible Thoughts section above the reply.

Open WebUI keeps each thinking block's signature with the reply and passes it back to the pipe on later requests to the same model, so earlier thinking is replayed to Claude. Replies saved by earlier versions of the pipe, which stored the signature as a comment in the reply text, are still read, and the comment is stripped before the history is sent to Claude.

*Note: On budget-based models (e.g. Opus 4.5, Sonnet 4.5, Haiku 4.5), thinking requires a minimum budget of 1,024 tokens and the budget must be less than `MAX_TOKENS`. On adaptive-thinking models (Opus 5.6, Sonnet 5.6, Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1, Opus 5, Fable 5, Sonnet 5, Opus 4.8/4.7/4.6, Sonnet 4.6), the budget is ignored — Claude allocates thinking automatically, optionally guided by the `EFFORT` valve. On all of those except Opus 4.6 / Sonnet 4.6, adaptive is the only thinking mode (manual budgets are rejected by the API). Because Opus 5.6, Sonnet 5.6, Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1 and Opus 5 think by default, their `MAX_TOKENS` has to cover thinking plus the answer.*

### Open WebUI Tools
Enable tools for a model or chat as usual (workspace tools, MCP servers, tool servers). With Open WebUI's default **native** function calling, the pipe converts every tool Open WebUI offers into an Anthropic tool definition. When Claude calls tools, the pipe passes the calls to Open WebUI, which runs them (including tool approval prompts and browser-side tool servers), displays them in the chat, and calls the pipe again with the results. Thinking blocks come back with that follow-up request, as the API requires during tool use.

Tool calls are only handed over when Claude's turn actually ended to call them, never when a reply was cut off by `MAX_TOKENS` or a safety refusal. Tool names with characters the API doesn't accept (common with MCP servers) are rewritten to underscores for the API and mapped back for Open WebUI.

When the web search, URL context or code interpreter toggle is on, the pipe uses Anthropic's own server tool and drops Open WebUI's equivalent builtin (`search_web`, `fetch_url` or `execute_code`) so Claude isn't offered two tools for the same job. The web search toggle turns on web fetch as well, so Claude can still read pages a user links to once Open WebUI's `fetch_url` is dropped.

In **legacy** function calling, Open WebUI resolves tools itself before the pipe runs and injects the results into the prompt, so no tools are sent to Claude.

This relies on Open WebUI 0.10 or later, which carries `reasoning_details` between turns.

### Code Execution
If enabled, Claude can write and execute Python code. The code and its output (stdout/stderr) will be displayed in the chat:
```python
print("Hello World")
```
**Output:**
```
Hello World
```

### Prompt Caching
Enabled by default. Each request caches the conversation up to the newest message; the next turn in the same chat reads that prefix from cache at ~10% of the input price (2.5% on Fable 5.2 and 5.1, 5% on Opus 5.6, Opus 5.5, Sonnet 5.6 and Sonnet 5.5) (cache writes cost 1.25x, so caching pays for itself from the second turn onward). Cache hits require the prefix to be byte-identical, so toggling web search / code execution / thinking / fast mode or switching models mid-chat starts a fresh cache. Very short conversations below the model's minimum cacheable length (~0.5-4K tokens depending on model; 512 tokens on Opus 5.6, Sonnet 5.6, Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1 and Opus 5) are processed normally without caching. Cache read/write token counts appear in the usage stats and are included in the cost calculation.

### Fast Mode
Off by default. With the `FAST_MODE` valve on, requests to Claude Opus 5.5 and Claude Fable 5.2 are sent with `speed: "fast"`: the same model with up to 2.5x higher output tokens per second, at twice the token price (Opus 5.5 $8/$40, Fable 5.2 $16/$80 per MTok; cache multipliers apply on top). Other models ignore the valve. Fast mode has its own rate limit; if it is exhausted (429, or 529 when fast capacity is overloaded), the pipe retries the request at standard speed after the SDK's own retries, so the reply still arrives. Fast and standard requests don't share a prompt cache. The cost shown in the usage stats uses the speed the API reports for each request, and the usage stats include `speed: "fast"` when it applied.

### Web Search
Claude can perform web searches to fetch up-to-date information when enabled via the UI's web search toggle.

On Claude 4.6 and later models (Opus 5.6, Sonnet 5.6, Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1, Opus 5, Fable 5, Sonnet 5, Opus 4.8/4.7/4.6, Sonnet 4.6) the pipe sends `web_search_20260318` / `web_fetch_20260318`, which filter results with code before they enter the context window. That filtering runs in a sandbox the API provisions itself, or in the code execution tool's container when the code interpreter is on too (the API accepts `code_execution_20260120` or later alongside them, and code execution is free in those requests). Older models use the basic `web_search_20250305` / `web_fetch_20250910` versions. Claude reads its code's filtered output rather than the raw results, so these answers name their sources in the text instead of filling Open WebUI's Sources list. The filtering code is only rendered into the chat when you turned on the code interpreter yourself.

### Web Fetch
When turned on by the web search toggle, or on its own by the URL context toggle in the UI, Claude can fetch and analyze content from specific URLs. This is useful for reading documentation, analyzing web pages, or extracting information from specific websites.

Uses [suurt8ll's gemini_url_context_toggle filter](https://github.com/suurt8ll/open_webui_functions/blob/master/plugins/filters/gemini_url_context_toggle.py) to enable in the UI.

## License

MIT License - see the [LICENSE](LICENSE) file for details.
