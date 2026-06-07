# agent-context-slice

[![CI](https://github.com/MukundaKatta/agent-context-slice-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/agent-context-slice-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

Extract a bounded context slice from a long LLM conversation history.

When a conversation grows past a model's context window you have to decide
*which* messages to keep. `agent-context-slice` provides small, pure,
dependency-light functions that implement the common slicing strategies so you
do not have to re-write the off-by-one logic in every agent.

Messages are plain [`serde_json::Value`] objects (typically
`{"role": ..., "content": ...}`), so the crate works with whatever message shape
your provider uses without imposing its own types.

## Features

- **Tail** – keep the most recent `n` messages.
- **Head** – keep the oldest `n` messages.
- **Head + Tail** – keep an opening preamble plus the most recent turns (the most
  common chat strategy).
- **Around** – keep `n` messages centered on a specific index.
- **Middle** – keep the `n` messages in the middle, dropping both ends.
- **Stride** – downsample by keeping every `stride`-th message.
- **Character budget** – keep the most recent messages that fit within a
  character budget (a cheap, tokenizer-free proxy for a token limit).
- **count_by_role** – count messages by their `"role"` field.

Every function is non-panicking: out-of-range arguments are clamped and empty
input yields an empty result.

## Installation

Add it to your `Cargo.toml`:

```toml
[dependencies]
agent-context-slice = "0.1"
serde_json = "1"
```

Or with cargo:

```sh
cargo add agent-context-slice serde_json
```

## Usage

```rust
use agent_context_slice::{
    slice_head_and_tail, slice_tail, slice_to_char_budget, count_by_role,
};
use serde_json::json;

fn main() {
    // A long conversation history.
    let history: Vec<_> = (0..50)
        .map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            json!({ "role": role, "content": format!("message {i}") })
        })
        .collect();

    // 1. Keep the system preamble (first message) + the 8 most recent turns.
    let framed = slice_head_and_tail(&history, 1, 8);
    assert_eq!(framed.len(), 9);

    // 2. Or simply keep the 10 most recent messages.
    let recent = slice_tail(&history, 10);
    assert_eq!(recent.len(), 10);

    // 3. Or fit a rough character budget (~2000 chars), most-recent-first.
    let budgeted = slice_to_char_budget(&history, 2000);
    assert!(budgeted.len() <= history.len());

    // Inspect what you kept.
    println!("kept {} messages from {}", budgeted.len(), history.len());
    println!("user turns: {}", count_by_role(&budgeted, "user"));
}
```

## API

All functions take `&[serde_json::Value]` and return an owned
`Vec<serde_json::Value>` (except `count_by_role`, which returns `usize`).

| Function | Description |
| --- | --- |
| `slice_tail(messages, n)` | Keep the last `n` messages (most recent). |
| `slice_head(messages, n)` | Keep the first `n` messages (oldest). |
| `slice_head_and_tail(messages, head, tail)` | Keep the first `head` and last `tail` messages; returns all if they would overlap, so nothing is duplicated. |
| `slice_around(messages, center, n)` | Keep `n` messages centered on index `center`; the window shifts to stay in bounds and always contains `center`. |
| `slice_middle(messages, n)` | Keep the `n` middle messages, dropping equal amounts from each end (odd surplus trims the front). |
| `slice_stride(messages, stride)` | Keep every `stride`-th message; `stride` of `0` or `1` returns all. |
| `slice_to_char_budget(messages, max_chars)` | Keep the most recent messages whose compact JSON serialization fits within `max_chars`, in chronological order. |
| `count_by_role(messages, role)` | Count messages whose `"role"` equals `role`. |

See the [generated documentation](https://docs.rs/agent-context-slice) for the
full per-function contract and examples.

## Development

```sh
cargo build
cargo test            # unit tests + doc-tests
cargo fmt --check     # formatting
cargo clippy --all-targets -- -D warnings
```

## License

Licensed under the [MIT License](https://opensource.org/licenses/MIT).

[`serde_json::Value`]: https://docs.rs/serde_json/latest/serde_json/enum.Value.html
