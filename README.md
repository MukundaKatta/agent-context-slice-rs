# agent-context-slice

Extract a bounded context slice from a long LLM conversation history.

When a conversation grows beyond what fits in a model's context window, you need
to pick a sensible subset of messages to keep. `agent-context-slice` provides a
small set of composable, zero-allocation-on-the-input slicing strategies that
operate over `serde_json::Value` messages (the typical `{"role": ..., "content": ...}`
shape used by chat/agent APIs).

## Strategies

| Function | Behavior |
| --- | --- |
| `slice_tail(messages, n)` | Keep the last `n` messages (most recent). |
| `slice_head(messages, n)` | Keep the first `n` messages (oldest). |
| `slice_head_and_tail(messages, head, tail)` | Keep the first `head` and last `tail` messages. Returns all if `head + tail >= total`. |
| `slice_around(messages, center, n)` | Keep `n` messages centered at index `center`, clamped to bounds. |
| `slice_stride(messages, stride)` | Keep every `stride`-th message (downsampling). |
| `count_by_role(messages, role)` | Count messages matching a given `role`. |

Each function takes a `&[serde_json::Value]` and returns an owned `Vec<Value>`,
leaving the input untouched.

## Install

Add it to your `Cargo.toml`:

```toml
[dependencies]
agent-context-slice = "0.1"
serde_json = "1"
```

## Usage

```rust
use agent_context_slice::{slice_tail, slice_head_and_tail, count_by_role};
use serde_json::json;

let msgs: Vec<_> = (0..10)
    .map(|i| json!({"role": "user", "content": i.to_string()}))
    .collect();

// Keep only the 3 most recent messages.
let tail = slice_tail(&msgs, 3);
assert_eq!(tail.len(), 3);
assert_eq!(tail[0]["content"], "7");

// Keep the first 2 and last 3 (e.g. system/intro + recent turns).
let framed = slice_head_and_tail(&msgs, 2, 3);
assert_eq!(framed.len(), 5);

// Inspect role distribution.
assert_eq!(count_by_role(&msgs, "user"), 10);
```

## Tech stack

- Rust (edition 2021)
- [`serde_json`](https://crates.io/crates/serde_json) for the message representation

## Development

```sh
cargo build
cargo test
```

The crate ships with a unit test suite covering each slicing strategy, including
boundary cases (empty input, `n` larger than the message count, clamping at the
edges).

## License

MIT
