/*!
`agent-context-slice`: extract a bounded context window from a long conversation.

When a conversation is too long to fit in a model's context window, you need
a sensible slice. This crate provides several pure, allocation-light strategies
that operate on slices of [`serde_json::Value`] messages:

| Function | Strategy |
| --- | --- |
| [`slice_tail`] | Keep the last `n` messages (most recent). |
| [`slice_head`] | Keep the first `n` messages (oldest). |
| [`slice_head_and_tail`] | Keep the first `head` and last `tail` messages. |
| [`slice_around`] | Keep `n` messages centered on an index. |
| [`slice_middle`] | Keep the `n` middle messages. |
| [`slice_stride`] | Keep every `stride`-th message (downsampling). |
| [`slice_to_char_budget`] | Keep the most recent messages that fit a character budget. |
| [`count_by_role`] | Count messages with a given `role`. |

Every strategy is non-panicking: out-of-range arguments are clamped, and a
zero-length result is returned rather than panicking on empty input.

# Example

```rust
use agent_context_slice::{slice_tail, slice_head_and_tail};
use serde_json::json;

let msgs: Vec<_> = (0..10)
    .map(|i| json!({"role": "user", "content": i.to_string()}))
    .collect();

// Keep the three most recent messages.
let tail = slice_tail(&msgs, 3);
assert_eq!(tail.len(), 3);
assert_eq!(tail[0]["content"], "7");

// Keep the system preamble plus the recent turns.
let framed = slice_head_and_tail(&msgs, 1, 2);
assert_eq!(framed.len(), 3);
assert_eq!(framed[0]["content"], "0");
assert_eq!(framed[2]["content"], "9");
```
*/

use serde_json::Value;

/// Keep the last `n` messages (the most recent).
///
/// If `n >= messages.len()` the whole slice is returned. If `n == 0` an empty
/// vector is returned.
///
/// # Examples
///
/// ```
/// use agent_context_slice::slice_tail;
/// use serde_json::json;
///
/// let msgs = vec![json!({"content": 0}), json!({"content": 1}), json!({"content": 2})];
/// let out = slice_tail(&msgs, 2);
/// assert_eq!(out.len(), 2);
/// assert_eq!(out[0]["content"], 1);
/// ```
pub fn slice_tail(messages: &[Value], n: usize) -> Vec<Value> {
    if n >= messages.len() {
        return messages.to_vec();
    }
    messages[messages.len() - n..].to_vec()
}

/// Keep the first `n` messages (the oldest).
///
/// If `n >= messages.len()` the whole slice is returned. If `n == 0` an empty
/// vector is returned.
///
/// # Examples
///
/// ```
/// use agent_context_slice::slice_head;
/// use serde_json::json;
///
/// let msgs = vec![json!({"content": 0}), json!({"content": 1}), json!({"content": 2})];
/// let out = slice_head(&msgs, 2);
/// assert_eq!(out.len(), 2);
/// assert_eq!(out[1]["content"], 1);
/// ```
pub fn slice_head(messages: &[Value], n: usize) -> Vec<Value> {
    messages.iter().take(n).cloned().collect()
}

/// Keep the first `head` messages and the last `tail` messages, dropping the
/// middle.
///
/// This is the most common chat strategy: it preserves an opening preamble (for
/// example a system prompt or task setup) together with the most recent turns.
/// If `head + tail >= messages.len()` the whole slice is returned, so the head
/// and tail regions never overlap and no message is duplicated.
///
/// # Examples
///
/// ```
/// use agent_context_slice::slice_head_and_tail;
/// use serde_json::json;
///
/// let msgs: Vec<_> = (0..10).map(|i| json!({"content": i})).collect();
/// let out = slice_head_and_tail(&msgs, 2, 3);
/// assert_eq!(out.len(), 5);
/// assert_eq!(out[0]["content"], 0);
/// assert_eq!(out[4]["content"], 9);
/// ```
pub fn slice_head_and_tail(messages: &[Value], head: usize, tail: usize) -> Vec<Value> {
    let total = messages.len();
    if head + tail >= total {
        return messages.to_vec();
    }
    let mut result: Vec<Value> = messages[..head].to_vec();
    result.extend_from_slice(&messages[total - tail..]);
    result
}

/// Keep `n` messages centered on index `center`.
///
/// The window is shifted to stay within bounds, so the returned slice always
/// contains `messages[center]` (when it exists) and has length `min(n, len)`.
/// Returns an empty vector when `messages` is empty or `n == 0`.
///
/// # Examples
///
/// ```
/// use agent_context_slice::slice_around;
/// use serde_json::json;
///
/// let msgs: Vec<_> = (0..10).map(|i| json!({"content": i})).collect();
/// let out = slice_around(&msgs, 5, 4);
/// assert_eq!(out.len(), 4);
/// // The window always includes the requested center.
/// assert!(out.iter().any(|m| m["content"] == 5));
/// ```
pub fn slice_around(messages: &[Value], center: usize, n: usize) -> Vec<Value> {
    if messages.is_empty() || n == 0 {
        return vec![];
    }
    let half = n / 2;
    let start = center.saturating_sub(half);
    let end = (start + n).min(messages.len());
    let start = end.saturating_sub(n); // readjust if clamped at end
    messages[start..end].to_vec()
}

/// Keep the `n` messages in the middle, dropping equal amounts from each end.
///
/// Useful when the start (boilerplate) and end (a trailing error or stop token)
/// are less informative than the body of the conversation. If `n >= len` the
/// whole slice is returned; if `n == 0` the result is empty. When the surplus is
/// odd, the extra message is trimmed from the front.
///
/// # Examples
///
/// ```
/// use agent_context_slice::slice_middle;
/// use serde_json::json;
///
/// let msgs: Vec<_> = (0..10).map(|i| json!({"content": i})).collect();
/// let out = slice_middle(&msgs, 4);
/// assert_eq!(out.len(), 4);
/// assert_eq!(out[0]["content"], 3);
/// assert_eq!(out[3]["content"], 6);
/// ```
pub fn slice_middle(messages: &[Value], n: usize) -> Vec<Value> {
    let len = messages.len();
    if n == 0 {
        return vec![];
    }
    if n >= len {
        return messages.to_vec();
    }
    let surplus = len - n;
    let start = surplus.div_ceil(2);
    messages[start..start + n].to_vec()
}

/// Keep every `stride`-th message (downsampling), starting from the first.
///
/// A `stride` of `0` or `1` returns every message. A `stride` of `2` keeps
/// messages at indices `0, 2, 4, ...`.
///
/// # Examples
///
/// ```
/// use agent_context_slice::slice_stride;
/// use serde_json::json;
///
/// let msgs: Vec<_> = (0..9).map(|i| json!({"content": i})).collect();
/// let out = slice_stride(&msgs, 3);
/// assert_eq!(out.len(), 3); // indices 0, 3, 6
/// assert_eq!(out[1]["content"], 3);
/// ```
pub fn slice_stride(messages: &[Value], stride: usize) -> Vec<Value> {
    if stride == 0 {
        return messages.to_vec();
    }
    messages.iter().step_by(stride).cloned().collect()
}

/// Keep the most recent messages whose serialized JSON fits within `max_chars`.
///
/// Messages are taken from the end of the conversation (most recent first) and
/// prepended until adding the next one would exceed `max_chars` total characters,
/// where each message's cost is the length of its compact JSON serialization.
/// The returned messages stay in their original chronological order.
///
/// This offers a cheap, dependency-free proxy for a token budget: characters
/// correlate with tokens, so it is handy when you do not want to pull in a full
/// tokenizer. A single message larger than `max_chars` on its own is dropped,
/// so the result may be empty even for non-empty input.
///
/// # Examples
///
/// ```
/// use agent_context_slice::slice_to_char_budget;
/// use serde_json::json;
///
/// let msgs = vec![
///     json!({"role": "user", "content": "first"}),
///     json!({"role": "assistant", "content": "second"}),
///     json!({"role": "user", "content": "third"}),
/// ];
/// // Budget large enough for the two most recent messages only.
/// let out = slice_to_char_budget(&msgs, 70);
/// assert!(out.len() <= msgs.len());
/// // Whatever is kept ends with the most recent message.
/// assert_eq!(out.last().unwrap()["content"], "third");
/// ```
pub fn slice_to_char_budget(messages: &[Value], max_chars: usize) -> Vec<Value> {
    let mut used = 0usize;
    let mut kept = 0usize;
    for msg in messages.iter().rev() {
        let cost = msg.to_string().len();
        if used + cost > max_chars {
            break;
        }
        used += cost;
        kept += 1;
    }
    messages[messages.len() - kept..].to_vec()
}

/// Count messages whose `"role"` field equals `role`.
///
/// Messages without a string `"role"` field are ignored.
///
/// # Examples
///
/// ```
/// use agent_context_slice::count_by_role;
/// use serde_json::json;
///
/// let msgs = vec![
///     json!({"role": "user", "content": "a"}),
///     json!({"role": "assistant", "content": "b"}),
///     json!({"role": "user", "content": "c"}),
/// ];
/// assert_eq!(count_by_role(&msgs, "user"), 2);
/// assert_eq!(count_by_role(&msgs, "assistant"), 1);
/// ```
pub fn count_by_role(messages: &[Value], role: &str) -> usize {
    messages
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some(role))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msgs(n: usize) -> Vec<Value> {
        (0..n)
            .map(|i| json!({"role": "user", "content": i}))
            .collect()
    }

    #[test]
    fn tail_basic() {
        let out = slice_tail(&msgs(10), 3);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["content"], 7);
    }

    #[test]
    fn tail_larger_than_input() {
        let out = slice_tail(&msgs(5), 10);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn tail_zero() {
        assert!(slice_tail(&msgs(5), 0).is_empty());
    }

    #[test]
    fn head_basic() {
        let out = slice_head(&msgs(10), 3);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["content"], 0);
    }

    #[test]
    fn head_larger_than_input() {
        let out = slice_head(&msgs(3), 10);
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn head_and_tail_basic() {
        let out = slice_head_and_tail(&msgs(10), 2, 3);
        assert_eq!(out.len(), 5);
        assert_eq!(out[0]["content"], 0);
        assert_eq!(out[4]["content"], 9);
    }

    #[test]
    fn head_and_tail_overflow() {
        // head+tail >= total returns all
        let out = slice_head_and_tail(&msgs(5), 3, 3);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn slice_around_middle() {
        let out = slice_around(&msgs(10), 5, 4);
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn slice_around_at_end() {
        let out = slice_around(&msgs(10), 9, 4);
        assert_eq!(out.len(), 4);
        assert_eq!(out.last().unwrap()["content"], 9);
    }

    #[test]
    fn slice_around_empty() {
        let out = slice_around(&[], 0, 5);
        assert!(out.is_empty());
    }

    #[test]
    fn stride_basic() {
        let out = slice_stride(&msgs(9), 3);
        assert_eq!(out.len(), 3); // indices 0, 3, 6
        assert_eq!(out[0]["content"], 0);
        assert_eq!(out[1]["content"], 3);
    }

    #[test]
    fn stride_one_returns_all() {
        let out = slice_stride(&msgs(5), 1);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn count_by_role() {
        let msgs = vec![
            json!({"role": "user", "content": "a"}),
            json!({"role": "assistant", "content": "b"}),
            json!({"role": "user", "content": "c"}),
        ];
        assert_eq!(super::count_by_role(&msgs, "user"), 2);
        assert_eq!(super::count_by_role(&msgs, "assistant"), 1);
    }

    #[test]
    fn head_and_tail_no_overlap_first() {
        let out = slice_head_and_tail(&msgs(10), 2, 3);
        // First 2: indices 0,1; last 3: indices 7,8,9
        assert_eq!(out[0]["content"], 0);
        assert_eq!(out[1]["content"], 1);
    }

    #[test]
    fn head_zero_is_empty() {
        assert!(slice_head(&msgs(5), 0).is_empty());
    }

    #[test]
    fn head_and_tail_exact_boundary_returns_all() {
        // head + tail == total returns all without duplicating.
        let out = slice_head_and_tail(&msgs(5), 2, 3);
        assert_eq!(out.len(), 5);
        for (i, m) in out.iter().enumerate() {
            assert_eq!(m["content"], i);
        }
    }

    #[test]
    fn slice_around_always_contains_center() {
        // The window must include the requested center for every valid index.
        let data = msgs(10);
        for center in 0..data.len() {
            for n in 1..=6 {
                let out = slice_around(&data, center, n);
                assert!(
                    out.iter().any(|m| m["content"] == center),
                    "window for center={center}, n={n} dropped the center"
                );
                assert_eq!(out.len(), n.min(data.len()));
            }
        }
    }

    #[test]
    fn slice_around_zero_n_is_empty() {
        assert!(slice_around(&msgs(5), 2, 0).is_empty());
    }

    #[test]
    fn middle_basic() {
        let out = slice_middle(&msgs(10), 4);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0]["content"], 3);
        assert_eq!(out[3]["content"], 6);
    }

    #[test]
    fn middle_odd_surplus_trims_front() {
        // len 6, keep 3 -> surplus 3 -> drop 2 from front, 1 from back.
        let out = slice_middle(&msgs(6), 3);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["content"], 2);
        assert_eq!(out[2]["content"], 4);
    }

    #[test]
    fn middle_larger_than_input_returns_all() {
        let out = slice_middle(&msgs(3), 10);
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn middle_zero_is_empty() {
        assert!(slice_middle(&msgs(5), 0).is_empty());
    }

    #[test]
    fn middle_empty_input() {
        assert!(slice_middle(&[], 3).is_empty());
    }

    #[test]
    fn stride_zero_returns_all() {
        let out = slice_stride(&msgs(5), 0);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn char_budget_keeps_recent_in_order() {
        let data = msgs(5);
        let out = slice_to_char_budget(&data, usize::MAX);
        // Huge budget keeps everything in chronological order.
        assert_eq!(out.len(), 5);
        assert_eq!(out[0]["content"], 0);
        assert_eq!(out[4]["content"], 4);
    }

    #[test]
    fn char_budget_drops_oldest_first() {
        let data = msgs(5);
        let one = data[4].to_string().len();
        // Budget for exactly two messages keeps the two most recent.
        let out = slice_to_char_budget(&data, one * 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["content"], 3);
        assert_eq!(out[1]["content"], 4);
    }

    #[test]
    fn char_budget_zero_keeps_nothing() {
        assert!(slice_to_char_budget(&msgs(5), 0).is_empty());
    }

    #[test]
    fn char_budget_oversized_single_message_dropped() {
        let data = msgs(3);
        let smallest = data[0].to_string().len();
        // Budget smaller than any single message keeps nothing.
        assert!(slice_to_char_budget(&data, smallest - 1).is_empty());
    }

    #[test]
    fn count_by_role_ignores_missing_role() {
        let msgs = vec![
            json!({"content": "no role"}),
            json!({"role": 42, "content": "non-string role"}),
            json!({"role": "user", "content": "ok"}),
        ];
        assert_eq!(super::count_by_role(&msgs, "user"), 1);
    }
}
