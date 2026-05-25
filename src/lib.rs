/*!
agent-context-slice: extract a bounded context window from a long conversation.

When a conversation is too long to fit in a model's context window, you need
a sensible slice. This crate provides several strategies: tail (most recent),
head (oldest), head+tail (keep first N + last M), and middle.

```rust
use agent_context_slice::{slice_tail, slice_head_and_tail};
use serde_json::json;

let msgs: Vec<_> = (0..10)
    .map(|i| json!({"role": "user", "content": i.to_string()}))
    .collect();
let tail = slice_tail(&msgs, 3);
assert_eq!(tail.len(), 3);
assert_eq!(tail[0]["content"], "7");
```
*/

use serde_json::Value;

/// Keep the last `n` messages.
pub fn slice_tail(messages: &[Value], n: usize) -> Vec<Value> {
    if n >= messages.len() {
        return messages.to_vec();
    }
    messages[messages.len() - n..].to_vec()
}

/// Keep the first `n` messages.
pub fn slice_head(messages: &[Value], n: usize) -> Vec<Value> {
    messages.iter().take(n).cloned().collect()
}

/// Keep the first `head` messages and last `tail` messages.
/// If head+tail >= total, returns all messages.
pub fn slice_head_and_tail(messages: &[Value], head: usize, tail: usize) -> Vec<Value> {
    let total = messages.len();
    if head + tail >= total {
        return messages.to_vec();
    }
    let mut result: Vec<Value> = messages[..head].to_vec();
    result.extend_from_slice(&messages[total - tail..]);
    result
}

/// Keep `n` messages centered at position `center`.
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

/// Keep every Nth message (stride sampling).
pub fn slice_stride(messages: &[Value], stride: usize) -> Vec<Value> {
    if stride == 0 { return messages.to_vec(); }
    messages.iter().step_by(stride).cloned().collect()
}

/// Count messages by role.
pub fn count_by_role(messages: &[Value], role: &str) -> usize {
    messages.iter().filter(|m| m.get("role").and_then(|r| r.as_str()) == Some(role)).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msgs(n: usize) -> Vec<Value> {
        (0..n).map(|i| json!({"role": "user", "content": i})).collect()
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
}
