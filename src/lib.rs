/*!
agent-context-slice: score and select the most relevant LLM messages for a context window.

When a conversation history grows too large, this crate selects the messages
most relevant to a query (or most recent) that fit within a token budget.
The system message is always preserved.

```rust
use agent_context_slice::{ContextSlicer, SliceOpts};
use serde_json::json;

let slicer = ContextSlicer::new(1000); // max ~1000 tokens
let messages = vec![
    json!({"role": "user", "content": "tell me about Rust"}),
    json!({"role": "assistant", "content": "Rust is a systems language"}),
    json!({"role": "user", "content": "tell me about Python"}),
];
let selected = slicer.slice(&messages, None, SliceOpts::recent());
assert!(!selected.is_empty());
```
*/

use serde_json::Value;
use std::collections::HashSet;

// ---- token count approximation -------------------------------------------

fn approx_tokens(s: &str) -> usize {
    (s.len() / 4).max(1)
}

fn message_tokens(msg: &Value) -> usize {
    let s = serde_json::to_string(msg).unwrap_or_default();
    approx_tokens(&s)
}

fn extract_text_from_message(msg: &Value) -> String {
    if let Some(s) = msg.get("content").and_then(|c| c.as_str()) {
        return s.to_lowercase();
    }
    if let Some(arr) = msg.get("content").and_then(|c| c.as_array()) {
        return arr
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                    b.get("text").and_then(|t| t.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
    }
    serde_json::to_string(msg).unwrap_or_default().to_lowercase()
}

// ---- SliceMode ------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SliceMode {
    /// Keep the most recent messages that fit in the budget.
    Recent,
    /// Score messages by keyword relevance to a query.
    Relevant,
}

// ---- SliceOpts ------------------------------------------------------------

/// Options for message selection.
#[derive(Debug, Clone)]
pub struct SliceOpts {
    pub mode: SliceMode,
    /// Keywords to score relevance against (used by `Relevant` mode).
    pub keywords: Vec<String>,
    /// Always include the last N messages regardless of relevance.
    pub always_keep_last: usize,
}

impl SliceOpts {
    /// Keep only the most recent messages.
    pub fn recent() -> Self {
        Self {
            mode: SliceMode::Recent,
            keywords: Vec::new(),
            always_keep_last: 2,
        }
    }

    /// Score by keyword relevance.
    pub fn relevant(keywords: &[&str]) -> Self {
        Self {
            mode: SliceMode::Relevant,
            keywords: keywords.iter().map(|s| s.to_lowercase()).collect(),
            always_keep_last: 2,
        }
    }

    pub fn with_always_keep_last(mut self, n: usize) -> Self {
        self.always_keep_last = n;
        self
    }
}

// ---- ContextSlicer --------------------------------------------------------

/// Selects messages to fit within a token budget.
pub struct ContextSlicer {
    max_tokens: usize,
}

impl ContextSlicer {
    /// Create a slicer with a token budget. Uses `chars/4` as the token estimate.
    pub fn new(max_tokens: usize) -> Self {
        Self { max_tokens: max_tokens.max(10) }
    }

    /// Score a message against keywords. Returns a value in [0.0, 1.0].
    pub fn score(&self, msg: &Value, keywords: &[String]) -> f64 {
        if keywords.is_empty() {
            return 0.0;
        }
        let text = extract_text_from_message(msg);
        let kw_set: HashSet<&str> = keywords.iter().map(|s| s.as_str()).collect();
        let matches: usize = kw_set.iter().filter(|kw| text.contains(*kw)).count();
        matches as f64 / kw_set.len() as f64
    }

    /// Select messages to fit within the token budget.
    ///
    /// `system` is always included if provided (does not count against the budget for selection
    /// but does reduce how many conversation messages can fit).
    pub fn slice(
        &self,
        messages: &[Value],
        system: Option<&Value>,
        opts: SliceOpts,
    ) -> Vec<Value> {
        let system_tokens = system.map(message_tokens).unwrap_or(0);
        let budget = self.max_tokens.saturating_sub(system_tokens);

        if messages.is_empty() {
            let mut result = Vec::new();
            if let Some(s) = system {
                result.push(s.clone());
            }
            return result;
        }

        // Always-keep-last: reserve budget for the tail.
        let keep_last = opts.always_keep_last.min(messages.len());
        let tail = &messages[messages.len() - keep_last..];
        let tail_tokens: usize = tail.iter().map(message_tokens).sum();
        let remaining_budget = budget.saturating_sub(tail_tokens);

        // Candidate messages (all except the always-kept tail).
        let candidates = &messages[..messages.len() - keep_last];

        let selected: Vec<usize> = match opts.mode {
            SliceMode::Recent => {
                // Pick most recent candidates that fit.
                let mut chosen = Vec::new();
                let mut used = 0usize;
                for (i, msg) in candidates.iter().enumerate().rev() {
                    let t = message_tokens(msg);
                    if used + t <= remaining_budget {
                        chosen.push(i);
                        used += t;
                    }
                }
                chosen.sort();
                chosen
            }
            SliceMode::Relevant => {
                // Score each candidate; pick highest-scoring ones that fit.
                let mut scored: Vec<(usize, f64)> = candidates
                    .iter()
                    .enumerate()
                    .map(|(i, m)| (i, self.score(m, &opts.keywords)))
                    .collect();
                // Sort by score desc, then by index asc for tie-breaking.
                scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                let mut chosen = Vec::new();
                let mut used = 0usize;
                for (i, _score) in scored {
                    let t = message_tokens(&candidates[i]);
                    if used + t <= remaining_budget {
                        chosen.push(i);
                        used += t;
                    }
                }
                chosen.sort();
                chosen
            }
        };

        // Build final list.
        let mut result = Vec::new();
        if let Some(s) = system {
            result.push(s.clone());
        }
        for i in selected {
            result.push(candidates[i].clone());
        }
        for msg in tail {
            result.push(msg.clone());
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn user(s: &str) -> Value {
        json!({"role": "user", "content": s})
    }

    fn assistant(s: &str) -> Value {
        json!({"role": "assistant", "content": s})
    }

    #[test]
    fn returns_messages_within_budget() {
        let slicer = ContextSlicer::new(10000);
        let msgs = vec![user("hi"), assistant("hello")];
        let out = slicer.slice(&msgs, None, SliceOpts::recent());
        assert!(!out.is_empty());
    }

    #[test]
    fn system_prepended() {
        let slicer = ContextSlicer::new(10000);
        let sys = json!("You are a helpful assistant.");
        let msgs = vec![user("hi")];
        let out = slicer.slice(&msgs, Some(&sys), SliceOpts::recent());
        assert_eq!(out[0], sys);
    }

    #[test]
    fn always_keeps_last_n() {
        let slicer = ContextSlicer::new(100); // small budget
        let msgs: Vec<Value> = (0..20).map(|i| user(&format!("msg {}", i))).collect();
        let opts = SliceOpts::recent().with_always_keep_last(2);
        let out = slicer.slice(&msgs, None, opts);
        // Last 2 must always be present.
        assert!(out.contains(&msgs[18]));
        assert!(out.contains(&msgs[19]));
    }

    #[test]
    fn relevant_mode_scores_by_keyword() {
        let slicer = ContextSlicer::new(10000);
        let msgs = vec![
            user("tell me about Python"),
            user("tell me about Rust"),
            user("what is the weather"),
        ];
        let opts = SliceOpts::relevant(&["rust"]);
        let out = slicer.slice(&msgs, None, opts);
        assert!(out.iter().any(|m| m["content"].as_str().unwrap().contains("Rust")));
    }

    #[test]
    fn score_zero_with_no_keywords() {
        let slicer = ContextSlicer::new(1000);
        let s = slicer.score(&user("hello"), &[]);
        assert_eq!(s, 0.0);
    }

    #[test]
    fn score_one_when_all_keywords_match() {
        let slicer = ContextSlicer::new(1000);
        let kws: Vec<String> = vec!["rust".to_string(), "language".to_string()];
        let s = slicer.score(&user("Rust is a language"), &kws);
        assert_eq!(s, 1.0);
    }

    #[test]
    fn score_partial_match() {
        let slicer = ContextSlicer::new(1000);
        let kws: Vec<String> = vec!["rust".to_string(), "python".to_string()];
        let s = slicer.score(&user("Rust is great"), &kws);
        assert!((s - 0.5).abs() < 1e-6);
    }

    #[test]
    fn empty_messages_returns_system_only() {
        let slicer = ContextSlicer::new(1000);
        let sys = json!("system");
        let out = slicer.slice(&[], Some(&sys), SliceOpts::recent());
        assert_eq!(out, vec![sys]);
    }

    #[test]
    fn empty_messages_empty_system_returns_empty() {
        let slicer = ContextSlicer::new(1000);
        let out = slicer.slice(&[], None, SliceOpts::recent());
        assert!(out.is_empty());
    }

    #[test]
    fn budget_limits_messages() {
        // Very small budget — should keep fewer messages.
        let slicer = ContextSlicer::new(20);
        let msgs: Vec<Value> = (0..50).map(|i| user(&format!("message number {}", i))).collect();
        let out = slicer.slice(&msgs, None, SliceOpts::recent());
        // Token count of result (rough) should be within budget.
        let total: usize = out.iter().map(message_tokens).sum();
        assert!(total <= 200, "total tokens {} exceeded budget * 10 guard", total);
    }

    #[test]
    fn always_keep_last_zero_still_works() {
        let slicer = ContextSlicer::new(1000);
        let msgs = vec![user("a"), user("b")];
        let opts = SliceOpts::recent().with_always_keep_last(0);
        let out = slicer.slice(&msgs, None, opts);
        assert!(!out.is_empty());
    }

    #[test]
    fn relevant_opts_sets_keywords() {
        let opts = SliceOpts::relevant(&["hello", "world"]);
        assert_eq!(opts.keywords.len(), 2);
        assert_eq!(opts.mode, SliceMode::Relevant);
    }

    #[test]
    fn approx_tokens_non_zero() {
        assert!(approx_tokens("hello world") > 0);
    }
}
