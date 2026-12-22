//! Deterministic zero-dependency tokenizer (ASCII lowercase fast path, Unicode alphanumeric safe).

/// Tokenize text into lowercase alphanumeric terms, ignoring punctuation and whitespace.
pub fn tokenize(text: &str) -> Vec<String> {
    if text.is_ascii() {
        return tokenize_ascii(text.as_bytes());
    }
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            tokens.push(text[s..idx].to_lowercase());
        }
    }
    if let Some(s) = start {
        tokens.push(text[s..].to_lowercase());
    }
    tokens
}

#[inline]
fn tokenize_ascii(bytes: &[u8]) -> Vec<String> {
    let mut tokens = Vec::with_capacity(bytes.len() / 6);
    let mut start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_alphanumeric() {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            let mut tok = String::with_capacity(i - s);
            for &c in &bytes[s..i] {
                tok.push((c.to_ascii_lowercase()) as char);
            }
            tokens.push(tok);
        }
    }
    if let Some(s) = start {
        let mut tok = String::with_capacity(bytes.len() - s);
        for &c in &bytes[s..] {
            tok.push((c.to_ascii_lowercase()) as char);
        }
        tokens.push(tok);
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_and_unicode() {
        assert_eq!(
            tokenize("Hello, World! BM25 + HNSW v0.1"),
            vec!["hello", "world", "bm25", "hnsw", "v0", "1"]
        );
        assert_eq!(
            tokenize("Café naïve résumé"),
            vec!["café", "naïve", "résumé"]
        );
    }
}
