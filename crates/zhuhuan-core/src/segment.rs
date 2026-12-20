use crate::dict::PrefixDict;
use crate::error::{validate_opts_keys, ZhuhuanError, Result};
use crate::normalize::{
    is_cjk, is_punct_or_symbol, is_stopword, normalize_char, normalize_text, NormalizeOpts,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentMode {
    Accurate,
    Search,
    Full,
}

#[derive(Debug, Clone)]
pub struct TokenizeOpts {
    pub mode: SegmentMode,
    pub remove_stopwords: bool,
    pub remove_punct: bool,
    pub t2s: bool,
    
    pub lowercase: bool,
    pub custom_dict: Vec<String>,
}

impl Default for TokenizeOpts {
    fn default() -> Self {
        Self {
            mode: SegmentMode::Accurate,
            remove_stopwords: false,
            remove_punct: true,
            t2s: true,
            
            lowercase: true,
            custom_dict: Vec::new(),
        }
    }
}

impl TokenizeOpts {
    pub fn normalize_opts(&self) -> NormalizeOpts {
        NormalizeOpts {
            t2s: self.t2s,
            sc_phrases: self.t2s,
            
            halfwidth: true,
            lowercase: self.lowercase,
            collapse_spaces: false,
        }
    }

    pub fn from_json(opts: &Value) -> Result<Self> {
        validate_opts_keys(
            opts,
            &[
                "mode",
                "remove_stopwords",
                "remove_punct",
                "t2s",
                
                "lowercase",
                "custom_dict",
            ],
        )?;
        let mut out = Self::default();
        if let Some(m) = opts.as_object() {
            if let Some(v) = m.get("mode") {
                let s = v
                    .as_str()
                    .ok_or_else(|| ZhuhuanError::InvalidArgument("mode must be string".into()))?;
                out.mode = match s {
                    "accurate" => SegmentMode::Accurate,
                    "search" => SegmentMode::Search,
                    "full" => SegmentMode::Full,
                    _ => {
                        return Err(ZhuhuanError::InvalidArgument(format!(
                            "invalid mode '{s}' (allowed: accurate, search, full)"
                        )))
                    }
                };
            }
            if let Some(v) = m.get("remove_stopwords") {
                out.remove_stopwords = v.as_bool().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("remove_stopwords must be boolean".into())
                })?;
            }
            if let Some(v) = m.get("remove_punct") {
                out.remove_punct = v.as_bool().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("remove_punct must be boolean".into())
                })?;
            }
            if let Some(v) = m.get("t2s") {
                out.t2s = v
                    .as_bool()
                    .ok_or_else(|| ZhuhuanError::InvalidArgument("t2s must be boolean".into()))?;
            }
            if let Some(v) = m.get("lowercase") {
                out.lowercase = v.as_bool().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("lowercase must be boolean".into())
                })?;
            }
            if let Some(v) = m.get("custom_dict") {
                let arr = v.as_array().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("custom_dict must be an array of strings".into())
                })?;
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        ZhuhuanError::InvalidArgument("custom_dict entries must be strings".into())
                    })?;
                    if !s.trim().is_empty() {
                        out.custom_dict.push(s.trim().to_string());
                    }
                }
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenSpan {
    pub token: String,
    pub start: usize,
    pub end: usize,
}

struct CustomOverlay {
    entries: HashMap<String, u64>,
}

impl CustomOverlay {
    fn build(words: &[String], norm_opts: &NormalizeOpts) -> Option<Self> {
        if words.is_empty() {
            return None;
        }
        let mut entries = HashMap::new();
        for w in words {
            let nw = normalize_text(w, norm_opts);
            if nw.is_empty() {
                continue;
            }
            let mut b = 0usize;
            for ch in nw.chars() {
                b += ch.len_utf8();
                if b < nw.len() {
                    entries.entry(nw[..b].to_string()).or_insert(0);
                }
            }
            // High priority frequency so custom domain terms win DAG DP
            entries.insert(nw, 500_000);
        }
        if entries.is_empty() {
            None
        } else {
            Some(Self { entries })
        }
    }

    fn get(&self, s: &str) -> Option<u64> {
        self.entries.get(s).copied()
    }
}

#[inline]
fn lookup_dict(dict: &PrefixDict, custom: Option<&CustomOverlay>, s: &str) -> Option<u64> {
    if let Some(ov) = custom {
        if let Some(v) = ov.get(s) {
            if v > 0 {
                return Some(v);
            }
            // prefix in custom overlay: also check base dict in case base has full word
            if let Some(bv) = dict.get(s) {
                return Some(bv);
            }
            return Some(0);
        }
    }
    dict.get(s)
}

fn segment_cjk_run(
    chars: &[char],
    char_start_offset: usize,
    dict: &PrefixDict,
    custom: Option<&CustomOverlay>,
    mode: SegmentMode,
    out: &mut Vec<TokenSpan>,
) {
    let n = chars.len();
    if n == 0 {
        return;
    }

    // Build normalized UTF-8 string + byte offsets per char for O(1) slicing
    let mut s = String::with_capacity(n * 3);
    let mut byte_pos = Vec::with_capacity(n + 1);
    byte_pos.push(0);
    for &c in chars {
        s.push(c);
        byte_pos.push(s.len());
    }

    // Build DAG
    let mut dag: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let mut hits = Vec::new();
        for j in i..n {
            let sub = &s[byte_pos[i]..byte_pos[j + 1]];
            match lookup_dict(dict, custom, sub) {
                Some(freq) => {
                    if freq > 0 {
                        hits.push(j);
                    }
                }
                None => break,
            }
        }
        if hits.is_empty() {
            hits.push(i);
        }
        dag[i] = hits;
    }

    if mode == SegmentMode::Full {
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        for i in 0..n {
            for &j in &dag[i] {
                if seen.insert((i, j + 1)) {
                    out.push(TokenSpan {
                        token: s[byte_pos[i]..byte_pos[j + 1]].to_string(),
                        start: char_start_offset + i,
                        end: char_start_offset + j + 1,
                    });
                }
            }
        }
        return;
    }

    // DP from right to left for maximum log-probability path
    let mut route: Vec<(f64, usize)> = vec![(0.0, 0); n + 1];
    route[n] = (0.0, 0);
    for idx in (0..n).rev() {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_end = idx;
        for &end in &dag[idx] {
            let sub = &s[byte_pos[idx]..byte_pos[end + 1]];
            let freq = lookup_dict(dict, custom, sub).unwrap_or(1).max(1) as f64;
            let score = freq.ln() - dict.log_total + route[end + 1].0;
            if score > best_score {
                best_score = score;
                best_end = end;
            }
        }
        route[idx] = (best_score, best_end);
    }

    // Walk optimal path; coalesce runs of unknown single chars if >= 2 chars when helpful
    let mut x = 0usize;
    while x < n {
        let y = route[x].1 + 1;
        let word = &s[byte_pos[x]..byte_pos[y]];
        let word_chars = y - x;

        if mode == SegmentMode::Search && word_chars >= 3 {
            // Emit sub-words of length 2..word_chars-1 found in dict, plus full word
            for sub_len in 2..word_chars {
                for sub_i in 0..=(word_chars - sub_len) {
                    let a = x + sub_i;
                    let b = a + sub_len;
                    let sub = &s[byte_pos[a]..byte_pos[b]];
                    if lookup_dict(dict, custom, sub).unwrap_or(0) > 0 {
                        out.push(TokenSpan {
                            token: sub.to_string(),
                            start: char_start_offset + a,
                            end: char_start_offset + b,
                        });
                    }
                }
            }
        }

        out.push(TokenSpan {
            token: word.to_string(),
            start: char_start_offset + x,
            end: char_start_offset + y,
        });
        x = y;
    }
}

pub fn tokenize_spans(input: &str, opts: &TokenizeOpts) -> Vec<TokenSpan> {
    let dict = PrefixDict::global();
    let norm_opts = opts.normalize_opts();
    let custom = CustomOverlay::build(&opts.custom_dict, &norm_opts);

    let norm_chars: Vec<char> = input
        .chars()
        .map(|c| normalize_char(c, &norm_opts))
        .collect();
    let n = norm_chars.len();
    let mut raw_spans: Vec<TokenSpan> = Vec::new();

    let mut i = 0usize;
    while i < n {
        let ch = norm_chars[i];
        if is_cjk(ch) {
            let start = i;
            while i < n && is_cjk(norm_chars[i]) {
                i += 1;
            }
            segment_cjk_run(
                &norm_chars[start..i],
                start,
                dict,
                custom.as_ref(),
                opts.mode,
                &mut raw_spans,
            );
        } else if ch.is_ascii_alphanumeric() {
            let start = i;
            while i < n {
                let c = norm_chars[i];
                if c.is_ascii_alphanumeric() {
                    i += 1;
                } else if (c == '-' || c == '_' || c == '.')
                    && i + 1 < n
                    && norm_chars[i + 1].is_ascii_alphanumeric()
                {
                    i += 1;
                } else {
                    break;
                }
            }
            let tok: String = norm_chars[start..i].iter().collect();
            raw_spans.push(TokenSpan {
                token: tok,
                start,
                end: i,
            });
        } else if ch.is_whitespace() {
            i += 1;
        } else {
            if !opts.remove_punct && !is_punct_or_symbol(ch) {
                raw_spans.push(TokenSpan {
                    token: ch.to_string(),
                    start: i,
                    end: i + 1,
                });
            } else if !opts.remove_punct {
                raw_spans.push(TokenSpan {
                    token: ch.to_string(),
                    start: i,
                    end: i + 1,
                });
            }
            i += 1;
        }
    }

    if !opts.remove_stopwords && !opts.remove_punct {
        return raw_spans;
    }

    raw_spans
        .into_iter()
        .filter(|sp| {
            if opts.remove_punct && sp.token.chars().all(is_punct_or_symbol) {
                return false;
            }
            if opts.remove_stopwords && is_stopword(&sp.token) {
                return false;
            }
            true
        })
        .collect()
}

pub fn tokenize(input: &str, opts: &TokenizeOpts) -> Vec<String> {
    tokenize_spans(input, opts)
        .into_iter()
        .map(|s| s.token)
        .collect()
}

pub fn index_text(input: &str, opts: &TokenizeOpts) -> String {
    tokenize(input, opts).join(" ")
}
