use crate::dict::PrefixDict;
use crate::error::{validate_opts_keys, ZhuhuanError, Result};
use crate::segment::{tokenize, tokenize_spans, SegmentMode, TokenizeOpts};
use serde::Serialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct Bm25Params {
    pub k1: f64,
    pub b: f64,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self { k1: 1.5, b: 0.75 }
    }
}

impl Bm25Params {
    pub fn from_json(opts: &Value) -> Result<Self> {
        validate_opts_keys(opts, &["k1", "b"])?;
        let mut p = Self::default();
        if let Some(m) = opts.as_object() {
            if let Some(v) = m.get("k1") {
                p.k1 = v
                    .as_f64()
                    .ok_or_else(|| ZhuhuanError::InvalidArgument("k1 must be number".into()))?;
                if !p.k1.is_finite() || p.k1 < 0.0 {
                    return Err(ZhuhuanError::InvalidArgument("k1 must be >= 0".into()));
                }
            }
            if let Some(v) = m.get("b") {
                p.b = v
                    .as_f64()
                    .ok_or_else(|| ZhuhuanError::InvalidArgument("b must be number".into()))?;
                if !p.b.is_finite() || !(0.0..=1.0).contains(&p.b) {
                    return Err(ZhuhuanError::InvalidArgument(
                        "b must be between 0.0 and 1.0".into(),
                    ));
                }
            }
        }
        Ok(p)
    }
}

/// Non-negative Lucene/Okapi BM25 IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
pub fn bm25_idf(doc_freq: i32, total_docs: i32) -> Result<f64> {
    if total_docs <= 0 {
        return Err(ZhuhuanError::InvalidArgument(
            "total_docs must be > 0".into(),
        ));
    }
    if doc_freq < 0 || doc_freq > total_docs {
        return Err(ZhuhuanError::InvalidArgument(
            "doc_freq must be between 0 and total_docs".into(),
        ));
    }
    let n = total_docs as f64;
    let df = doc_freq as f64;
    Ok((1.0 + (n - df + 0.5) / (df + 0.5)).ln())
}

pub fn bm25_score(
    doc_tokens: &[String],
    query_tokens: &[String],
    doc_freqs: &[i32],
    total_docs: i32,
    avg_doc_len: f64,
    params: &Bm25Params,
) -> Result<f64> {
    if query_tokens.len() != doc_freqs.len() {
        return Err(ZhuhuanError::InvalidArgument(format!(
            "query_tokens length ({}) must match doc_freqs length ({})",
            query_tokens.len(),
            doc_freqs.len()
        )));
    }
    if !avg_doc_len.is_finite() || avg_doc_len <= 0.0 {
        return Err(ZhuhuanError::InvalidArgument(
            "avg_doc_len must be > 0".into(),
        ));
    }
    if doc_tokens.is_empty() || query_tokens.is_empty() {
        return Ok(0.0);
    }

    let mut tf_map: HashMap<&str, f64> = HashMap::new();
    for tok in doc_tokens {
        *tf_map.entry(tok.as_str()).or_insert(0.0) += 1.0;
    }

    let dl = doc_tokens.len() as f64;
    let norm = params.k1 * (1.0 - params.b + params.b * (dl / avg_doc_len));
    let mut score: f64 = 0.0;
    let mut seen: HashSet<&str> = HashSet::new();

    for (q, &df) in query_tokens.iter().zip(doc_freqs.iter()) {
        if !seen.insert(q.as_str()) {
            continue;
        }
        let idf = bm25_idf(df, total_docs)?;
        if let Some(&tf) = tf_map.get(q.as_str()) {
            score += idf * (tf * (params.k1 + 1.0)) / (tf + norm);
        }
    }
    Ok(score)
}

/// Single-document BM25 score using embedded dictionary prior IDF (no full-table scan required).
pub fn bm25_doc(doc: &str, query: &str, avg_doc_len: f64, opts: &Value) -> Result<f64> {
    validate_opts_keys(opts, &["k1", "b", "mode", "remove_stopwords", "custom_dict"])?;
    if !avg_doc_len.is_finite() || avg_doc_len <= 0.0 {
        return Err(ZhuhuanError::InvalidArgument(
            "avg_doc_len must be > 0".into(),
        ));
    }

    let mut k1 = 1.5_f64;
    let mut b = 0.75_f64;
    let mut tok_opts = TokenizeOpts {
        mode: SegmentMode::Search,
        remove_stopwords: true,
        ..TokenizeOpts::default()
    };

    if let Some(m) = opts.as_object() {
        if let Some(v) = m.get("k1") {
            k1 = v
                .as_f64()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("k1 must be number".into()))?;
            if !k1.is_finite() || k1 < 0.0 {
                return Err(ZhuhuanError::InvalidArgument("k1 must be >= 0".into()));
            }
        }
        if let Some(v) = m.get("b") {
            b = v
                .as_f64()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("b must be number".into()))?;
            if !b.is_finite() || !(0.0..=1.0).contains(&b) {
                return Err(ZhuhuanError::InvalidArgument(
                    "b must be between 0.0 and 1.0".into(),
                ));
            }
        }
        if let Some(v) = m.get("mode") {
            tok_opts.mode = match v.as_str() {
                Some("accurate") => SegmentMode::Accurate,
                Some("search") => SegmentMode::Search,
                Some("full") => SegmentMode::Full,
                _ => {
                    return Err(ZhuhuanError::InvalidArgument(
                        "invalid mode (allowed: accurate, search, full)".into(),
                    ))
                }
            };
        }
        if let Some(v) = m.get("remove_stopwords") {
            tok_opts.remove_stopwords = v.as_bool().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("remove_stopwords must be boolean".into())
            })?;
        }
        if let Some(v) = m.get("custom_dict") {
            let arr = v.as_array().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("custom_dict must be array of strings".into())
            })?;
            for item in arr {
                if let Some(s) = item.as_str() {
                    tok_opts.custom_dict.push(s.to_string());
                }
            }
        }
    }

    let doc_tokens = tokenize(doc, &tok_opts);
    let q_tokens = tokenize(query, &tok_opts);
    if doc_tokens.is_empty() || q_tokens.is_empty() {
        return Ok(0.0);
    }

    let dict = PrefixDict::global();
    let mut tf_map: HashMap<&str, f64> = HashMap::new();
    for t in &doc_tokens {
        *tf_map.entry(t.as_str()).or_insert(0.0) += 1.0;
    }

    let dl = doc_tokens.len() as f64;
    let norm = k1 * (1.0 - b + b * (dl / avg_doc_len));
    let mut score: f64 = 0.0;
    let mut seen: HashSet<&str> = HashSet::new();
    for q in &q_tokens {
        if !seen.insert(q.as_str()) {
            continue;
        }
        if let Some(&tf) = tf_map.get(q.as_str()) {
            let idf = dict.prior_idf(q);
            score += idf * (tf * (k1 + 1.0)) / (tf + norm);
        }
    }
    Ok(score)
}

#[derive(Debug, Serialize)]
pub struct RankedDoc {
    pub index: usize,
    pub score: f64,
    pub matched_terms: Vec<String>,
    pub doc_len: usize,
}

#[derive(Debug, Serialize)]
pub struct RankResult {
    pub total_docs: usize,
    pub avg_doc_len: f64,
    pub query_terms: Vec<String>,
    pub hits: Vec<RankedDoc>,
}

pub fn bm25_rank(docs: &[String], query: &str, opts: &Value) -> Result<RankResult> {
    validate_opts_keys(
        opts,
        &[
            "k1",
            "b",
            "top_k",
            "mode",
            "remove_stopwords",
            "custom_dict",
        ],
    )?;

    let mut params = Bm25Params::default();
    let mut top_k = docs.len();
    let mut tok_opts = TokenizeOpts {
        mode: SegmentMode::Search,
        remove_stopwords: true,
        ..TokenizeOpts::default()
    };

    if let Some(m) = opts.as_object() {
        if let Some(v) = m.get("k1") {
            params.k1 = v
                .as_f64()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("k1 must be number".into()))?;
            if !params.k1.is_finite() || params.k1 < 0.0 {
                return Err(ZhuhuanError::InvalidArgument("k1 must be >= 0".into()));
            }
        }
        if let Some(v) = m.get("b") {
            params.b = v
                .as_f64()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("b must be number".into()))?;
            if !params.b.is_finite() || !(0.0..=1.0).contains(&params.b) {
                return Err(ZhuhuanError::InvalidArgument(
                    "b must be between 0.0 and 1.0".into(),
                ));
            }
        }
        if let Some(v) = m.get("top_k") {
            let k = v
                .as_u64()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("top_k must be non-negative int".into()))?;
            top_k = k as usize;
        }
        if let Some(v) = m.get("mode") {
            tok_opts.mode = match v.as_str() {
                Some("accurate") => SegmentMode::Accurate,
                Some("search") => SegmentMode::Search,
                Some("full") => SegmentMode::Full,
                _ => {
                    return Err(ZhuhuanError::InvalidArgument(
                        "invalid mode (allowed: accurate, search, full)".into(),
                    ))
                }
            };
        }
        if let Some(v) = m.get("remove_stopwords") {
            tok_opts.remove_stopwords = v.as_bool().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("remove_stopwords must be boolean".into())
            })?;
        }
        if let Some(v) = m.get("custom_dict") {
            let arr = v.as_array().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("custom_dict must be array of strings".into())
            })?;
            for item in arr {
                if let Some(s) = item.as_str() {
                    tok_opts.custom_dict.push(s.to_string());
                }
            }
        }
    }

    let q_raw = tokenize(query, &tok_opts);
    let mut query_terms: Vec<String> = Vec::new();
    let mut seen_q: HashSet<String> = HashSet::new();
    for t in q_raw {
        if seen_q.insert(t.clone()) {
            query_terms.push(t);
        }
    }

    if docs.is_empty() || query_terms.is_empty() {
        return Ok(RankResult {
            total_docs: docs.len(),
            avg_doc_len: 0.0,
            query_terms,
            hits: Vec::new(),
        });
    }

    let tokenized_docs: Vec<Vec<String>> = docs.iter().map(|d| tokenize(d, &tok_opts)).collect();
    let total_len: usize = tokenized_docs.iter().map(|d| d.len()).sum();
    let avg_doc_len = (total_len as f64 / docs.len() as f64).max(1.0);

    // Compute exact DF across the corpus
    let mut df_map: HashMap<&str, i32> = HashMap::new();
    for q in &query_terms {
        df_map.insert(q.as_str(), 0);
    }
    for d_toks in &tokenized_docs {
        let uniq: HashSet<&str> = d_toks.iter().map(|s| s.as_str()).collect();
        for q in &query_terms {
            if uniq.contains(q.as_str()) {
                *df_map.get_mut(q.as_str()).unwrap() += 1;
            }
        }
    }
    let doc_freqs: Vec<i32> = query_terms.iter().map(|q| df_map[q.as_str()]).collect();
    let n = docs.len() as i32;

    let mut hits: Vec<RankedDoc> = Vec::new();
    for (idx, d_toks) in tokenized_docs.iter().enumerate() {
        let score = bm25_score(d_toks, &query_terms, &doc_freqs, n, avg_doc_len, &params)?;
        if score > 0.0 {
            let uniq: HashSet<&str> = d_toks.iter().map(|s| s.as_str()).collect();
            let matched_terms: Vec<String> = query_terms
                .iter()
                .filter(|q| uniq.contains(q.as_str()))
                .cloned()
                .collect();
            hits.push(RankedDoc {
                index: idx,
                score: (score * 1_000_000.0).round() / 1_000_000.0,
                matched_terms,
                doc_len: d_toks.len(),
            });
        }
    }

    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.index.cmp(&b.index))
    });
    hits.truncate(top_k);

    Ok(RankResult {
        total_docs: docs.len(),
        avg_doc_len: (avg_doc_len * 1000.0).round() / 1000.0,
        query_terms,
        hits,
    })
}

pub fn snippet(doc: &str, query: &str, opts: &Value) -> Result<String> {
    validate_opts_keys(
        opts,
        &[
            "max_chars",
            "pre_tag",
            "post_tag",
            "ellipsis",
            "custom_dict",
        ],
    )?;
    let mut max_chars = 120usize;
    let mut pre_tag = "<mark>".to_string();
    let mut post_tag = "</mark>".to_string();
    let mut ellipsis = "...".to_string();
    let mut tok_opts = TokenizeOpts {
        mode: SegmentMode::Search,
        remove_stopwords: true,
        ..TokenizeOpts::default()
    };

    if let Some(m) = opts.as_object() {
        if let Some(v) = m.get("max_chars") {
            let n = v.as_u64().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("max_chars must be positive int".into())
            })?;
            if n < 10 {
                return Err(ZhuhuanError::InvalidArgument(
                    "max_chars must be >= 10".into(),
                ));
            }
            max_chars = n as usize;
        }
        if let Some(v) = m.get("pre_tag") {
            pre_tag = v
                .as_str()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("pre_tag must be string".into()))?
                .to_string();
        }
        if let Some(v) = m.get("post_tag") {
            post_tag = v
                .as_str()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("post_tag must be string".into()))?
                .to_string();
        }
        if let Some(v) = m.get("ellipsis") {
            ellipsis = v
                .as_str()
                .ok_or_else(|| ZhuhuanError::InvalidArgument("ellipsis must be string".into()))?
                .to_string();
        }
        if let Some(v) = m.get("custom_dict") {
            let arr = v.as_array().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("custom_dict must be array of strings".into())
            })?;
            for item in arr {
                if let Some(s) = item.as_str() {
                    tok_opts.custom_dict.push(s.to_string());
                }
            }
        }
    }

    let orig_chars: Vec<char> = doc.chars().collect();
    if orig_chars.is_empty() {
        return Ok(String::new());
    }

    let q_terms: HashSet<String> = tokenize(query, &tok_opts).into_iter().collect();
    let doc_spans = tokenize_spans(doc, &tok_opts);

    // Collect non-overlapping hit spans sorted by start (prefer longer span when overlapping)
    let mut raw_hits: Vec<(usize, usize)> = doc_spans
        .into_iter()
        .filter(|sp| q_terms.contains(&sp.token))
        .map(|sp| (sp.start, sp.end))
        .collect();
    raw_hits.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

    let mut hits: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw_hits {
        if let Some(last) = hits.last_mut() {
            if s < last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        hits.push((s, e));
    }

    let total = orig_chars.len();
    let (win_start, win_end) = if let Some(&(first_s, _)) = hits.first() {
        let context_before = (max_chars / 4).min(first_s);
        let ws = first_s.saturating_sub(context_before);
        let we = (ws + max_chars).min(total);
        (ws, we)
    } else {
        (0, max_chars.min(total))
    };

    let mut out = String::new();
    if win_start > 0 {
        out.push_str(&ellipsis);
    }

    let mut cursor = win_start;
    for (hs, he) in hits {
        if he <= win_start || hs >= win_end {
            continue;
        }
        let s = hs.max(win_start);
        let e = he.min(win_end);
        if s > cursor {
            out.extend(&orig_chars[cursor..s]);
        }
        out.push_str(&pre_tag);
        out.extend(&orig_chars[s..e]);
        out.push_str(&post_tag);
        cursor = e;
    }
    if cursor < win_end {
        out.extend(&orig_chars[cursor..win_end]);
    }
    if win_end < total {
        out.push_str(&ellipsis);
    }

    Ok(out)
}

#[derive(Debug, Serialize)]
pub struct TermFreqEntry {
    pub term: String,
    pub count: usize,
    pub tf: f64,
}

#[derive(Debug, Serialize)]
pub struct TermFreqReport {
    pub total_tokens: usize,
    pub unique_terms: usize,
    pub terms: Vec<TermFreqEntry>,
}

pub fn term_freq(doc: &str, opts: &TokenizeOpts) -> TermFreqReport {
    let tokens = tokenize(doc, opts);
    let total = tokens.len();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in tokens {
        *counts.entry(t).or_insert(0) += 1;
    }
    let mut terms: Vec<TermFreqEntry> = counts
        .into_iter()
        .map(|(term, count)| TermFreqEntry {
            term,
            count,
            tf: if total > 0 {
                ((count as f64 / total as f64) * 1_000_000.0).round() / 1_000_000.0
            } else {
                0.0
            },
        })
        .collect();
    terms.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.term.cmp(&b.term)));
    TermFreqReport {
        total_tokens: total,
        unique_terms: terms.len(),
        terms,
    }
}

#[derive(Debug, Serialize)]
pub struct KeywordEntry {
    pub term: String,
    pub count: usize,
    pub weight: f64,
}

pub fn keywords(doc: &str, top_k: i32, opts: &TokenizeOpts) -> Result<Vec<KeywordEntry>> {
    if top_k <= 0 {
        return Err(ZhuhuanError::InvalidArgument("top_k must be > 0".into()));
    }
    let mut kw_opts = opts.clone();
    kw_opts.remove_stopwords = true;
    kw_opts.remove_punct = true;

    let tokens = tokenize(doc, &kw_opts);
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let dict = PrefixDict::global();
    let total = tokens.len() as f64;
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in tokens {
        // Filter pure single-character numeric noise for keywords
        if t.chars().count() == 1 && t.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        *counts.entry(t).or_insert(0) += 1;
    }

    let mut scored: Vec<KeywordEntry> = counts
        .into_iter()
        .map(|(term, count)| {
            let tf = count as f64 / total;
            let idf = dict.prior_idf(&term);
            let len_bonus = if term.chars().count() >= 2 { 1.25 } else { 0.85 };
            let weight = ((tf * idf * len_bonus) * 1_000_000.0).round() / 1_000_000.0;
            KeywordEntry {
                term,
                count,
                weight,
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.weight
            .partial_cmp(&a.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.term.cmp(&b.term))
    });
    scored.truncate(top_k as usize);
    Ok(scored)
}

pub fn similarity(text_a: &str, text_b: &str, opts: &TokenizeOpts) -> f64 {
    let mut sim_opts = opts.clone();
    sim_opts.remove_stopwords = true;
    sim_opts.remove_punct = true;

    let ta = tokenize(text_a, &sim_opts);
    let tb = tokenize(text_b, &sim_opts);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }

    let dict = PrefixDict::global();
    let mut va: HashMap<&str, f64> = HashMap::new();
    for t in &ta {
        *va.entry(t.as_str()).or_insert(0.0) += dict.prior_idf(t);
    }
    let mut vb: HashMap<&str, f64> = HashMap::new();
    for t in &tb {
        *vb.entry(t.as_str()).or_insert(0.0) += dict.prior_idf(t);
    }

    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for (k, &wa) in &va {
        norm_a += wa * wa;
        if let Some(&wb) = vb.get(k) {
            dot += wa * wb;
        }
    }
    for &wb in vb.values() {
        norm_b += wb * wb;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    let cos = (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(0.0, 1.0);
    (cos * 1_000_000.0).round() / 1_000_000.0
}

pub fn tsquery_text(query: &str, opts: &Value) -> Result<String> {
    validate_opts_keys(
        opts,
        &[
            "operator",
            "proximity",
            "prefix",
            "synonyms",
            "custom_synonyms",
            "mode",
            "remove_stopwords",
            "custom_dict",
        ],
    )?;
    let mut op_kind = "and";
    let mut proximity: u32 = 2;
    let mut prefix = false;
    let mut use_synonyms = false;
    let mut custom_syn: HashMap<String, Vec<String>> = HashMap::new();
    let mut tok_opts = TokenizeOpts {
        mode: SegmentMode::Accurate,
        remove_stopwords: true,
        remove_punct: true,
        ..TokenizeOpts::default()
    };

    if let Some(m) = opts.as_object() {
        if let Some(v) = m.get("operator") {
            op_kind = match v.as_str() {
                Some("and") | Some("AND") => "and",
                Some("or") | Some("OR") => "or",
                Some("phrase") | Some("PHRASE") => "phrase",
                Some("proximity") | Some("PROXIMITY") => "proximity",
                _ => {
                    return Err(ZhuhuanError::InvalidArgument(
                        "operator must be 'and', 'or', 'phrase', or 'proximity'".into(),
                    ))
                }
            };
        }
        if let Some(v) = m.get("proximity") {
            let p = v.as_u64().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("proximity must be positive integer (1..=20)".into())
            })?;
            if p == 0 || p > 20 {
                return Err(ZhuhuanError::InvalidArgument(
                    "proximity must be between 1 and 20".into(),
                ));
            }
            proximity = p as u32;
        }
        if let Some(v) = m.get("prefix") {
            prefix = v.as_bool().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("prefix must be boolean".into())
            })?;
        }
        if let Some(v) = m.get("synonyms") {
            use_synonyms = v.as_bool().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("synonyms must be boolean".into())
            })?;
        }
        if let Some(v) = m.get("custom_synonyms") {
            let obj = v.as_object().ok_or_else(|| {
                ZhuhuanError::InvalidArgument(
                    "custom_synonyms must be a JSON object mapping term -> string[]".into(),
                )
            })?;
            for (k, arr_v) in obj {
                let arr = arr_v.as_array().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument(
                        "custom_synonyms values must be arrays of strings".into(),
                    )
                })?;
                let mut syns = Vec::new();
                for item in arr {
                    if let Some(s) = item.as_str() {
                        syns.push(s.to_string());
                    }
                }
                custom_syn.insert(k.to_lowercase(), syns);
            }
        }
        if let Some(v) = m.get("mode") {
            tok_opts.mode = match v.as_str() {
                Some("accurate") => SegmentMode::Accurate,
                Some("search") => SegmentMode::Search,
                Some("full") => SegmentMode::Full,
                _ => {
                    return Err(ZhuhuanError::InvalidArgument(
                        "invalid mode (allowed: accurate, search, full)".into(),
                    ))
                }
            };
        }
        if let Some(v) = m.get("remove_stopwords") {
            tok_opts.remove_stopwords = v.as_bool().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("remove_stopwords must be boolean".into())
            })?;
        }
        if let Some(v) = m.get("custom_dict") {
            let arr = v.as_array().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("custom_dict must be array of strings".into())
            })?;
            for item in arr {
                if let Some(s) = item.as_str() {
                    tok_opts.custom_dict.push(s.to_string());
                }
            }
        }
    }

    let op_str = match op_kind {
        "and" => " & ".to_string(),
        "or" => " | ".to_string(),
        "phrase" => " <-> ".to_string(),
        "proximity" => format!(" <{proximity}> "),
        _ => " & ".to_string(),
    };

    let raw = tokenize(query, &tok_opts);
    let mut base_terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for t in raw {
        if !t.is_empty() && (op_kind == "phrase" || op_kind == "proximity" || seen.insert(t.clone())) {
            base_terms.push(t);
        }
    }

    let total = base_terms.len();
    let mut exprs: Vec<String> = Vec::with_capacity(total);
    for (idx, t) in base_terms.into_iter().enumerate() {
        let is_last = idx + 1 == total;
        let suffix = if prefix && is_last { ":*" } else { "" };

        let mut alts: Vec<String> = vec![t.clone()];
        if use_synonyms {
            for group in crate::normalize::builtin_sc_synonyms() {
                if group.contains(&t.as_str()) {
                    for &g in *group {
                        if g != t && !alts.iter().any(|x| x == g) {
                            alts.push(g.to_string());
                        }
                    }
                }
            }
        }
        if let Some(extra) = custom_syn.get(&t) {
            for e in extra {
                if !e.is_empty() && !alts.iter().any(|x| x == e) {
                    alts.push(e.clone());
                }
            }
        }

        if alts.len() == 1 {
            let esc = alts[0].replace('\\', "\\\\").replace('\'', "''");
            exprs.push(format!("'{esc}'{suffix}"));
        } else {
            let joined = alts
                .into_iter()
                .map(|a| {
                    let esc = a.replace('\\', "\\\\").replace('\'', "''");
                    format!("'{esc}'{suffix}")
                })
                .collect::<Vec<_>>()
                .join(" | ");
            exprs.push(format!("({joined})"));
        }
    }
    Ok(exprs.join(&op_str))
}

#[derive(Debug, Clone, Serialize)]
pub struct Bm25TermExplain {
    pub term: String,
    pub tf: usize,
    pub idf: f64,
    pub contribution: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Bm25ExplainReport {
    pub score: f64,
    pub doc_len: usize,
    pub avg_doc_len: f64,
    pub k1: f64,
    pub b: f64,
    pub terms: Vec<Bm25TermExplain>,
}

pub fn bm25_explain(
    doc: &str,
    query: &str,
    avg_doc_len: f64,
    opts: &Value,
) -> Result<Bm25ExplainReport> {
    if !avg_doc_len.is_finite() || avg_doc_len <= 0.0 {
        return Err(ZhuhuanError::InvalidArgument(
            "avg_doc_len must be > 0".into(),
        ));
    }
    validate_opts_keys(
        opts,
        &["k1", "b", "mode", "remove_stopwords", "custom_dict"],
    )?;
    let params = Bm25Params::from_json(opts)?;
    let mut tok_opts = TokenizeOpts {
        mode: SegmentMode::Search,
        remove_stopwords: true,
        remove_punct: true,
        ..TokenizeOpts::default()
    };
    if let Some(m) = opts.as_object() {
        if let Some(v) = m.get("mode") {
            tok_opts.mode = match v.as_str() {
                Some("accurate") => SegmentMode::Accurate,
                Some("search") => SegmentMode::Search,
                Some("full") => SegmentMode::Full,
                _ => {
                    return Err(ZhuhuanError::InvalidArgument(
                        "invalid mode (allowed: accurate, search, full)".into(),
                    ))
                }
            };
        }
        if let Some(v) = m.get("remove_stopwords") {
            tok_opts.remove_stopwords = v.as_bool().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("remove_stopwords must be boolean".into())
            })?;
        }
        if let Some(v) = m.get("custom_dict") {
            if let Some(arr) = v.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        tok_opts.custom_dict.push(s.to_string());
                    }
                }
            }
        }
    }

    let doc_tokens = tokenize(doc, &tok_opts);
    let doc_len = doc_tokens.len();
    let mut tf_map: HashMap<String, usize> = HashMap::new();
    for t in &doc_tokens {
        *tf_map.entry(t.clone()).or_insert(0) += 1;
    }

    let q_tokens = tokenize(query, &tok_opts);
    let mut seen = HashSet::new();
    let dict = PrefixDict::global();
    let mut total: f64 = 0.0;
    let mut terms = Vec::new();
    for qt in q_tokens {
        if !seen.insert(qt.clone()) {
            continue;
        }
        let tf = *tf_map.get(&qt).unwrap_or(&0);
        let idf = dict.prior_idf(&qt);
        let contribution = if tf == 0 || doc_len == 0 {
            0.0
        } else {
            let tf_f = tf as f64;
            let denom =
                tf_f + params.k1 * (1.0 - params.b + params.b * (doc_len as f64 / avg_doc_len));
            idf * (tf_f * (params.k1 + 1.0)) / denom
        };
        total += contribution;
        terms.push(Bm25TermExplain {
            term: qt,
            tf,
            idf: (idf * 1_000_000.0).round() / 1_000_000.0,
            contribution: (contribution * 1_000_000.0).round() / 1_000_000.0,
        });
    }
    Ok(Bm25ExplainReport {
        score: (total * 1_000_000.0).round() / 1_000_000.0,
        doc_len,
        avg_doc_len,
        k1: params.k1,
        b: params.b,
        terms,
    })
}

pub fn bm25f_doc(
    fields: &Value,
    weights: &Value,
    query: &str,
    opts: &Value,
) -> Result<f64> {
    let f_obj = fields.as_object().ok_or_else(|| {
        ZhuhuanError::InvalidArgument("fields must be a JSON object of field -> text".into())
    })?;
    let w_obj = weights.as_object().ok_or_else(|| {
        ZhuhuanError::InvalidArgument("weights must be a JSON object of field -> number".into())
    })?;
    validate_opts_keys(
        opts,
        &["k1", "b", "avg_doc_len", "mode", "remove_stopwords", "custom_dict"],
    )?;
    let params = Bm25Params::from_json(opts)?;
    let avg_doc_len = opts
        .as_object()
        .and_then(|m| m.get("avg_doc_len"))
        .and_then(|v| v.as_f64())
        .unwrap_or(100.0);
    if !avg_doc_len.is_finite() || avg_doc_len <= 0.0 {
        return Err(ZhuhuanError::InvalidArgument(
            "avg_doc_len must be > 0".into(),
        ));
    }

    let mut tok_opts = TokenizeOpts {
        mode: SegmentMode::Search,
        remove_stopwords: true,
        remove_punct: true,
        ..TokenizeOpts::default()
    };
    if let Some(m) = opts.as_object() {
        if let Some(v) = m.get("mode") {
            tok_opts.mode = match v.as_str() {
                Some("accurate") => SegmentMode::Accurate,
                Some("search") => SegmentMode::Search,
                Some("full") => SegmentMode::Full,
                _ => {
                    return Err(ZhuhuanError::InvalidArgument(
                        "invalid mode (allowed: accurate, search, full)".into(),
                    ))
                }
            };
        }
        if let Some(v) = m.get("remove_stopwords") {
            tok_opts.remove_stopwords = v.as_bool().ok_or_else(|| {
                ZhuhuanError::InvalidArgument("remove_stopwords must be boolean".into())
            })?;
        }
        if let Some(v) = m.get("custom_dict") {
            if let Some(arr) = v.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        tok_opts.custom_dict.push(s.to_string());
                    }
                }
            }
        }
    }

    // Weighted pseudo-TF and weighted doc length across fields (BM25F)
    let mut weighted_tf: HashMap<String, f64> = HashMap::new();
    let mut total_weighted_len = 0.0;
    for (fname, fval) in f_obj {
        let Some(text) = fval.as_str() else {
            continue;
        };
        let w = w_obj
            .get(fname)
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        if w <= 0.0 {
            continue;
        }
        let toks = tokenize(text, &tok_opts);
        total_weighted_len += (toks.len() as f64) * w;
        for t in toks {
            *weighted_tf.entry(t).or_insert(0.0) += w;
        }
    }

    if total_weighted_len <= 0.0 {
        return Ok(0.0);
    }

    let q_tokens = tokenize(query, &tok_opts);
    let mut seen = HashSet::new();
    let dict = PrefixDict::global();
    let mut score: f64 = 0.0;
    for qt in q_tokens {
        if !seen.insert(qt.clone()) {
            continue;
        }
        if let Some(&wtf) = weighted_tf.get(&qt) {
            let idf = dict.prior_idf(&qt);
            let denom = wtf
                + params.k1 * (1.0 - params.b + params.b * (total_weighted_len / avg_doc_len));
            score += idf * (wtf * (params.k1 + 1.0)) / denom;
        }
    }
    Ok((score * 1_000_000.0).round() / 1_000_000.0)
}
