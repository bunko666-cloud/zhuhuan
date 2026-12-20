use flate2::read::GzDecoder;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::OnceLock;

use crate::error::{validate_opts_keys, Result, ZhuhuanError};

static T2S_CHARS_GZ: &[u8] = include_bytes!("../assets/t2s_chars.tsv.gz");
static TS_PHRASES_GZ: &[u8] = include_bytes!("../assets/ts_phrases.tsv.gz");
static TW2S_PHRASES_GZ: &[u8] = include_bytes!("../assets/tw2s_phrases.tsv.gz");
static TW2S_VARIANTS_GZ: &[u8] = include_bytes!("../assets/tw2s_variants.tsv.gz");

pub struct PhraseReplacer {
    map: HashMap<String, String>,
    prefixes: HashSet<String>,
    max_len: usize,
}

impl PhraseReplacer {
    fn from_gz(bytes: &'static [u8]) -> Self {
        let mut decoder = GzDecoder::new(bytes);
        let mut raw = String::new();
        decoder.read_to_string(&mut raw).expect("decode phrase gz");
        let mut map = HashMap::new();
        let mut prefixes = HashSet::new();
        let mut max_len = 1usize;
        for line in raw.lines() {
            let mut parts = line.split('\t');
            if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
                let clen = k.chars().count();
                if clen > 0 {
                    if clen > max_len {
                        max_len = clen;
                    }
                    let mut byte_idx = 0usize;
                    for ch in k.chars() {
                        byte_idx += ch.len_utf8();
                        if byte_idx < k.len() {
                            prefixes.insert(k[..byte_idx].to_string());
                        }
                    }
                    map.insert(k.to_string(), v.to_string());
                }
            }
        }
        Self {
            map,
            prefixes,
            max_len,
        }
    }

    /// Segmentation-aware phrase replacement: segments each contiguous CJK run via
    /// DAG Viterbi using both the embedded Simplified Chinese dictionary and the phrase table,
    /// then replaces only whole segmented tokens so phrases never slice across word
    /// or idiom boundaries (e.g. "海內存知己" stays intact instead of "海記憶體知己").
    pub fn replace_segmented_tw2s(&self, input: &str) -> String {
        let dict = crate::dict::PrefixDict::global();
        let chars: Vec<char> = input.chars().collect();
        let total = chars.len();
        let mut out = String::with_capacity(input.len());
        let mut idx = 0usize;

        while idx < total {
            if !is_cjk(chars[idx]) {
                out.push(chars[idx]);
                idx += 1;
                continue;
            }
            let run_start = idx;
            while idx < total && is_cjk(chars[idx]) {
                idx += 1;
            }
            let run = &chars[run_start..idx];
            let n = run.len();
            let mut dp = vec![f64::NEG_INFINITY; n + 1];
            let mut route = vec![0usize; n];
            dp[n] = 0.0;

            let mut sub = String::new();
            let mut folded = String::new();
            const PHRASE_PRIOR_FREQ: f64 = 200.0;

            for i in (0..n).rev() {
                sub.clear();
                folded.clear();
                sub.push(run[i]);
                folded.push(t2s_char(run[i]));

                let single_freq = dict
                    .get(&sub)
                    .or_else(|| dict.get(&folded))
                    .filter(|&f| f > 0)
                    .unwrap_or(1) as f64;
                let mut best_score = single_freq.ln() - dict.log_total + dp[i + 1];
                let mut best_end = i + 1;

                for j in (i + 2)..=n {
                    let ch = run[j - 1];
                    sub.push(ch);
                    folded.push(t2s_char(ch));

                    let d_raw = dict.get(&sub);
                    let d_fold = if d_raw.is_none() {
                        dict.get(&folded)
                    } else {
                        None
                    };
                    let in_dict_prefix = d_raw.is_some() || d_fold.is_some();
                    let dict_freq = d_raw.or(d_fold).unwrap_or(0);

                    let phrase_hit = self.map.contains_key(&sub);
                    let in_phrase_prefix = phrase_hit || self.prefixes.contains(&sub);

                    if !in_dict_prefix && !in_phrase_prefix {
                        break;
                    }

                    let edge_freq = if dict_freq > 0 && phrase_hit {
                        (dict_freq as f64).max(PHRASE_PRIOR_FREQ)
                    } else if dict_freq > 0 {
                        dict_freq as f64
                    } else if phrase_hit {
                        PHRASE_PRIOR_FREQ
                    } else {
                        continue;
                    };

                    let score = edge_freq.ln() - dict.log_total + dp[j];
                    if score > best_score {
                        best_score = score;
                        best_end = j;
                    }
                }
                dp[i] = best_score;
                route[i] = best_end;
            }

            let mut p = 0usize;
            while p < n {
                let end = route[p].max(p + 1);
                sub.clear();
                for &c in &run[p..end] {
                    sub.push(c);
                }
                if let Some(rep) = self.map.get(&sub) {
                    out.push_str(rep);
                } else {
                    out.push_str(&sub);
                }
                p = end;
            }
        }
        out
    }

    pub fn replace_longest(&self, input: &str) -> String {
        let chars: Vec<char> = input.chars().collect();
        let n = chars.len();
        let mut out = String::with_capacity(input.len());
        let mut i = 0;
        let mut buf = String::new();
        while i < n {
            let limit = (n - i).min(self.max_len);
            let mut matched = false;
            for l in (2..=limit).rev() {
                buf.clear();
                for &c in &chars[i..i + l] {
                    buf.push(c);
                }
                if let Some(rep) = self.map.get(&buf) {
                    out.push_str(rep);
                    i += l;
                    matched = true;
                    break;
                }
            }
            if !matched {
                out.push(chars[i]);
                i += 1;
            }
        }
        out
    }
}

static T2S_MAP: OnceLock<HashMap<char, char>> = OnceLock::new();
static TS_PHRASES: OnceLock<PhraseReplacer> = OnceLock::new();
static TW2S_PHRASES: OnceLock<PhraseReplacer> = OnceLock::new();
static TW2S_VARIANTS: OnceLock<HashMap<char, char>> = OnceLock::new();

pub fn t2s_map() -> &'static HashMap<char, char> {
    T2S_MAP.get_or_init(|| {
        let mut decoder = GzDecoder::new(T2S_CHARS_GZ);
        let mut raw = String::new();
        decoder.read_to_string(&mut raw).expect("decode t2s gz");
        let mut map = HashMap::with_capacity(4096);
        for line in raw.lines() {
            let mut parts = line.split('\t');
            if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
                if let (Some(kc), Some(vc)) = (k.chars().next(), v.chars().next()) {
                    map.insert(kc, vc);
                }
            }
        }
        map
    })
}

pub fn ts_phrases() -> &'static PhraseReplacer {
    TS_PHRASES.get_or_init(|| PhraseReplacer::from_gz(TS_PHRASES_GZ))
}

pub fn tw2s_phrases() -> &'static PhraseReplacer {
    TW2S_PHRASES.get_or_init(|| PhraseReplacer::from_gz(TW2S_PHRASES_GZ))
}

pub fn tw2s_variants_map() -> &'static HashMap<char, char> {
    TW2S_VARIANTS.get_or_init(|| {
        let mut decoder = GzDecoder::new(TW2S_VARIANTS_GZ);
        let mut raw = String::new();
        decoder.read_to_string(&mut raw).expect("decode tw2s_variants gz");
        let mut map = HashMap::with_capacity(64);
        for line in raw.lines() {
            let mut parts = line.split('\t');
            if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
                if let (Some(kc), Some(vc)) = (k.chars().next(), v.chars().next()) {
                    map.insert(kc, vc);
                }
            }
        }
        map
    })
}

pub fn t2s_char(ch: char) -> char {
    *t2s_map().get(&ch).unwrap_or(&ch)
}

/// Corpus-driven Traditional Chinese -> Simplified Chinese (Unicode 18.0.0 Unihan + sc_dict disambiguation).
pub fn t2s_str(input: &str) -> String {
    let phrases = ts_phrases();
    let cmap = t2s_map();
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut buf = String::new();
    while i < n {
        let limit = (n - i).min(phrases.max_len);
        let mut matched = false;
        for l in (2..=limit).rev() {
            buf.clear();
            for &c in &chars[i..i + l] {
                buf.push(c);
            }
            if let Some(rep) = phrases.map.get(&buf) {
                out.push_str(rep);
                i += l;
                matched = true;
                break;
            }
        }
        if !matched {
            let c = chars[i];
            out.push(*cmap.get(&c).unwrap_or(&c));
            i += 1;
        }
    }
    out
}

/// Taiwan Traditional idioms -> Mainland Simplified Chinese (TW2SPhrases + TW2SVariants + T2S).
pub fn tw2s_str(input: &str) -> String {
    let vmap = tw2s_variants_map();
    let step1: String = input.chars().map(|c| *vmap.get(&c).unwrap_or(&c)).collect();
    let step2 = tw2s_phrases().replace_segmented_tw2s(&step1);
    t2s_str(&step2)
}

pub fn builtin_sc_synonyms() -> &'static [&'static [&'static str]] {
    &[
        &["电脑", "计算机", "微机"],
        &["手机", "移动电话"],
        &["医保", "医疗保险", "基本医疗保险"],
        &["社保", "社会保险"],
        &["快递", "速递"],
        &["高铁", "高速铁路"],
        &["数据库", "资料库"],
        &["软件", "软体"],
        &["内存", "记忆体"],
        &["服务器", "伺服器"],
        &["网络", "网路"],
        &["信息", "资讯"],
        &["人工智能", "ai"],
        &["电子发票", "发票"],
    ]
}

pub fn fullwidth_to_halfwidth(ch: char) -> char {
    match ch {
        '\u{3000}' => ' ',
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch),
        _ => ch,
    }
}

#[derive(Debug, Clone)]
pub struct NormalizeOpts {
    pub t2s: bool,
    pub sc_phrases: bool,
    pub halfwidth: bool,
    pub lowercase: bool,
    pub collapse_spaces: bool,
}

impl Default for NormalizeOpts {
    fn default() -> Self {
        Self {
            t2s: true,
            sc_phrases: true,
            halfwidth: true,
            lowercase: true,
            collapse_spaces: true,
        }
    }
}

impl NormalizeOpts {
    pub fn from_json(opts: &Value) -> Result<Self> {
        validate_opts_keys(
            opts,
            &["t2s", "sc_phrases", "halfwidth", "lowercase", "collapse_spaces"],
        )?;
        let mut out = Self::default();
        if let Some(m) = opts.as_object() {
            if let Some(v) = m.get("t2s") {
                out.t2s = v
                    .as_bool()
                    .ok_or_else(|| ZhuhuanError::InvalidArgument("t2s must be boolean".into()))?;
            }
            if let Some(v) = m.get("sc_phrases") {
                out.sc_phrases = v.as_bool().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("sc_phrases must be boolean".into())
                })?;
            }
            if let Some(v) = m.get("halfwidth") {
                out.halfwidth = v.as_bool().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("halfwidth must be boolean".into())
                })?;
            }
            if let Some(v) = m.get("lowercase") {
                out.lowercase = v.as_bool().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("lowercase must be boolean".into())
                })?;
            }
            if let Some(v) = m.get("collapse_spaces") {
                out.collapse_spaces = v.as_bool().ok_or_else(|| {
                    ZhuhuanError::InvalidArgument("collapse_spaces must be boolean".into())
                })?;
            }
        }
        Ok(out)
    }
}

pub fn normalize_char(mut ch: char, opts: &NormalizeOpts) -> char {
    if opts.halfwidth {
        ch = fullwidth_to_halfwidth(ch);
    }
    if opts.t2s {
        ch = t2s_char(ch);
    }
    if opts.lowercase && ch.is_ascii_uppercase() {
        ch = ch.to_ascii_lowercase();
    }
    ch
}

pub fn normalize_text(input: &str, opts: &NormalizeOpts) -> String {
    let owned;
    let src: &str = if opts.t2s && opts.sc_phrases {
        owned = tw2s_str(input);
        &owned
    } else if opts.t2s {
        owned = t2s_str(input);
        &owned
    } else {
        input
    };
    let mut out = String::with_capacity(src.len());
    let mut prev_space = false;
    for raw in src.chars() {
        let ch = normalize_char(raw, opts);
        if opts.collapse_spaces && ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if opts.collapse_spaces && out.ends_with(' ') {
        out.pop();
    }
    out
}

pub fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0xF900..=0xFAFF
    )
}

pub fn is_punct_or_symbol(ch: char) -> bool {
    if ch.is_ascii_punctuation() || ch.is_whitespace() {
        return true;
    }
    matches!(
        ch as u32,
        0x2000..=0x206F | 0x3000..=0x303F | 0xFF00..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65
    )
}

static STOPWORDS: OnceLock<HashSet<&'static str>> = OnceLock::new();

pub fn stopwords() -> &'static HashSet<&'static str> {
    STOPWORDS.get_or_init(|| {
        [
            "的", "了", "和", "是", "在", "就", "都", "而", "及", "与", "着", "或", "一个",
            "没有", "我们", "你们", "他们", "她们", "它们", "自己", "什么", "这个", "那个",
            "这些", "那些", "因为", "所以", "但是", "如果", "虽然", "然而", "已经", "可以",
            "进行", "通过", "以及", "关于", "对于", "之", "也", "把", "被", "从", "对", "为",
            "于", "以", "上", "下", "中", "个", "不", "很", "更", "最", "又", "再", "还",
            "有", "这", "那", "会", "能", "要", "到", "说", "人", "我", "你", "他", "她",
            "它", "吗", "呢", "吧", "啊", "呀", "哦", "嗯",
            "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
        ]
        .into_iter()
        .collect()
    })
}

pub fn is_stopword(word: &str) -> bool {
    stopwords().contains(word)
}

#[cfg(test)]
mod seg_tw2s_tests {
    use super::*;

    #[test]
    fn zero_opencc_segmentation_aware_tw2s_regression_suite() {
        assert_eq!(tw2s_str("海內存知己，天涯若比鄰"), "海内存知己，天涯若比邻");
        assert_eq!(tw2s_str("國內存在不少問題"), "国内存在不少问题");
        assert_eq!(tw2s_str("伺服器記憶體不足"), "服务器内存不足");
        assert_eq!(
            tw2s_str("軟體資料庫記憶體伺服器網路資訊"),
            "软件数据库内存服务器网络信息"
        );
        assert_eq!(
            tw2s_str("雷射印表機與隨身碟與滑鼠"),
            "激光打印机与优盘与鼠标"
        );
        assert_eq!(
            tw2s_str("記憶體洩漏與分散式叢集負載平衡"),
            "内存泄漏与分布式集群负载均衡"
        );
        assert_eq!(
            tw2s_str("人工智慧與全文檢索資料庫調校"),
            "人工智能与全文检索数据库调优"
        );
        assert_eq!(tw2s_str("捷運公車計程車與腳踏車"), "地铁公交车出租车与自行车");
    }
}
