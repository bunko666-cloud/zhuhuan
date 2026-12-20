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
    max_len: usize,
}

impl PhraseReplacer {
    fn from_gz(bytes: &'static [u8]) -> Self {
        let mut decoder = GzDecoder::new(bytes);
        let mut raw = String::new();
        decoder.read_to_string(&mut raw).expect("decode phrase gz");
        let mut map = HashMap::new();
        let mut max_len = 1usize;
        for line in raw.lines() {
            let mut parts = line.split('\t');
            if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
                let clen = k.chars().count();
                if clen > 0 {
                    if clen > max_len {
                        max_len = clen;
                    }
                    map.insert(k.to_string(), v.to_string());
                }
            }
        }
        Self { map, max_len }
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

/// Phrase-aware Traditional Chinese -> Simplified Chinese (OpenCC TSPhrases + TSCharacters).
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
    let step2 = tw2s_phrases().replace_longest(&step1);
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
