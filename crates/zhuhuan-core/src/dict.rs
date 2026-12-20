use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

const TW_DICT_GZ: &[u8] = include_bytes!("../assets/sc_dict.tsv.gz");

pub struct PrefixDict {
    /// Entry present with freq > 0 means valid word; freq == 0 means prefix only.
    entries: HashMap<String, u64>,
    pub log_total: f64,
    pub max_word_chars: usize,
    pub word_count: usize,
}

static GLOBAL_DICT: OnceLock<PrefixDict> = OnceLock::new();

impl PrefixDict {
    pub fn global() -> &'static Self {
        GLOBAL_DICT.get_or_init(Self::load_embedded)
    }

    fn load_embedded() -> Self {
        let mut decoder = GzDecoder::new(TW_DICT_GZ);
        let mut text = String::new();
        decoder
            .read_to_string(&mut text)
            .expect("embedded tw_dict.tsv.gz must decompress");

        let mut entries: HashMap<String, u64> = HashMap::with_capacity(550_000);
        let mut total_freq: u64 = 0;
        let mut max_word_chars: usize = 1;
        let mut word_count: usize = 0;

        for line in text.lines() {
            let mut parts = line.split('\t');
            let (Some(word), Some(freq_s)) = (parts.next(), parts.next()) else {
                continue;
            };
            let Ok(freq) = freq_s.parse::<u64>() else {
                continue;
            };
            if word.is_empty() || freq == 0 {
                continue;
            }
            let char_len = word.chars().count();
            if char_len > max_word_chars {
                max_word_chars = char_len;
            }
            total_freq = total_freq.saturating_add(freq);
            word_count += 1;

            // Insert prefixes with 0 if absent
            let mut byte_idx = 0usize;
            for ch in word.chars() {
                byte_idx += ch.len_utf8();
                if byte_idx < word.len() {
                    let prefix = &word[..byte_idx];
                    if !entries.contains_key(prefix) {
                        entries.insert(prefix.to_string(), 0);
                    }
                }
            }
            entries.insert(word.to_string(), freq);
        }

        Self {
            entries,
            log_total: (total_freq.max(1) as f64).ln(),
            max_word_chars,
            word_count,
        }
    }

    #[inline]
    pub fn get(&self, s: &str) -> Option<u64> {
        self.entries.get(s).copied()
    }

    /// Prior IDF weight from embedded corpus frequency (higher for rarer domain terms).
    pub fn prior_idf(&self, term: &str) -> f64 {
        let total = self.log_total.exp();
        match self.entries.get(term).copied() {
            Some(f) if f > 0 => ((total + 1.0) / (f as f64 + 1.0)).ln().max(0.5),
            _ => (total + 1.0).ln().min(14.0),
        }
    }
}
