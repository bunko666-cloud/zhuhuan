use serde_json::Value;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ZhuhuanError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

pub type Result<T> = std::result::Result<T, ZhuhuanError>;

pub fn validate_opts_keys(opts: &Value, allowed: &[&str]) -> Result<()> {
    let Some(map) = opts.as_object() else {
        if opts.is_null() {
            return Ok(());
        }
        return Err(ZhuhuanError::InvalidArgument(
            "opts must be a JSON object".to_string(),
        ));
    };
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            let suggestion = closest_key(key, allowed);
            let allowed_list = allowed.join(", ");
            if let Some(sug) = suggestion {
                return Err(ZhuhuanError::InvalidArgument(format!(
                    "unknown option '{key}' (did you mean '{sug}'? allowed: {allowed_list})"
                )));
            }
            return Err(ZhuhuanError::InvalidArgument(format!(
                "unknown option '{key}' (allowed: {allowed_list})"
            )));
        }
    }
    Ok(())
}

fn closest_key<'a>(needle: &str, candidates: &[&'a str]) -> Option<&'a str> {
    let mut best: Option<(&str, usize)> = None;
    for &cand in candidates {
        let d = edit_distance(needle, cand);
        if d <= 3 {
            if best.map_or(true, |(_, bd)| d < bd) {
                best = Some((cand, d));
            }
        }
    }
    best.map(|(c, _)| c)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}
