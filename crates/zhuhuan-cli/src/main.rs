use clap::{Parser, Subcommand};
use zhuhuan_core::{
    bm25_doc, bm25_rank, index_text, keywords, normalize_text, t2s_str, similarity, snippet,
    term_freq, tokenize, tsquery_text, NormalizeOpts, TokenizeOpts,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "zhuhuan",
    version,
    about = "Crested Ibis (zhuhuan) — Pure-Rust Simplified Chinese tokenizer & Okapi BM25 search CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Normalize text (halfwidth, S2T, Taiwan variant folding, lowercase)
    Normalize {
        text: Option<String>,
        #[arg(long, default_value = "{}")]
        opts: String,
    },
    /// Convert Simplified Chinese to Simplified Chinese
    Tw2s {
        text: Option<String>,
    },
    /// Explain BM25 per-term score breakdown
    Bm25Explain {
        #[arg(short = 'q', long)]
        query: String,
        #[arg(long, default_value_t = 100.0)]
        avg_doc_len: f64,
        #[arg(long, default_value = "{}")]
        opts: String,
        text: Option<String>,
    },
    T2s { text: Option<String> },
    /// Tokenize Traditional/Simplified Chinese text
    Tokenize {
        text: Option<String>,
        #[arg(long, default_value = "{}")]
        opts: String,
        #[arg(short = 'd', long = "dict")]
        custom_dict: Vec<String>,
    },
    /// Emit space-separated index text for PG tsvector
    IndexText {
        text: Option<String>,
        #[arg(long, default_value = "{}")]
        opts: String,
    },
    /// Emit PG simple tsquery string
    Tsquery {
        query: String,
        #[arg(long, default_value = "{}")]
        opts: String,
    },
    /// Single-document BM25 score
    Bm25Doc {
        #[arg(short = 'q', long)]
        query: String,
        #[arg(long, default_value_t = 100.0)]
        avg_doc_len: f64,
        #[arg(long, default_value = "{}")]
        opts: String,
        text: Option<String>,
    },
    /// Extract highlighted context snippet
    Snippet {
        #[arg(short = 'q', long)]
        query: String,
        #[arg(long, default_value = "{}")]
        opts: String,
        text: Option<String>,
    },
    /// Term frequency report (JSON)
    TermFreq {
        text: Option<String>,
        #[arg(long, default_value = "{}")]
        opts: String,
    },
    /// Top-K keywords extraction (JSON)
    Keywords {
        text: Option<String>,
        #[arg(long, default_value_t = 10)]
        top_k: i32,
        #[arg(long, default_value = "{}")]
        opts: String,
    },
    /// IDF-weighted cosine similarity between two texts
    Similarity {
        text_a: String,
        text_b: String,
        #[arg(long, default_value = "{}")]
        opts: String,
    },
    /// Full-text BM25 search across local text/Markdown files in a directory
    Search {
        dir: PathBuf,
        #[arg(short = 'q', long)]
        query: String,
        #[arg(short = 'r', long)]
        recursive: bool,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, default_value = "md,txt")]
        ext: String,
        #[arg(short = 'j', long, default_value_t = 4)]
        jobs: usize,
        #[arg(long, default_value = "{}")]
        opts: String,
    },
}

fn read_text_or_stdin(arg: Option<String>) -> String {
    if let Some(s) = arg {
        if s != "-" {
            return s;
        }
    }
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
        eprintln!("error reading stdin: {e}");
        process::exit(1);
    });
    buf
}

fn parse_json(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|e| {
        eprintln!("invalid JSON for --opts: {e}");
        process::exit(2);
    })
}

fn collect_files(dir: &Path, recursive: bool, exts: &[String], out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut sorted: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    sorted.sort();
    for p in sorted {
        if p.is_dir() {
            if recursive {
                collect_files(&p, true, exts, out);
            }
        } else if p.is_file() {
            let ok = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| exts.iter().any(|x| x.eq_ignore_ascii_case(e)))
                .unwrap_or(false);
            if ok {
                out.push(p);
            }
        }
    }
}

#[derive(Serialize)]
struct SearchHit {
    path: String,
    score: f64,
    matched_terms: Vec<String>,
    snippet: String,
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Normalize { text, opts } => {
            let input = read_text_or_stdin(text);
            let o = NormalizeOpts::from_json(&parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{}", normalize_text(&input, &o));
        }
        Commands::Tw2s { text } => {
            let input = read_text_or_stdin(text);
            println!("{}", zhuhuan_core::tw2s_str(&input));
        }
        Commands::Bm25Explain { query, avg_doc_len, opts, text } => {
            let input = read_text_or_stdin(text);
            let o = parse_json(&opts);
            let rep = zhuhuan_core::bm25_explain(&input, &query, avg_doc_len, &o).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        Commands::T2s { text } => {
            let input = read_text_or_stdin(text);
            println!("{}", t2s_str(&input));
        }
        Commands::Tokenize {
            text,
            opts,
            custom_dict,
        } => {
            let input = read_text_or_stdin(text);
            let mut o = TokenizeOpts::from_json(&parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            o.custom_dict.extend(custom_dict);
            let toks = tokenize(&input, &o);
            println!("{}", serde_json::to_string(&toks).unwrap());
        }
        Commands::IndexText { text, opts } => {
            let input = read_text_or_stdin(text);
            let o = TokenizeOpts::from_json(&parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{}", index_text(&input, &o));
        }
        Commands::Tsquery { query, opts } => {
            let q = tsquery_text(&query, &parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{q}");
        }
        Commands::Bm25Doc {
            query,
            avg_doc_len,
            opts,
            text,
        } => {
            let input = read_text_or_stdin(text);
            let score = bm25_doc(&input, &query, avg_doc_len, &parse_json(&opts)).unwrap_or_else(
                |e| {
                    eprintln!("{e}");
                    process::exit(2);
                },
            );
            println!("{score:.6}");
        }
        Commands::Snippet { query, opts, text } => {
            let input = read_text_or_stdin(text);
            let s = snippet(&input, &query, &parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{s}");
        }
        Commands::TermFreq { text, opts } => {
            let input = read_text_or_stdin(text);
            let o = TokenizeOpts::from_json(&parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{}", serde_json::to_string_pretty(&term_freq(&input, &o)).unwrap());
        }
        Commands::Keywords { text, top_k, opts } => {
            let input = read_text_or_stdin(text);
            let o = TokenizeOpts::from_json(&parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            let kws = keywords(&input, top_k, &o).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{}", serde_json::to_string_pretty(&kws).unwrap());
        }
        Commands::Similarity {
            text_a,
            text_b,
            opts,
        } => {
            let o = TokenizeOpts::from_json(&parse_json(&opts)).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });
            println!("{:.6}", similarity(&text_a, &text_b, &o));
        }
        Commands::Search {
            dir,
            query,
            recursive,
            top_k,
            ext,
            jobs,
            opts,
        } => {
            let t0 = Instant::now();
            let exts: Vec<String> = ext
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut files = Vec::new();
            collect_files(&dir, recursive, &exts, &mut files);

            // Parallel file reading across `jobs` threads
            let workers = jobs.max(1).min(files.len().max(1));
            let next = AtomicUsize::new(0);
            let loaded: Mutex<Vec<(usize, String, String)>> = Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= files.len() {
                            break;
                        }
                        if let Ok(content) = fs::read_to_string(&files[idx]) {
                            let rel = files[idx]
                                .strip_prefix(&dir)
                                .unwrap_or(&files[idx])
                                .display()
                                .to_string();
                            loaded.lock().unwrap().push((idx, rel, content));
                        }
                    });
                }
            });
            let mut items = loaded.into_inner().unwrap();
            items.sort_by_key(|(idx, _, _)| *idx);
            let paths: Vec<String> = items.iter().map(|(_, p, _)| p.clone()).collect();
            let docs: Vec<String> = items.into_iter().map(|(_, _, c)| c).collect();

            let mut rank_opts = parse_json(&opts);
            if let Some(m) = rank_opts.as_object_mut() {
                m.insert("top_k".into(), json!(top_k));
            }
            let ranked = bm25_rank(&docs, &query, &rank_opts).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(2);
            });

            let hits: Vec<SearchHit> = ranked
                .hits
                .into_iter()
                .map(|h| {
                    let snip = snippet(&docs[h.index], &query, &json!({"max_chars": 120}))
                        .unwrap_or_default();
                    SearchHit {
                        path: paths[h.index].clone(),
                        score: h.score,
                        matched_terms: h.matched_terms,
                        snippet: snip,
                    }
                })
                .collect();

            let report = json!({
                "total_files": paths.len(),
                "avg_doc_len": ranked.avg_doc_len,
                "query_terms": ranked.query_terms,
                "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                "hits": hits,
            });
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
    }
}
