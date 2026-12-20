use zhuhuan_core::{
    bm25_doc as core_bm25_doc, bm25_idf as core_bm25_idf, bm25_rank as core_bm25_rank,
    bm25_score as core_bm25_score, index_text as core_index_text,
    is_stopword as core_is_stopword, keywords as core_keywords, normalize_text, t2s_str,
    similarity as core_similarity, snippet as core_snippet, term_freq as core_term_freq,
    tokenize as core_tokenize, tokenize_spans, tsquery_text as core_tsquery_text, Bm25Params,
    ZhuhuanError, NormalizeOpts, TokenizeOpts,
};
use pgrx::prelude::*;
use pgrx::JsonB;
use serde_json::{json, Value};

::pgrx::pg_module_magic!(name, version);

fn err_to_pg(e: ZhuhuanError) -> ! {
    ereport!(
        ERROR,
        PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
        format!("{e}")
    );
}

fn opts_val(opts: Option<JsonB>) -> Value {
    opts.map(|j| j.0).unwrap_or_else(|| json!({}))
}

// ---------------------------------------------------------------------------
// Group A: Normalization, S2T & Stopwords (3 functions)
// ---------------------------------------------------------------------------

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_normalize(input: &str, opts: default!(Option<JsonB>, "'{}'::jsonb")) -> String {
    let o = NormalizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    normalize_text(input, &o)
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_t2s(input: &str) -> String {
    t2s_str(input)
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_is_stopword(word: &str) -> bool {
    core_is_stopword(word)
}

// ---------------------------------------------------------------------------
// Group B: Simplified Chinese (Mainland China) Tokenizer (4 functions)
// ---------------------------------------------------------------------------

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_tokenize(input: &str, opts: default!(Option<JsonB>, "'{}'::jsonb")) -> Vec<String> {
    let o = TokenizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    core_tokenize(input, &o)
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_tokenize_with_dict(
    input: &str,
    custom_dict: Vec<String>,
    opts: default!(Option<JsonB>, "'{}'::jsonb"),
) -> Vec<String> {
    let mut o = TokenizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    o.custom_dict.extend(custom_dict);
    core_tokenize(input, &o)
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_tokenize_positions(input: &str, opts: default!(Option<JsonB>, "'{}'::jsonb")) -> JsonB {
    let o = TokenizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    let spans = tokenize_spans(input, &o);
    JsonB(serde_json::to_value(spans).unwrap_or_else(|_| json!([])))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_index_text(input: &str, opts: default!(Option<JsonB>, "'{}'::jsonb")) -> String {
    let o = TokenizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    core_index_text(input, &o)
}

// ---------------------------------------------------------------------------
// Group C: PostgreSQL Native GIN tsvector / tsquery Bridge (3 functions)
// ---------------------------------------------------------------------------

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_tsquery_text(query: &str, opts: default!(Option<JsonB>, "'{}'::jsonb")) -> String {
    core_tsquery_text(query, &opts_val(opts)).unwrap_or_else(|e| err_to_pg(e))
}


#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_tw2s(input: &str) -> String {
    zhuhuan_core::tw2s_str(input)
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_bm25f_doc(
    fields: JsonB,
    weights: JsonB,
    query: &str,
    opts: default!(JsonB, "'{}'::jsonb"),
) -> f64 {
    zhuhuan_core::bm25f_doc(&fields.0, &weights.0, query, &opts.0).unwrap_or_else(|e| pgrx::error!("{e}"))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_bm25_explain(
    doc: &str,
    query: &str,
    avg_doc_len: default!(f64, 100.0),
    opts: default!(JsonB, "'{}'::jsonb"),
) -> JsonB {
    let rep = zhuhuan_core::bm25_explain(doc, query, avg_doc_len, &opts.0).unwrap_or_else(|e| pgrx::error!("{e}"));
    JsonB(serde_json::to_value(rep).unwrap_or_default())
}

extension_sql!(
    r#"
CREATE OR REPLACE FUNCTION zhuhuan_to_tsvector(input text, opts jsonb DEFAULT '{"mode":"search","remove_stopwords":true}'::jsonb)
RETURNS tsvector
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
STRICT
AS $$
    SELECT to_tsvector('simple', zhuhuan_index_text(input, opts));
$$;

CREATE OR REPLACE FUNCTION zhuhuan_to_tsquery(query text, opts jsonb DEFAULT '{}'::jsonb)
RETURNS tsquery
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
STRICT
AS $$
    SELECT CASE
        WHEN zhuhuan_tsquery_text(query, opts) = '' THEN NULL::tsquery
        ELSE to_tsquery('simple', zhuhuan_tsquery_text(query, opts))
    END;
$$;

CREATE OR REPLACE FUNCTION zhuhuan_to_tsvector_weighted(
    input text,
    weight text DEFAULT 'A',
    opts jsonb DEFAULT '{}'::jsonb
)
RETURNS tsvector
LANGUAGE sql
IMMUTABLE
STRICT
PARALLEL SAFE
AS $$
    SELECT setweight(zhuhuan_to_tsvector(input, opts), upper(left(weight, 1))::"char");
$$;
"#,
    name = "zhuhuan_tsvector_wrappers",
    requires = [zhuhuan_index_text, zhuhuan_tsquery_text]
);

// ---------------------------------------------------------------------------
// Group D: Okapi BM25 Ranking, Snippet Highlight, Keywords & Similarity (8 functions)
// ---------------------------------------------------------------------------

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_bm25_idf(doc_freq: i32, total_docs: i32) -> f64 {
    core_bm25_idf(doc_freq, total_docs).unwrap_or_else(|e| err_to_pg(e))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_bm25_score(
    doc_tokens: Vec<String>,
    query_tokens: Vec<String>,
    doc_freqs: Vec<i32>,
    total_docs: i32,
    avg_doc_len: f64,
    opts: default!(Option<JsonB>, "'{}'::jsonb"),
) -> f64 {
    let params = Bm25Params::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    core_bm25_score(
        &doc_tokens,
        &query_tokens,
        &doc_freqs,
        total_docs,
        avg_doc_len,
        &params,
    )
    .unwrap_or_else(|e| err_to_pg(e))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_bm25_doc(
    doc: &str,
    query: &str,
    avg_doc_len: default!(f64, 100.0),
    opts: default!(Option<JsonB>, "'{}'::jsonb"),
) -> f64 {
    core_bm25_doc(doc, query, avg_doc_len, &opts_val(opts)).unwrap_or_else(|e| err_to_pg(e))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_bm25_rank(
    docs: Vec<String>,
    query: &str,
    opts: default!(Option<JsonB>, "'{}'::jsonb"),
) -> JsonB {
    let res = core_bm25_rank(&docs, query, &opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    JsonB(serde_json::to_value(res).unwrap_or_else(|_| json!({})))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_snippet(
    doc: &str,
    query: &str,
    opts: default!(Option<JsonB>, "'{}'::jsonb"),
) -> String {
    core_snippet(doc, query, &opts_val(opts)).unwrap_or_else(|e| err_to_pg(e))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_term_freq(doc: &str, opts: default!(Option<JsonB>, "'{}'::jsonb")) -> JsonB {
    let o = TokenizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    let rep = core_term_freq(doc, &o);
    JsonB(serde_json::to_value(rep).unwrap_or_else(|_| json!({})))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_keywords(
    doc: &str,
    top_k: default!(i32, 10),
    opts: default!(Option<JsonB>, "'{}'::jsonb"),
) -> JsonB {
    let o = TokenizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    let kws = core_keywords(doc, top_k, &o).unwrap_or_else(|e| err_to_pg(e));
    JsonB(serde_json::to_value(kws).unwrap_or_else(|_| json!([])))
}

#[pg_extern(immutable, parallel_safe, strict)]
fn zhuhuan_similarity(
    text_a: &str,
    text_b: &str,
    opts: default!(Option<JsonB>, "'{}'::jsonb"),
) -> f64 {
    let o = TokenizeOpts::from_json(&opts_val(opts)).unwrap_or_else(|e| err_to_pg(e));
    core_similarity(text_a, text_b, &o)
}
