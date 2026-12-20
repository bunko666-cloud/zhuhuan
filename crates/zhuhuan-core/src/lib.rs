pub mod bm25;
pub mod dict;
pub mod error;
pub mod normalize;
pub mod segment;

pub use bm25::{
    bm25_doc, bm25_explain, bm25_idf, bm25_rank, bm25_score, bm25f_doc, keywords, similarity,
    snippet, term_freq, tsquery_text, Bm25ExplainReport, Bm25Params, Bm25TermExplain,
    KeywordEntry, RankResult, RankedDoc, TermFreqEntry, TermFreqReport,
};
pub use error::{Result, ZhuhuanError};
pub use normalize::{
    builtin_sc_synonyms, is_stopword, normalize_text, t2s_str, tw2s_str, NormalizeOpts,
};
pub use segment::{index_text, tokenize, tokenize_spans, SegmentMode, TokenSpan, TokenizeOpts};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_t2s_and_tw2s_idioms() {
        assert_eq!(t2s_str("臺灣數據庫的全文檢索"), "台湾数据库的全文检索");
        assert_eq!(tw2s_str("軟體資料庫記憶體伺服器網路資訊"), "软件数据库内存服务器网络信息");
        let opts = NormalizeOpts::default();
        assert_eq!(
            normalize_text("PostgreSQL 19　資料庫與人工智能", &opts),
            "postgresql 19 数据库与人工智能"
        );
        assert!(is_stopword("的"));
        assert!(!is_stopword("数据库"));
    }

    #[test]
    fn tokenizes_mainland_and_thuocl_terms() {
        let opts = TokenizeOpts::default();
        let toks = tokenize("北京地铁与支付宝电子发票及新能源汽车人工智能全文检索", &opts);
        assert!(toks.contains(&"支付宝".to_string()), "got {toks:?}");
        assert!(toks.contains(&"电子发票".to_string()), "got {toks:?}");
        assert!(toks.contains(&"人工智能".to_string()), "got {toks:?}");

        let custom_opts = TokenizeOpts {
            custom_dict: vec!["星河冷链".into(), "澄光检测".into()],
            ..TokenizeOpts::default()
        };
        let ctoks = tokenize("星河冷链委托澄光检测进行质量抽检", &custom_opts);
        assert!(ctoks.contains(&"星河冷链".to_string()), "got {ctoks:?}");
        assert!(ctoks.contains(&"澄光检测".to_string()), "got {ctoks:?}");
    }

    #[test]
    fn advanced_tsquery_bm25f_and_explain() {
        let q_phrase = tsquery_text("北京数据库", &json!({"operator": "phrase"})).unwrap();
        assert_eq!(q_phrase, "'北京' <-> '数据库'");

        let q_prox = tsquery_text("北京数据库", &json!({"operator": "proximity", "proximity": 3})).unwrap();
        assert_eq!(q_prox, "'北京' <3> '数据库'");

        let q_pref = tsquery_text("人工智", &json!({"prefix": true})).unwrap();
        assert!(q_pref.ends_with(":*"));

        let q_syn = tsquery_text("电脑", &json!({"synonyms": true})).unwrap();
        assert!(q_syn.contains("'电脑' | '计算机'"));

        let s_title = bm25f_doc(
            &json!({"title": "人工智能数据库", "body": "今天天气晴朗"}),
            &json!({"title": 3.0, "body": 1.0}),
            "人工智能数据库",
            &json!({}),
        ).unwrap();
        let s_body = bm25f_doc(
            &json!({"title": "今天天气晴朗", "body": "人工智能数据库"}),
            &json!({"title": 3.0, "body": 1.0}),
            "人工智能数据库",
            &json!({}),
        ).unwrap();
        assert!(s_title > s_body);

        let exp = bm25_explain("人工智能与全文检索数据库调优实战", "人工智能数据库", 100.0, &json!({})).unwrap();
        assert!(exp.score > 0.0);
        assert!(!exp.terms.is_empty());
    }
}
