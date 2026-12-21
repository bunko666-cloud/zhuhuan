# zhuhuan（朱䴉）

<p align="center"><img src="assets/zhuhuan-logo.jpg" width="200" alt="zhuhuan logo" /></p>

![朱䴉 zhuhuan Hero](assets/zhuhuan-hero.jpg)

Pure-Rust Simplified Chinese tokenizer, zero-OpenCC segmentation-aware Traditional-to-Simplified & Taiwan-to-Mainland converter (Unicode 18.0.0 Unihan + corpus-driven), native PostgreSQL 19 GIN `tsvector`/`tsquery` bridge, and Okapi BM25 / BM25F search engine.

Designed as the Simplified Chinese counterpart to [huamei（台灣畫眉）](https://github.com/bunko666-cloud/huamei) so each Chinese writing standard keeps its own clean, high-accuracy corpus without cross-variant dilution.

## Embedded Open-Source Lexicons (100% Permissive MIT / Apache-2.0)

- **475,840-entry Simplified Chinese vocabulary & frequency lexicon** (`sc_dict.tsv.gz`, 2.61 MiB):
  - `fxsjy/jieba` `dict.txt` (MIT): 349,046 base Simplified Chinese entries.
  - `thunlp/THUOCL` Tsinghua University Open Chinese Lexicon (MIT): 11 domain lexicons (`IT`, `animal`, `caijing`, `car`, `chengyu`, `diming`, `food`, `law`, `lishimingren`, `medical`, `poem`) adding 126,788 domain entries and boosting 28,951 weights.
- **Zero-OpenCC T2S & TW2S engine** (Unicode License v3 + Apache-2.0): built directly from official Unicode 18.0.0 `Unihan_Variants.txt` (6,884 T2S character mappings), corpus-driven disambiguation (2,815 entries), and an original DAG segmentation-aware Taiwan→Mainland vocabulary table (135 entries), aligning `軟體資料庫記憶體伺服器網路資訊` → `软件数据库内存服务器网络信息` while preserving word/idiom boundaries (`海內存知己，天涯若比鄰` → `海内存知己，天涯若比邻`).

## Architecture (3-Crate Workspace)

- `crates/zhuhuan-core`: Pure-Rust DAG Viterbi segmentation (`accurate`, `search`, `full`), Unicode 18.0.0 Unihan + segmentation-aware T2S/TW2S normalization, built-in Mainland synonym expansion, Okapi BM25 / multi-field BM25F / per-term BM25 explain, `<mark>` snippet extraction, keywords, and cosine similarity.
- `crates/zhuhuan-pg`: PostgreSQL 19 (`pgrx` 0.19.x) extension (`zhuhuan.so`, 6.6 MiB) exposing **22 / 22 `IMMUTABLE`, `PARALLEL SAFE`, `STRICT`** functions.
- `crates/zhuhuan-cli`: Standalone single binary (`zhuhuan`, 4.2 MiB) sharing the exact same `zhuhuan-core` engine for local directory BM25 search, tokenization, T2S/TW2S conversion, and BM25 score inspection.

## Verified Benchmarks (PostgreSQL 19.0, x86_64)

- **22 / 22 functions**: `IMMUTABLE` (`provolatile = 'i'`) + `PARALLEL SAFE` (`proparallel = 's'`).
- **5,000-doc GIN + BM25 Top-10**: `Bitmap Index Scan` `0.031 ms`, total Execution Time `0.869 ms`.
- **30,000-doc Full-Table BM25**: Serial `394.041 ms` vs 4-Worker Parallel Query `328.801 ms`.
- **Standalone CLI (`zhuhuan search`)**: 117 Markdown blog posts indexed and ranked in `383.91 ms` with automatic Traditional-to-Simplified alignment.

## License

Dual-licensed under MIT or Apache-2.0. See `THIRD_PARTY_NOTICES.md` for `jieba` (MIT), `THUOCL` (MIT), and Unicode Consortium Unihan 18.0.0 (Unicode License v3) attributions.

### What's New in v0.2.1

- v0.2.1: expanded to 591 audited pure-lexical Cross-Strait pairs across 13 professional domains (575 TW2S entries, including 77 historical transliteration alignments), verified 32/32 exact round-trip with huamei on PG 19.0.

## Sibling Project: huamei（台灣畫眉）

![台灣畫眉 huamei 與朱䴉 zhuhuan 同枝合唱](assets/huamei-zhuhuan-duet-hero.jpg)

`zhuhuan` focuses on pure Simplified Chinese corpora; its Taiwan Traditional Chinese mirror [huamei（台灣畫眉）](https://github.com/bunko666-cloud/huamei) shares the exact same 22-function `IMMUTABLE` / `PARALLEL SAFE` architecture and 591-pair 13-domain Cross-Strait lexicon, verified 32/32 exact round-trip on live PostgreSQL 19.0.
