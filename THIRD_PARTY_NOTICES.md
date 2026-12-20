# Third-Party Notices

`zhuhuan` (朱䴉) is dual-licensed under MIT or Apache-2.0.
Its embedded Simplified Chinese vocabulary and Traditional-to-Simplified conversion tables are derived from the following permissively licensed open-source sources:

## 1. Jieba Simplified Chinese Lexicon (`dict.txt`)

- **Project**: `fxsjy/jieba` (https://github.com/fxsjy/jieba)
- **License**: MIT License
- **Usage**: Base Simplified Chinese vocabulary and frequency weights (349,046 entries) merged into `crates/zhuhuan-core/assets/sc_dict.tsv.gz`.

## 2. THUOCL — Tsinghua University Open Chinese Lexicon

- **Project**: `thunlp/THUOCL` (https://github.com/thunlp/THUOCL), Natural Language Processing Lab at Tsinghua University
- **License**: MIT License
- **Usage**: 11 domain lexicons (`IT`, `animal`, `caijing`, `car`, `chengyu`, `diming`, `food`, `law`, `lishimingren`, `medical`, `poem`) adding 126,788 domain-specific terms and boosting 28,951 frequency entries in `crates/zhuhuan-core/assets/sc_dict.tsv.gz`.

## 3. OpenCC (Open Chinese Convert)

- **Project**: `BYVoid/OpenCC` (https://github.com/BYVoid/OpenCC)
- **License**: Apache License 2.0
- **Usage**: `TSCharacters.txt`, `TSPhrases.txt`, `TWPhrasesRev.txt`, `TWVariantsRevPhrases.txt`, and `TWVariants.txt` for phrase-aware Traditional-to-Simplified and Taiwan-to-Mainland idiom conversion (`t2s_chars.tsv.gz`, `ts_phrases.tsv.gz`, `tw2s_phrases.tsv.gz`, `tw2s_variants.tsv.gz`).
