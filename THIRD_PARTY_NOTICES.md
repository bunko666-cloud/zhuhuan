# Third-Party Notices

`zhuhuan` uses zero OpenCC data and zero GPL-licensed data. Embedded lexicons and character tables are built exclusively from:

1. **fxsjy/jieba (`dict.txt`)**:
   - Source: https://github.com/fxsjy/jieba
   - License: MIT
2. **THUOCL (Tsinghua University Open Chinese Lexicon — 11 domains)**:
   - Source: https://github.com/thunlp/THUOCL
   - License: MIT
3. **Unicode Consortium — Unihan Database (Unicode 18.0.0)**:
   - `Unihan_Variants.txt` (`kSimplifiedVariant`, `kTraditionalVariant`)
   - License: Unicode License v3 (https://www.unicode.org/license.txt)
4. **Original Cross-Strait Regional Vocabulary**:
   - Authored and verified for `huamei` / `zhuhuan`, applied strictly at DAG-segmented word boundaries.
   - License: MIT OR Apache-2.0
