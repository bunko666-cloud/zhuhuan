#!/usr/bin/env python3
"""
Zero-OpenCC Chinese Variant & Cross-Strait Regional Lexicon Generator (v0.2.1)
Sources (100% permissive, ZERO OpenCC):
  1. Unicode Consortium Unihan_Variants.txt (Unicode 18.0.0, Unicode License v3)
  2. huamei pure-Taiwan NAER COCT + TBCL 2026 corpus (tw_dict.tsv.gz, CC BY)
  3. zhuhuan pure-Simplified jieba + THUOCL 11-domain corpus (sc_dict.tsv.gz, MIT)
  4. Domain-tagged, audited cross_strait_vocab.tsv (12 professional domains, Apache-2.0)
"""
import gzip
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
UNIHAN = Path("/workspace/2026/12/20/cjk-lexicon/tmp/Unihan_Variants.txt")
VOCAB_TSV = BASE / "cross_strait_vocab.tsv"
TW_DICT = Path("/workspace/2026/12/20/huamei/repo/crates/huamei-core/assets/tw_dict.tsv.gz")
SC_DICT = Path("/workspace/2026/12/20/zhuhuan/repo/crates/zhuhuan-core/assets/sc_dict.tsv.gz")
OUT_HUAMEI = Path("/workspace/2026/12/20/huamei/repo/crates/huamei-core/assets")
OUT_ZHUHUAN = Path("/workspace/2026/12/20/zhuhuan/repo/crates/zhuhuan-core/assets")
RESULTS = Path("/workspace/2026/12/20/cjk-lexicon/results")

TW_VARIANTS = {
    "臺": "台", "裏": "裡", "爲": "為", "羣": "群", "峯": "峰",
    "衞": "衛", "啓": "啟", "温": "溫", "眞": "真", "敎": "教",
    "敍": "敘", "硏": "研", "滙": "匯", "着": "著", "衆": "眾",
    "麪": "麵", "綫": "線", "牀": "床", "効": "效", "汙": "污",
    "祕": "秘", "邨": "村", "録": "錄",
}

S2T_DEFAULT_OVERRIDES = {
    "发": "發", "后": "後", "干": "乾", "面": "面", "里": "裡",
    "台": "台", "松": "鬆", "历": "歷", "钟": "鐘", "复": "復",
    "系": "系", "制": "制", "准": "準", "云": "雲", "脏": "臟",
    "板": "板", "表": "表", "斗": "鬥", "划": "劃", "卷": "卷",
    "了": "了", "范": "範", "余": "餘", "体": "體", "数": "數",
    "据": "據", "网": "網", "内": "內", "只": "只", "着": "著",
    "为": "為", "于": "於", "与": "與", "么": "麼", "采": "採",
    "冲": "衝", "丑": "醜", "出": "出", "达": "達", "当": "當",
    "淀": "澱", "冬": "冬", "谷": "谷", "刮": "刮", "回": "回",
    "伙": "伙", "饥": "飢", "几": "幾", "家": "家", "姜": "薑",
    "借": "借", "尽": "盡", "据": "據", "克": "克", "困": "困",
    "累": "累", "帘": "簾", "粮": "糧", "灵": "靈", "罗": "羅",
    "蒙": "蒙", "弥": "彌", "辟": "闢", "仆": "僕", "扑": "撲",
    "千": "千", "秋": "秋", "曲": "曲", "舍": "捨", "沈": "沈",
    "升": "升", "术": "術", "苏": "蘇", "坛": "壇", "团": "團",
    "托": "托", "万": "萬", "向": "向", "须": "須", "旋": "旋",
    "药": "藥", "叶": "葉", "医": "醫", "艺": "藝", "游": "遊",
    "御": "御", "愿": "願", "岳": "岳", "占": "占", "征": "徵",
    "症": "症", "致": "致", "筑": "築", "注": "注", "转": "轉",
    "总": "總", "钻": "鑽", "录": "錄", "并": "並",
}

T2S_DEFAULT_OVERRIDES = {
    "後": "后", "發": "发", "髮": "发", "乾": "干", "幹": "干",
    "麵": "面", "裡": "里", "裏": "里", "臺": "台", "檯": "台",
    "颱": "台", "鬆": "松", "歷": "历", "曆": "历", "鐘": "钟",
    "鍾": "钟", "復": "复", "複": "复", "係": "系", "繫": "系",
    "製": "制", "準": "准", "雲": "云", "髒": "脏", "臟": "脏",
    "闆": "板", "錶": "表", "鬥": "斗", "劃": "划", "捲": "卷",
    "瞭": "了", "範": "范", "餘": "余", "著": "着", "於": "于",
    "與": "与", "為": "为", "爲": "为", "採": "采", "衝": "冲",
    "醜": "丑", "達": "达", "當": "当", "盡": "尽", "幾": "几",
    "薑": "姜", "簾": "帘", "糧": "粮", "靈": "灵", "羅": "罗",
    "彌": "弥", "闢": "辟", "僕": "仆", "撲": "扑", "捨": "舍",
    "術": "术", "蘇": "苏", "壇": "坛", "團": "团", "萬": "万",
    "須": "须", "藥": "药", "葉": "叶", "醫": "医", "藝": "艺",
    "遊": "游", "願": "愿", "徵": "征", "築": "筑", "轉": "转",
    "總": "总", "鑽": "钻",
}

def load_unihan():
    s2t = defaultdict(list)
    t2s = defaultdict(list)
    with UNIHAN.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cp, field, vals = line.strip().split("\t")
            src = chr(int(cp[2:], 16))
            if field in ("kTraditionalVariant", "kSimplifiedVariant"):
                for tok in vals.split():
                    t_ch = chr(int(tok.split("<")[0][2:], 16))
                    dst = s2t if field == "kTraditionalVariant" else t2s
                    if t_ch not in dst[src]:
                        dst[src].append(t_ch)
    return s2t, t2s

def load_corpus(gz_path):
    words = {}
    char_freq = defaultdict(int)
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                w, fr = parts[0], int(parts[1])
                if w and fr > 0:
                    words[w] = max(words.get(w, 0), fr)
                    for ch in w:
                        char_freq[ch] += fr
    return words, char_freq

def load_vocab_tsv(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        header = next(f).strip().split("\t")
        assert header == ["domain", "tw_term", "sc_term", "mode"], f"Bad header: {header}"
        for lineno, line in enumerate(f, start=2):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            assert len(parts) == 4, f"Line {lineno}: expected 4 columns, got {parts}"
            dom, tw, sc, mode = parts
            assert mode in ("both", "s2tw", "tw2s"), f"Line {lineno}: bad mode {mode}"
            rows.append((dom, tw, sc, mode))
    return rows

def main():
    s2t_all, t2s_all = load_unihan()
    tw_words, tw_cf = load_corpus(TW_DICT)
    sc_words, sc_cf = load_corpus(SC_DICT)
    vocab_rows = load_vocab_tsv(VOCAB_TSV)

    # 1. S2T char map
    s2t_char = {}
    for src, cands in s2t_all.items():
        if src in S2T_DEFAULT_OVERRIDES:
            dst = S2T_DEFAULT_OVERRIDES[src]
        elif len(cands) == 1:
            dst = cands[0]
        else:
            dst = max(cands, key=lambda c: (tw_cf.get(c, 0), 0 if c in TW_VARIANTS else 1))
        dst = TW_VARIANTS.get(dst, dst)
        if dst != src:
            s2t_char[src] = dst

    # 2. T2S char map
    t2s_char = {}
    for src, cands in t2s_all.items():
        if src in T2S_DEFAULT_OVERRIDES:
            dst = T2S_DEFAULT_OVERRIDES[src]
        elif len(cands) == 1:
            dst = cands[0]
        else:
            dst = max(cands, key=lambda c: sc_cf.get(c, 0))
        if dst != src:
            t2s_char[src] = dst

    for k, v in TW_VARIANTS.items():
        if k not in t2s_char:
            sc_v = t2s_char.get(v, v)
            if sc_v != k:
                t2s_char[k] = sc_v

    def map_chars(s, cmap):
        return "".join(cmap.get(c, c) for c in s)

    # 3. Corpus-verified S2T disambiguation phrases
    st_phrase_all = {}
    for tw_w, freq in tw_words.items():
        if len(tw_w) < 2 or len(tw_w) > 8:
            continue
        if not all("\u4e00" <= c <= "\u9fff" for c in tw_w):
            continue
        sc_w = map_chars(tw_w, t2s_char)
        prev = st_phrase_all.get(sc_w)
        if prev is None or freq > prev[0]:
            st_phrase_all[sc_w] = (freq, tw_w)

    st_phrase_best = {
        sc_w: (freq, tw_w)
        for sc_w, (freq, tw_w) in st_phrase_all.items()
        if map_chars(sc_w, s2t_char) != tw_w and freq >= 5
    }

    essential_st = {
        "头发": "頭髮", "理发": "理髮", "白发": "白髮", "假发": "假髮", "脱发": "脫髮",
        "皇后": "皇后", "太后": "太后", "天后": "天后", "王后": "王后",
        "干燥": "乾燥", "饼干": "餅乾", "干净": "乾淨", "干脆": "乾脆",
        "干部": "幹部", "骨干": "骨幹", "主干": "主幹", "才干": "才幹", "实干": "實幹",
        "干扰": "干擾", "干涉": "干涉", "干预": "干預", "若干": "若干", "相干": "相干",
        "面条": "麵條", "面包": "麵包", "面粉": "麵粉", "拉面": "拉麵", "方便面": "方便麵",
        "公里": "公里", "里程": "里程", "故里": "故里", "邻里": "鄰里",
        "台风": "颱風", "柜台": "櫃檯", "站台": "站檯", "讲台": "講台",
        "松树": "松樹", "松鼠": "松鼠", "青松": "青松",
        "日历": "日曆", "农历": "農曆", "公历": "公曆", "阴历": "陰曆", "阳历": "陽曆", "历法": "曆法",
        "钟情": "鍾情", "钟爱": "鍾愛",
        "复杂": "複雜", "复制": "複製", "复习": "複習", "复数": "複數", "复合": "複合",
        "联系": "聯繫", "维系": "維繫", "系鞋带": "繫鞋帶",
        "制造": "製造", "制品": "製品", "制作": "製作", "研制": "研製", "自制": "自製",
        "批准": "批准", "准许": "准許", "获准": "獲准", "核准": "核准",
        "人云亦云": "人云亦云", "不知所云": "不知所云",
        "肮脏": "骯髒", "脏话": "髒話", "弄脏": "弄髒",
        "老板": "老闆", "手表": "手錶", "怀表": "懷錶", "腕表": "腕錶",
        "北斗": "北斗", "漏斗": "漏斗", "烟斗": "菸斗", "泰斗": "泰斗",
        "划船": "划船", "划算": "划算", "划桨": "划槳", "计划": "計畫", "规划": "規劃",
        "胶卷": "膠捲", "龙卷风": "龍捲風", "席卷": "席捲", "卷发": "捲髮",
        "明了": "明瞭", "一目了然": "一目瞭然",
        "海内存知己": "海內存知己", "天涯若比邻": "天涯若比鄰",
        "合并": "合併", "并购": "併購", "吞并": "吞併", "兼并": "兼併", "归并": "歸併", "并吞": "併吞", "并连": "並連",
    }
    for k, v in essential_st.items():
        st_phrase_best[k] = (10**9, v)
    st_phrases = {k: v for k, (_, v) in st_phrase_best.items()}

    # 4. Corpus-verified T2S disambiguation phrases
    ts_phrase_all = {}
    for sc_w, freq in sc_words.items():
        if len(sc_w) < 2 or len(sc_w) > 8:
            continue
        if not all("\u4e00" <= c <= "\u9fff" for c in sc_w):
            continue
        tw_w = map_chars(sc_w, s2t_char)
        prev = ts_phrase_all.get(tw_w)
        if prev is None or freq > prev[0]:
            ts_phrase_all[tw_w] = (freq, sc_w)

    ts_phrases = {
        tw_w: sc_w
        for tw_w, (freq, sc_w) in ts_phrase_all.items()
        if map_chars(tw_w, t2s_char) != sc_w and freq >= 5
    }
    essential_ts = {
        "顯著": "显著", "顯著性": "显著性", "显著": "显著", "显著性": "显著性", "著名": "著名", "著作": "著作",
        "原著": "原著", "名著": "名著", "著稱": "著称", "專著": "专著",
        "巨著": "巨著", "編著": "编著", "譯著": "译著", "遺著": "遗著", "論著": "论著",
    }
    ts_phrases.update(essential_ts)

    def apply_phrase_then_char(text, phrases, cmap):
        out = []
        i, n = 0, len(text)
        max_l = max((len(k) for k in phrases), default=1)
        while i < n:
            matched = False
            for l in range(min(max_l, n - i), 1, -1):
                sub = text[i:i+l]
                if sub in phrases:
                    out.append(phrases[sub])
                    i += l
                    matched = True
                    break
            if not matched:
                out.append(cmap.get(text[i], text[i]))
                i += 1
        return "".join(out)

    # 5. Build & audit bidirectional regional tables from cross_strait_vocab.tsv
    tw_regional = {}
    tw2s_regional = {}
    conflicts = []
    domain_active = Counter()
    active_rows = []

    for dom, tw_term, sc_term, mode in vocab_rows:
        sc_in_trad = apply_phrase_then_char(sc_term, st_phrases, s2t_char)
        tw_in_simp = apply_phrase_then_char(tw_term, ts_phrases, t2s_char)
        added = False

        if mode in ("both", "s2tw") and sc_in_trad != tw_term:
            if sc_in_trad in tw_regional and tw_regional[sc_in_trad] != tw_term:
                conflicts.append(f"s2tw conflict: {sc_in_trad} -> {tw_regional[sc_in_trad]} vs {tw_term}")
            else:
                tw_regional[sc_in_trad] = tw_term
                added = True

        if mode in ("both", "tw2s") and tw_in_simp != sc_term:
            if tw_term in tw2s_regional and tw2s_regional[tw_term] != sc_term:
                conflicts.append(f"tw2s conflict: {tw_term} -> {tw2s_regional[tw_term]} vs {sc_term}")
            else:
                tw2s_regional[tw_term] = sc_term
                added = True

        if added:
            domain_active[dom] += 1
            active_rows.append((dom, tw_term, sc_term, mode))

    if conflicts:
        print("CONFLICTS DETECTED:")
        for c in conflicts:
            print("  ", c)
        raise SystemExit(1)

    def write_gz(path, items):
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
            for k, v in sorted(items.items()):
                f.write(f"{k}\t{v}\n")

    write_gz(OUT_HUAMEI / "s2t_chars.tsv.gz", s2t_char)
    write_gz(OUT_HUAMEI / "st_phrases.tsv.gz", st_phrases)
    write_gz(OUT_HUAMEI / "tw_phrases.tsv.gz", tw_regional)
    write_gz(OUT_HUAMEI / "tw_variants.tsv.gz", TW_VARIANTS)

    write_gz(OUT_ZHUHUAN / "t2s_chars.tsv.gz", t2s_char)
    write_gz(OUT_ZHUHUAN / "ts_phrases.tsv.gz", ts_phrases)
    write_gz(OUT_ZHUHUAN / "tw2s_phrases.tsv.gz", tw2s_regional)
    write_gz(OUT_ZHUHUAN / "tw2s_variants.tsv.gz", TW_VARIANTS)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "cross_strait_vocab.tsv").open("w", encoding="utf-8") as f:
        f.write("domain\ttw_term\tsc_term\tmode\n")
        for dom, tw_t, sc_t, m in active_rows:
            f.write(f"{dom}\t{tw_t}\t{sc_t}\t{m}\n")

    print("ZERO-OPENCC v0.2.1 TABLES GENERATED (0 CONFLICTS):")
    print(f"  huamei  s2t_chars={len(s2t_char)}, st_phrases={len(st_phrases)}, tw_regional={len(tw_regional)}, tw_variants={len(TW_VARIANTS)}")
    print(f"  zhuhuan t2s_chars={len(t2s_char)}, ts_phrases={len(ts_phrases)}, tw2s_regional={len(tw2s_regional)}, tw2s_variants={len(TW_VARIANTS)}")
    print(f"  active pure-lexical pairs: {len(active_rows)} across {len(domain_active)} domains:")
    for dom, cnt in sorted(domain_active.items()):
        print(f"    {dom:28s}: {cnt}")

if __name__ == "__main__":
    main()
