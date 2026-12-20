#!/usr/bin/env python3
"""
Zero-OpenCC Chinese Variant & Cross-Strait Regional Lexicon Generator
Sources (100% permissive, ZERO OpenCC):
  1. Unicode Consortium Unihan_Variants.txt (Unicode 18.0.0, Unicode License v3)
  2. huamei pure-Taiwan NAER COCT + TBCL 2026 corpus (tw_dict.tsv.gz, CC BY)
  3. zhuhuan pure-Simplified jieba + THUOCL 11-domain corpus (sc_dict.tsv.gz, MIT)
  4. Curated, audited, domain-tagged cross-strait vocabulary (original, Apache-2.0)
"""
import gzip
from collections import defaultdict
from pathlib import Path

UNIHAN = Path("/workspace/2026/12/20/cjk-lexicon/tmp/Unihan_Variants.txt")
TW_DICT = Path("/workspace/2026/12/20/huamei/repo/crates/huamei-core/assets/tw_dict.tsv.gz")
SC_DICT = Path("/workspace/2026/12/20/zhuhuan/repo/crates/zhuhuan-core/assets/sc_dict.tsv.gz")
OUT_HUAMEI = Path("/workspace/2026/12/20/huamei/repo/crates/huamei-core/assets")
OUT_ZHUHUAN = Path("/workspace/2026/12/20/zhuhuan/repo/crates/zhuhuan-core/assets")
RESULTS = Path("/workspace/2026/12/20/cjk-lexicon/results")

# Taiwan standard variant folding (official MOE/NAER everyday forms)
TW_VARIANTS = {
    "臺": "台", "裏": "裡", "爲": "為", "羣": "群", "峯": "峰",
    "衞": "衛", "啓": "啟", "温": "溫", "眞": "真", "敎": "教",
    "敍": "敘", "硏": "研", "滙": "匯", "着": "著", "衆": "眾",
    "麪": "麵", "綫": "線", "牀": "床", "効": "效", "汙": "污",
    "祕": "秘", "邨": "村",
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

# Explicit high-frequency default overrides for 1-to-many S2T characters where
# corpus single-char frequency could otherwise be skewed by non-standard forms.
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
    "伙": "夥", "几": "幾", "家": "家", "姜": "薑", "借": "借",
    "尽": "盡", "据": "據", "克": "克", "困": "困", "累": "累",
    "蒙": "蒙", "弥": "彌", "朴": "朴", "千": "千", "秋": "秋",
    "曲": "曲", "舍": "捨", "升": "升", "术": "術", "苏": "蘇",
    "坛": "壇", "团": "團", "系": "系", "咸": "鹹", "向": "向",
    "须": "須", "旋": "旋", "游": "遊", "御": "禦", "愿": "願",
    "赞": "讚", "折": "折", "征": "徵", "症": "症", "致": "致",
    "周": "周", "朱": "朱", "筑": "築", "注": "注", "转": "轉",
    "庄": "莊", "别": "別", "并": "並", "才": "才", "厂": "廠",
    "丰": "豐", "广": "廣", "汇": "匯", "机": "機", "极": "極",
    "计": "計", "记": "記", "际": "際", "价": "價", "见": "見",
    "将": "將", "进": "進", "举": "舉", "开": "開", "类": "類",
    "连": "連", "两": "兩", "临": "臨", "龙": "龍", "乱": "亂",
    "马": "馬", "买": "買", "卖": "賣", "门": "門", "难": "難",
    "农": "農", "齐": "齊", "气": "氣", "迁": "遷", "签": "簽",
    "亲": "親", "轻": "輕", "区": "區", "权": "權", "确": "確",
    "让": "讓", "认": "認", "杀": "殺", "审": "審", "胜": "勝",
    "师": "師", "实": "實", "识": "識", "适": "適", "势": "勢",
    "兽": "獸", "书": "書", "属": "屬", "双": "雙", "说": "說",
    "岁": "歲", "损": "損", "态": "態", "条": "條", "听": "聽",
    "头": "頭", "图": "圖", "万": "萬", "卫": "衛", "稳": "穩",
    "务": "務", "无": "無", "习": "習", "戏": "戲", "虾": "蝦",
    "吓": "嚇", "乡": "鄉", "响": "響", "协": "協", "写": "寫",
    "兴": "興", "选": "選", "学": "學", "压": "壓", "亚": "亞",
    "严": "嚴", "验": "驗", "养": "養", "样": "樣", "尧": "堯",
    "药": "藥", "爷": "爺", "业": "業", "叶": "葉", "页": "頁",
    "医": "醫", "义": "義", "艺": "藝", "忆": "憶", "议": "議",
    "异": "異", "译": "譯", "阴": "陰", "银": "銀", "饮": "飲",
    "隐": "隱", "应": "應", "营": "營", "拥": "擁", "佣": "傭",
    "优": "優", "邮": "郵", "犹": "猶", "鱼": "魚", "渔": "漁",
    "娱": "娛", "语": "語", "狱": "獄", "预": "預", "渊": "淵",
    "园": "園", "员": "員", "圆": "圓", "缘": "緣", "远": "遠",
    "约": "約", "跃": "躍", "运": "運", "杂": "雜", "灾": "災",
    "载": "載", "暂": "暫", "责": "責", "贼": "賊", "赠": "贈",
    "扎": "扎", "闸": "閘", "战": "戰", "张": "張", "涨": "漲",
    "帐": "帳", "账": "賬", "赵": "趙", "这": "這", "针": "針",
    "镇": "鎮", "阵": "陣", "争": "爭", "证": "證", "郑": "鄭",
    "织": "織", "职": "職", "执": "執", "纸": "紙", "质": "質",
    "终": "終", "种": "種", "众": "眾", "重": "重", "昼": "晝",
    "猪": "豬", "诸": "諸", "主": "主", "专": "專", "砖": "磚",
    "赚": "賺", "装": "裝", "状": "狀", "壮": "壯", "追": "追",
    "资": "資", "踪": "蹤", "总": "總", "纵": "縱", "组": "組",
    "钻": "鑽",
}

T2S_DEFAULT_OVERRIDES = {
    "臺": "台", "檯": "台", "颱": "台", "裏": "里", "裡": "里",
    "爲": "为", "為": "为", "發": "发", "髮": "发", "後": "后",
    "乾": "干", "幹": "干", "麵": "面", "鬆": "松", "歷": "历",
    "曆": "历", "鐘": "钟", "鍾": "钟", "復": "复", "複": "复",
    "覆": "覆", "係": "系", "繫": "系", "製": "制", "準": "准",
    "雲": "云", "臟": "脏", "髒": "脏", "闆": "板", "錶": "表",
    "鬥": "斗", "劃": "划", "捲": "卷", "瞭": "了", "範": "范",
    "餘": "余", "體": "体", "數": "数", "據": "据", "網": "网",
    "內": "内", "隻": "只", "祗": "只", "著": "着", "於": "于",
    "與": "与", "麼": "么", "採": "采", "衝": "冲", "醜": "丑",
    "夥": "伙", "幾": "几", "薑": "姜", "盡": "尽", "儘": "尽",
    "彌": "弥", "捨": "舍", "術": "术", "蘇": "苏", "壇": "坛",
    "團": "团", "鹹": "咸", "須": "须", "鬚": "须", "遊": "游",
    "禦": "御", "願": "愿", "讚": "赞", "徵": "征", "築": "筑",
    "轉": "转", "莊": "庄", "並": "并", "併": "并", "廠": "厂",
    "豐": "丰", "廣": "广", "匯": "汇", "彙": "汇", "鄰": "邻",
}

# Curated, audited, zero-OpenCC bidirectional Cross-Strait Regional Vocabulary
# Format: (tw_term, sc_term, mode) where mode in {"both", "s2tw", "tw2s"}
# NOTE: Every rule is applied ONLY at DAG-segmented word boundaries!
CROSS_STRAIT_VOCAB = [
    # --- Computing, Software, Databases, AI, Cloud ---
    ("記憶體", "内存", "both"),
    ("記憶體洩漏", "内存泄漏", "both"),
    ("記憶體模組", "内存条", "both"),
    ("資料庫", "数据库", "both"),
    ("關聯式資料庫", "关系型数据库", "both"),
    ("資料表", "数据表", "both"),
    ("資料結構", "数据结构", "both"),
    ("資料中心", "数据中心", "both"),
    ("軟體", "软件", "both"),
    ("硬體", "硬件", "both"),
    ("韌體", "固件", "both"),
    ("惡意軟體", "恶意软件", "both"),
    ("中介軟體", "中间件", "both"),
    ("伺服器", "服务器", "both"),
    ("伺服器端", "服务端", "both"),
    ("雲端伺服器", "云服务器", "both"),
    ("用戶端", "客户端", "both"),
    ("網路", "网络", "both"),
    ("網域名稱", "域名", "both"),
    ("資訊", "信息", "both"),
    ("資訊安全", "信息安全", "both"),
    ("人工智慧", "人工智能", "both"),
    ("演算法", "算法", "both"),
    ("作業系統", "操作系统", "both"),
    ("檔案系統", "文件系统", "both"),
    ("資料夾", "文件夹", "both"),
    ("設定檔", "配置文件", "both"),
    ("映像檔", "镜像", "both"),
    ("壓縮檔", "压缩包", "both"),
    ("安裝套件", "安装包", "both"),
    ("套件", "软件包", "both"),
    ("擴充套件", "扩展", "tw2s"),
    ("外掛", "插件", "both"),
    ("瀏覽器", "浏览器", "both"),
    ("搜尋引擎", "搜索引擎", "both"),
    ("超連結", "超链接", "both"),
    ("連結", "链接", "both"),
    ("介面", "界面", "both"),
    ("預設", "默认", "both"),
    ("快取", "缓存", "both"),
    ("執行緒", "线程", "both"),
    ("行程", "进程", "s2tw"),
    ("非同步", "异步", "both"),
    ("平行查詢", "并行查询", "both"),
    ("併發", "并发", "both"),
    ("分散式", "分布式", "both"),
    ("叢集", "集群", "both"),
    ("負載平衡", "负载均衡", "both"),
    ("災難復原", "容灾", "both"),
    ("維運", "运维", "both"),
    ("效能", "性能", "both"),
    ("調校", "调优", "both"),
    ("計畫", "计划", "both"),
    ("儲存", "存储", "both"),
    ("相容性", "兼容性", "both"),
    ("壓力測試", "压测", "both"),
    ("灰階發布", "灰度发布", "both"),
    ("查詢最佳化", "查询优化", "both"),
    ("預存程序", "存储过程", "both"),
    ("觸發程序", "触发器", "both"),
    ("檢視表", "视图", "both"),
    ("欄位", "字段", "both"),
    ("程式碼", "代码", "both"),
    ("原始碼", "源代码", "both"),
    ("函式", "函数", "both"),
    ("陣列", "数组", "both"),
    ("物件導向", "面向对象", "both"),
    ("遞迴", "递归", "both"),
    ("除錯", "调试", "both"),
    ("封包", "数据包", "both"),
    ("雲端運算", "云计算", "both"),
    ("雲端硬碟", "网盘", "both"),
    ("線上", "在线", "both"),
    ("離線", "离线", "both"),
    ("部落格", "博客", "both"),
    ("影片", "视频", "both"),
    ("音訊", "音频", "both"),
    ("螢幕錄影", "录屏", "both"),
    ("貼文", "帖子", "both"),
    ("簡訊", "短信", "both"),
    ("試算表", "电子表格", "both"),
    ("簡報", "演示文稿", "both"),
    ("數位", "数字", "s2tw"),
    # --- Hardware, Peripherals, Telecom ---
    ("硬碟", "硬盘", "both"),
    ("固態硬碟", "固态硬盘", "both"),
    ("光碟", "光盘", "both"),
    ("隨身碟", "优盘", "both"),
    ("隨身碟", "U盘", "s2tw"),
    ("滑鼠", "鼠标", "both"),
    ("印表機", "打印机", "both"),
    ("雷射印表機", "激光打印机", "both"),
    ("掃描器", "扫描仪", "both"),
    ("螢幕", "屏幕", "both"),
    ("觸控螢幕", "触屏", "both"),
    ("顯示卡", "显卡", "both"),
    ("主機板", "主板", "both"),
    ("晶片", "芯片", "both"),
    ("寬頻", "宽带", "both"),
    ("頻寬", "带宽", "both"),
    ("駭客", "黑客", "both"),
    ("基地台", "基站", "both"),
    ("行動電源", "充电宝", "both"),
    ("行動電話", "移动电话", "both"),
    ("智慧型手機", "智能手机", "both"),
    ("筆記型電腦", "笔记本电脑", "both"),
    ("筆電", "笔记本电脑", "tw2s"),
    ("電腦", "计算机", "s2tw"),
    ("電腦", "微机", "s2tw"),
    ("列印", "打印", "both"),
    ("影印", "复印", "both"),
    # --- Science, Industry, Business, Law, Medical, Daily Life ---
    ("雷射", "激光", "both"),
    ("奈米", "纳米", "both"),
    ("矽谷", "硅谷", "both"),
    ("品質", "质量", "both"),
    ("專案", "项目", "both"),
    ("特休", "年假", "both"),
    ("資遣", "裁员", "both"),
    ("著作權", "版权", "both"),
    ("罰鍰", "罚款", "both"),
    ("勞基法", "劳动法", "both"),
    ("個資法", "个人信息保护法", "both"),
    ("健保", "医保", "both"),
    ("護理師", "护士", "both"),
    ("捷運", "地铁", "both"),
    ("公車", "公交车", "both"),
    ("計程車", "出租车", "both"),
    ("腳踏車", "自行车", "both"),
    ("機車", "摩托车", "both"),
    ("悠遊卡", "公交卡", "both"),
    ("超商", "便利店", "both"),
    ("便當", "盒饭", "both"),
    ("飯店", "酒店", "both"),
    ("泡麵", "方便面", "both"),
    ("鳳梨", "菠萝", "both"),
    ("馬鈴薯", "土豆", "both"),
    ("番茄", "西红柿", "both"),
    ("花椰菜", "西兰花", "both"),
    ("優格", "酸奶", "both"),
    ("紐西蘭", "新西兰", "both"),
    ("澳洲", "澳大利亚", "both"),
    ("義大利", "意大利", "both"),
    ("沙烏地阿拉伯", "沙特阿拉伯", "both"),
]

def main():
    s2t_all, t2s_all = load_unihan()
    tw_words, tw_cf = load_corpus(TW_DICT)
    sc_words, sc_cf = load_corpus(SC_DICT)

    # 1. Build 1-to-1 + corpus-chosen default S2T character map (for huamei)
    s2t_char = {}
    for src, cands in s2t_all.items():
        if src in S2T_DEFAULT_OVERRIDES:
            dst = S2T_DEFAULT_OVERRIDES[src]
        elif len(cands) == 1:
            dst = cands[0]
        else:
            # Pick highest frequency candidate in NAER Taiwan corpus
            dst = max(cands, key=lambda c: (tw_cf.get(c, 0), 0 if c in TW_VARIANTS else 1))
        dst = TW_VARIANTS.get(dst, dst)
        if dst != src:
            s2t_char[src] = dst

    # 2. Build 1-to-1 + corpus-chosen default T2S character map (for zhuhuan)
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

    # Ensure TW_VARIANTS map cleanly in t2s too
    for k, v in TW_VARIANTS.items():
        if k not in t2s_char:
            sc_v = t2s_char.get(v, v)
            if sc_v != k:
                t2s_char[k] = sc_v

    def map_chars(s, cmap):
        return "".join(cmap.get(c, c) for c in s)

    # 3. Auto-generate corpus-verified S2T disambiguation phrases from NAER tw_dict (ZERO OpenCC!)
    #    Keep highest-frequency Taiwan word for each simplified key when naive s2t_char gets it wrong.
    st_phrase_all = {}  # sc_word -> (freq, tw_word) including naive winners so rare typos never win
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

    # Add essential everyday disambiguations guaranteed in case corpus omits any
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
    }
    for k, v in essential_st.items():
        st_phrase_best[k] = (10**9, v)

    st_phrases = {k: v for k, (_, v) in st_phrase_best.items()}

    # 4. Auto-generate corpus-verified T2S disambiguation phrases from sc_dict (ZERO OpenCC!)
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

    ts_phrase_best = {
        tw_w: (freq, sc_w)
        for tw_w, (freq, sc_w) in ts_phrase_all.items()
        if map_chars(tw_w, t2s_char) != sc_w and freq >= 5
    }

    ts_phrases = {k: v for k, (_, v) in ts_phrase_best.items()}

    # 5. Build bidirectional regional tables (in Traditional for huamei s2tw, Traditional for zhuhuan tw2s)
    tw_regional = {}   # Mainland-in-Trad -> Taiwan-Trad (for huamei)
    tw2s_regional = {} # Taiwan-Trad -> Mainland-Simp (for zhuhuan)
    def s2t_like_runtime(text):
        # Exact mirror of huamei s2t_str (longest st_phrase match then s2t_char)
        out = []
        i, n = 0, len(text)
        max_l = max((len(k) for k in st_phrases), default=1)
        while i < n:
            matched = False
            for l in range(min(max_l, n - i), 1, -1):
                sub = text[i:i+l]
                if sub in st_phrases:
                    out.append(st_phrases[sub])
                    i += l
                    matched = True
                    break
            if not matched:
                out.append(s2t_char.get(text[i], text[i]))
                i += 1
        return "".join(out)

    for tw_term, sc_term, mode in CROSS_STRAIT_VOCAB:
        sc_in_trad = s2t_like_runtime(sc_term)
        if mode in ("both", "s2tw"):
            if sc_in_trad != tw_term:
                tw_regional[sc_in_trad] = tw_term
        if mode in ("both", "tw2s"):
            if tw_term != sc_term:
                tw2s_regional[tw_term] = sc_term

    # Write gzipped TSV assets directly into huamei and zhuhuan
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

    # Also save human-readable audit copy in results/
    with (RESULTS / "cross_strait_vocab.tsv").open("w", encoding="utf-8") as f:
        f.write("tw_term\tsc_term\tmode\n")
        for tw_t, sc_t, m in CROSS_STRAIT_VOCAB:
            f.write(f"{tw_t}\t{sc_t}\t{m}\n")

    print("ZERO-OPENCC TABLES GENERATED:")
    print(f"  huamei  s2t_chars={len(s2t_char)}, st_phrases={len(st_phrases)}, tw_regional={len(tw_regional)}, tw_variants={len(TW_VARIANTS)}")
    print(f"  zhuhuan t2s_chars={len(t2s_char)}, ts_phrases={len(ts_phrases)}, tw2s_regional={len(tw2s_regional)}, tw2s_variants={len(TW_VARIANTS)}")

if __name__ == "__main__":
    main()
