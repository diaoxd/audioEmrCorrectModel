#!/usr/bin/env python3
"""
眼科 ASR 双重纠错器

Layer 1 — 拼音索引（毫秒级，纯规则）：
  · 同音替换：拼音完全匹配 → 替换为标准汉字
  · 字符拆分纠正：多字→一字（如"支部"→"眦"）和一字→多字
  · 近音模糊匹配：声韵母混淆 → 纠偏

Layer 2 — LLM 术语提示（秒级，兜底）：
  · 将术语拼音表嵌入 prompt
  · 让 HuatuoGPT-72B 结合上下文做最终纠错
  · 处理拼音匹配不到的字符拆分和复杂上下文错误

用法：
    # 只做规则纠错（毫秒级）
    corrector = PinyinOpthCorrector.from_glossary("02-眼科日间手术专用术语库.md")
    corrected = corrector.correct("患者左眼内支部坠片生长8月，伴异物感")

    # 导出术语拼音表（给 LLM 用）
    corrector.export_term_pinyin_list("term_pinyin_list.json")

    # LLM 纠错（需要本地 llama-server 运行中）
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8080/v1", api_key="local")
    corrected = corrector.llm_correct(client, asr_text)
"""

import re
import json
import os
from typing import List, Dict, Tuple, Optional, Set
from pypinyin import pinyin, Style


class PinyinOpthCorrector:
    """眼科 ASR 拼音纠错器 + LLM 兜底"""

    # 新增教材术语进入「拼音规则层」所需的最小汉字数。
    # 拼音层做同音/近音替换，短词碰撞风险高 → 罕见短术语只进 LLM 层，
    # 避免把正常口语误纠成罕见术语（如「肌炎/脑炎/色弱」）。
    MIN_NEW_TERM_HAN = 3

    # ── 字符拆分映射（硬编码高频 1:多 和 多:1 映射）──────────────
    # 来源：眼科术语库 + 中文ASR已知拆分模式
    SPLIT_MAP = {
        # 一字被拆成多字（ASR 输出多了字）
        "眦": ["支部", "子部", "自不", "自部", "子不"],
        "赘": ["追生", "坠"],          # 前者拆字，后者同音
        "胬": ["努肉", "奴肉", "怒肉", "努又"],
        "翳": ["一已", "一以", "以只"],
        "霰": ["现立", "先见"],
        "睫": ["节毛", "杰毛"],
        "瞳": ["童孔"],
        "睑": ["检员", "俭言"],
        "巩": ["工共"],
        "嚢": ["嚷嚷", "让昂"],
        # 常见单字被拆
        "胀": ["张月", "涨"],
        "混": ["昏着", "混着"],
        "糊": ["胡图"],
        "痒": ["养不"],
        "磨": ["莫擦"],
    }

    # 多字被合并为一字（ASR 漏字）
    MERGE_MAP = {
        # ASR输出 → 正确（多字→一字，用于提示LLM）
        # 反向索引在 _build_reverse_split_index 中自动构建
    }

    # ── 智能单字混淆纠正（适用于通用词错误，不用穷举词组）────────
    # 思路：只记"哪个字容易被ASR搞错"，替换后能否生效取决于
    # 替换结果是否命中术语索引——用索引做自动验证，避免穷举与误伤
    #
    # 例如："扮"→"伴"是条规则
    #   "扮有异物感" → 替换为"伴" → "伴有"在索引 → ✅ 纠正
    #   "扮张三"    → 替换为"伴" → "伴张"不在索引 → ❌ 不纠
    SMART_CONFUSION = {
        # ASR错误字 → 正确字  (拼音关系)
        "扮": "伴",   # bàn → bàn  同音同调
        "勿": "无",   # wù  → wú   声调不同（极高频病历词）
        "又": "有",   # yòu → yǒu  声调不同
    }

    # ── 少数字组混淆（两个字符都错了 / 声母都不同，无法用单字规则覆盖）─
    # 这些仍是穷举，但数量极少（< 10 条），维护成本可控
    FIXED_CONFUSION = {
        "初乳": "初如",        # rǔ→rú，但"乳"本身是合法字，无法单字替换
        "庆及": "侵及",        # qìng→qīn，声母韵母都不同
        "碎片": "赘片",        # suì→zhuì
        "莫糊": "模糊",        # mò→mó
        "朝生乳化": "超声乳化", # cháo→chāo
    }

    # ── 近音混淆表（方言/口音特征：声韵母替换规则）──────────────
    PHONETIC_NEAR = {
        # 翘舌→平舌（南方口音）
        ("zh", "z"): 0.85, ("ch", "c"): 0.85, ("sh", "s"): 0.85,
        ("z", "zh"): 0.85, ("c", "ch"): 0.85, ("s", "sh"): 0.85,
        # 前后鼻音
        ("en", "eng"): 0.80, ("eng", "en"): 0.80,
        ("in", "ing"): 0.80, ("ing", "in"): 0.80,
        ("an", "ang"): 0.80, ("ang", "an"): 0.80,
        # n/l
        ("n", "l"): 0.80, ("l", "n"): 0.80,
        # r/l
        ("r", "l"): 0.75,
        # h/f
        ("h", "f"): 0.70, ("f", "h"): 0.70,
    }

    def __init__(self):
        self.pinyin_index: Dict[tuple, List[str]] = {}
        self.term_pinyin: Dict[str, tuple] = {}
        self.max_pinyin_len: int = 0
        # 拼音规则层术语集（口语术语 + 长度安全的教材术语）
        self.term_set: Set[str] = set()
        # LLM 兜底层术语集（拼音层 ∪ 全部教材术语，按需注入 prompt）
        self.llm_term_set: Set[str] = set()
        # 术语 → 类别（来自教材提取，仅用于 LLM prompt 标注）
        self.term_meta: Dict[str, str] = {}
        # 字符拆分 反向索引: "支部" → [("眦", "内眦")]
        self.reverse_split: Dict[str, List[Tuple[str, str]]] = {}

    # ================================================================
    # 构建
    # ================================================================

    @classmethod
    def from_glossary(cls, glossary_path: str,
                      extracted_json: Optional[str] = None) -> "PinyinOpthCorrector":
        """从口语术语库（markdown）构建纠错器。

        若同目录存在 ophth_terms_extracted.json（眼科教材提取术语），
        会自动作为第二数据源融合进来；也可用 extracted_json 显式指定。
        传 extracted_json="" 可关闭自动加载。
        """
        corrector = cls()
        corrector._load_from_file(glossary_path)

        base_dir = os.path.dirname(os.path.abspath(glossary_path))

        # 并入既有 term_pinyin_list.json 里的口语 curation（含模板/范例提取的
        # 术语片段），确保重生成是纯增量、不丢已有口语词。
        seed = os.path.join(base_dir, "term_pinyin_list.json")
        if os.path.exists(seed):
            corrector._seed_from_pinyin_list(seed)

        if extracted_json is None:
            sibling = os.path.join(base_dir, "ophth_terms_extracted.json")
            extracted_json = sibling if os.path.exists(sibling) else ""
        if extracted_json and os.path.exists(extracted_json):
            corrector._load_from_json(extracted_json)

        corrector._build_index()
        return corrector

    def _seed_from_pinyin_list(self, path: str):
        """把既有导出的术语拼音表当作口语种子并入（两层都进）。"""
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return
        added = 0
        for entry in data:
            term = (entry.get("term") or "").strip()
            if len(term) < 2 or not re.search(r"[一-鿿]", term):
                continue
            if term not in self.term_set:
                self.term_set.add(term)
                added += 1
            self.llm_term_set.add(term)
        print(f"[拼音纠错器] 既有术语表种子: {os.path.basename(path)} → +{added}")

    def _load_from_json(self, path: str):
        """融合教材提取术语（带 category）。

        分层接入：
          · 全部（含 ≥1 汉字的）术语 → LLM 兜底层（term_meta 记类别）
          · 仅 ≥MIN_NEW_TERM_HAN 个汉字的术语 → 拼音规则层（防误纠）
        纯英文缩写（0 汉字，如 AC/A）无法拼音纠错，跳过。
        """
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        added_llm = 0
        added_pinyin = 0
        skipped_abbr = 0
        for entry in data:
            term = (entry.get("term") or "").strip()
            if not term:
                continue
            han = len(re.findall(r"[一-鿿]", term))
            if han < 1:
                skipped_abbr += 1
                continue
            category = (entry.get("category") or "").strip()
            if term not in self.llm_term_set:
                added_llm += 1
            self.llm_term_set.add(term)
            self.term_meta.setdefault(term, category)
            # 拼音层只收长度安全的术语
            if han >= self.MIN_NEW_TERM_HAN and term not in self.term_set:
                self.term_set.add(term)
                added_pinyin += 1

        print(f"[拼音纠错器] 教材术语融合: {os.path.basename(path)} "
              f"→ LLM层 +{added_llm}, 拼音层 +{added_pinyin} "
              f"(跳过纯缩写 {skipped_abbr})")

    def _load_from_file(self, path: str):
        with open(path) as f:
            text = f.read()

        self.term_set = set()
        for line in text.split("\n"):
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if len(cells) < 2:
                continue
            col0, col1 = cells[0], cells[1] if len(cells) > 1 else ""
            if any(k in col0 + col1 for k in
                   ["口语音频", "标准化", "分级", "缩写", "----"]):
                continue
            for cell in cells[:2]:
                if cell and len(cell) >= 2:
                    for term in re.split(r'[/,，、]', cell):
                        term = term.strip()
                        if len(term) >= 2 and re.search(r'[一-鿿]', term):
                            self.term_set.add(term)

        # 补充标准术语
        extra = self._extra_terms()
        for t in extra:
            self.term_set.add(t)

        self._clean_terms()
        # 口语术语同时进入 LLM 兜底层
        self.llm_term_set |= self.term_set
        print(f"[拼音纠错器] 术语库加载: {len(self.term_set)} 个标准术语")

    def _extra_terms(self) -> List[str]:
        return [
            # === 解剖（含高频纠错片段）===
            "内眦", "外眦", "睑缘", "睑板", "巩膜", "角膜", "结膜", "虹膜",
            "睫状体", "脉络膜", "视网膜", "黄斑", "视盘", "晶状体", "玻璃体",
            "前房", "后房", "房角", "泪阜", "泪小点", "泪囊", "视神经", "眼外肌",
            "瞳孔", "内眦部", "外眦部",
            # === 症状 ===
            "视物模糊", "视力下降", "眼前黑影", "眼胀", "眼痛", "畏光", "流泪",
            "异物感", "干涩", "视物变形", "飞蚊症", "闪光感", "视野缺损",
            "中心暗点", "复视", "虹视", "眩光", "视物变色", "夜盲", "视疲劳",
            "结膜充血", "分泌物增多", "内眦赘片", "眼干涩", "溢泪",
            "渐进性视力下降", "突发性视力下降", "视物朦胧",
            # === 合成词片段（高频ASR纠错目标）===
            "赘片",       # "坠片"→"赘片" 同音
            "翼状",       # "义状"→"翼状" 近音
            "胬肉",       # "努肉"→"胬肉" 同音+拆分
            "胀痛",       # "涨痛"→"胀痛" 同音
            "超声乳化",   # "朝生乳化"→"超声乳化" 近音
            "注药",       # "注要"→"注药" 同音
            "术眼",       # "数眼"→"术眼" 同音
            "摘除",       # "摘出"→"摘除" 近音
            "置入",       # "植入"→"置入"（两者都对，但模板用"置入"）
            "诱因",       # "有因"→"诱因" 同音
            "病程",       # "并存"→"病程" 近音
            # === 诊断 ===
            "翼状胬肉", "年龄相关性白内障", "糖尿病性白内障", "先天性白内障",
            "外伤性白内障", "并发性白内障", "年龄相关性黄斑变性", "糖尿病性黄斑水肿",
            "视网膜脱离", "玻璃体混浊", "葡萄膜炎", "角膜炎", "结膜炎",
            "青光眼", "视网膜静脉阻塞", "息肉状脉络膜血管病变",
            "病理性近视性脉络膜新生血管", "复发性翼状胬肉", "假性翼状胬肉",
            "睑板腺囊肿", "麦粒肿", "霰粒肿", "睑裂斑", "角膜白斑",
            "原发性高血压", "2型糖尿病", "冠心病", "高脂血症", "屈光不正", "干眼症",
            # === 手术 ===
            "白内障超声乳化吸除", "人工晶体置入术", "玻璃体腔药物注射术",
            "翼状胬肉切除", "自体结膜瓣移植术", "羊膜移植术",
            "小梁切除术", "玻璃体切割", "硅油填充",
            # === 检查 ===
            "裸眼视力", "矫正视力", "小孔视力", "裂隙灯检查", "眼底检查",
            "光学相干断层扫描", "视野", "杯盘比", "眼压", "角膜内皮计数",
            # === 药物 ===
            "左氧氟沙星", "妥布霉素", "普拉洛芬", "双氯芬酸钠",
            "雷珠单抗", "康柏西普", "阿柏西普",
            "妥布霉素地塞米松", "复方托吡卡胺",
            # === 其他 ===
            "表面麻醉", "心电监护", "日间手术",
            "眼内炎", "高眼压", "低眼压", "前房积血", "玻璃体积血",
            "后发障", "人工晶体", "囊袋", "悬韧带", "角膜水肿",

            # ================================================================
            # === 通用病历书写词汇（防 ASR 同音替换）===
            # 策略：只用双字及以上组合，绝不用单字（避免误伤面太大）
            #
            # 这类错误与眼科术语错误本质不同：
            #   "卫光→畏光" = 专业术语错误（索引能精准命中）
            #   "扮→伴"    = 通用词错误（"伴"字太常见，单字匹配会误杀）
            #   解决：用双字/三字组合，在语境中定位
            # ================================================================

            # ── 「伴」字组合（防"扮"→"伴"、"半"→"伴"）──
            # 病历中"伴"后跟症状，固定搭配很多
            "伴有", "伴眼", "伴视", "伴头", "伴恶",
            "伴异物感", "伴视力下降", "伴眼红", "伴眼痛",
            "伴头痛", "伴恶心", "伴呕吐", "伴畏光",
            "伴流泪", "伴分泌物", "伴发",

            # ── 「无」字组合（防"勿"→"无"、"物"→"无"）──
            "无畏光", "无眼痛", "无眼红", "无头痛",
            "无恶心", "无呕吐", "无特殊", "无异常",
            "无明显", "无外伤", "无发热",
            "无明显诱因", "无视力下降",

            # ── 「初」字组合（防"出"→"初"）──
            "初如",        # "初如米粒大小" → 防"初乳"、"出如"
            "初起",        # "初起时" → 防"出起"
            "初发",        # "初发时" → 防"出发"

            # ── 病历高频动词/连词 ──
            "主诉", "否认", "既往", "收入", "拟行",
            "给予", "就诊于", "发病以来", "检查见",
            "查体见", "裂隙灯下见", "眼底见",
            "自行缓解", "略有减轻", "较前好转",
            "较前加重", "较前", "无明显变化",

            # ── 病历高频时间/程度词 ──
            "偶有", "略有", "日渐", "进行性", "突发",
            "近日", "近月", "近周", "近天", "近数月",
            "月余", "周余", "日渐加重",

            # ── 病历高频诊断/治疗用语 ──
            "视力", "眼压", "眼部", "术眼", "术眼无",
            "眼红", "眼痛", "畏光", "流泪",
            "于我院", "于外院", "今来我院",
            "为求进一步", "收入日间病区",
            "发病以来精神食欲", "二便正常",

            # ── 「有」字组合（防"又"→"有"）──
            "有异物感", "有飞蚊症", "有眼红", "有眼痛",
            "有视物变形", "有视力下降",

            # ── 「示」字组合（防"是"→"示"、"事"→"示"）──
            "检查示", "提示", "OCT示", "眼底示",

            # ── 高频同音混淆对（确保索引覆盖）──
            "肿胀",        # 防"种涨"→"肿胀"
            "充血",        # 防"冲血"→"充血"
            "水肿",        # 防"水种"→"水肿"
            "混浊",        # 防"混着"→"混浊"
            "新生血管",    # 防"心声血管"
            "矫正视力",    # 防"校正视力"（同音，两者都对但统一）
            "裸眼视力",
            "视野缺损",    # 防"视野却损"
            "视物变形",    # 防"事物变形"
            "中心暗点",    # 防"中心按点"
            "前方",        # 防"钱房"（前房）
            "植入",        # 防"值入"
        ]

    def _clean_terms(self):
        # 垃圾词黑名单（非医学术语，不应出现在索引中）
        JUNK_PATTERNS = [
            r'^\d+级$', r'^\d+级\s*\(', r'^[A-Z][+-]?\d', r'^T[n+-]',
            r'^(轻度|中度|重度|极重度)$', r'^(正常|升高|降低)$',
            r'^[一二三四五六七八九十]$', r'^(右眼|左眼|双眼)$',
            r'^\d+$', r'^\d+[\.\d]*mm', r'^\d+[\.\d]*mmHg',
            r'^(是|否|无|有)$',
        ]
        cleaned = set()
        for t in self.term_set:
            t = t.strip()
            if len(t) < 2:
                continue
            if not re.search(r'[一-鿿]', t):
                continue
            if re.match(r'^[\d\-/.A-Za-z\s()（）]+$', t):
                continue
            skip = False
            for pat in JUNK_PATTERNS:
                if re.match(pat, t):
                    skip = True
                    break
            if skip:
                continue
            cleaned.add(t)
        self.term_set = cleaned

    def _build_index(self):
        # 拼音索引
        for term in self.term_set:
            py = self._get_pinyin_sequence(term)
            if py is None or len(py) == 0:
                continue
            key = tuple(py)
            self.term_pinyin[term] = key
            self.pinyin_index.setdefault(key, []).append(term)
            self.max_pinyin_len = max(self.max_pinyin_len, len(key))

        # 按长度排序（长词优先匹配）
        self._sorted_keys = sorted(
            self.pinyin_index.keys(), key=len, reverse=True
        )

        # 构建字符拆分反向索引
        for char, split_variants in self.SPLIT_MAP.items():
            for variant in split_variants:
                self.reverse_split.setdefault(variant, []).append((char, ""))

        # 从术语中提取更多拆分映射
        for term in self.term_set:
            for i, ch in enumerate(term):
                if ch in self.SPLIT_MAP:
                    # 构建拆分版术语：用拆分序列替换目标字符
                    for variant in self.SPLIT_MAP[ch]:
                        wrong_term = term[:i] + variant + term[i + 1:]
                        self.reverse_split.setdefault(
                            wrong_term, []
                        ).append((term, ch + "→" + variant))

        print(f"[拼音纠错器] 拼音索引: {len(self.pinyin_index)} 个独特拼音序列")
        print(f"[拼音纠错器] 字符拆分反向索引: {len(self.reverse_split)} 条")

    # ================================================================
    # 拼音工具
    # ================================================================

    def _get_pinyin_sequence(self, text: str) -> Optional[List[str]]:
        try:
            return [p[0] if p and p[0] else "" for p in pinyin(text, style=Style.TONE3)]
        except Exception:
            return None

    @staticmethod
    def _pinyin_strip_tone(py: str) -> str:
        return "".join(ch for ch in py if ch.isascii())

    @staticmethod
    def _pinyin_initial(py: str) -> str:
        """提取声母"""
        initials = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t",
                     "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s"]
        for init in sorted(initials, key=len, reverse=True):
            if py.startswith(init):
                return init
        return ""

    @staticmethod
    def _pinyin_final(py: str) -> str:
        """提取韵母（含声调）"""
        init = PinyinOpthCorrector._pinyin_initial(py)
        return py[len(init):]

    # ================================================================
    # Layer 1: 拼音规则纠错
    # ================================================================

    def correct(self, text: str, enable_fuzzy: bool = False) -> str:
        if not text or len(text) < 2:
            return text

        chars = list(text)
        full_pinyin = self._get_pinyin_sequence(text)
        if not full_pinyin:
            return text

        corrections = []

        # ── Pass 0: 固定字组混淆（< 10 条穷举，非穷举不可的）──
        sorted_fixed = sorted(self.FIXED_CONFUSION.keys(), key=len, reverse=True)
        for key in sorted_fixed:
            start = 0
            while True:
                pos = text.find(key, start)
                if pos == -1:
                    break
                corrected = self.FIXED_CONFUSION[key]
                corrections.append((pos, pos + len(key), key, corrected, "固定混淆"))
                start = pos + 1

        # ── Pass 0.5: 智能单字混淆（术语索引验证，不用穷举词组）──
        # 扫描文本中的混淆字符，替换后用术语索引验证是否合理
        for i, ch in enumerate(chars):
            if ch not in self.SMART_CONFUSION:
                continue
            correct_char = self.SMART_CONFUSION[ch]

            # 向前看 1-5 个字符，形成 2-6 字候选词
            for w in range(2, min(7, len(chars) - i + 1)):
                fragment = "".join(chars[i:i + w])
                candidate = correct_char + fragment[1:]  # 只替换第一个字

                # 验证：候选词必须在术语索引中
                cand_py = self._get_pinyin_sequence(candidate)
                if cand_py and tuple(cand_py) in self.pinyin_index:
                    corrections.append((i, i + w, fragment, candidate, "智能混淆"))
                    break  # 找到最短匹配即停止（避免过度替换）

        # ── Pass 1: 字符拆分纠正（多字→一字）──
        for i in range(len(chars)):
            for variant_len in range(3, 1, -1):
                if i + variant_len > len(chars):
                    continue
                fragment = "".join(chars[i:i + variant_len])
                if fragment in self.reverse_split:
                    candidates = self.reverse_split[fragment]
                    target_char = candidates[0][0]
                    corrections.append((i, i + variant_len, fragment, target_char,
                                        f"拆分"))
                    break

        # ── Pass 2: 同音替换（拼音完全匹配）──
        for i in range(len(chars)):
            max_w = min(self.max_pinyin_len, len(chars) - i)
            for w in range(max_w, 1, -1):
                j = i + w
                sub_py = tuple(full_pinyin[i:j])
                if sub_py in self.pinyin_index:
                    original = "".join(chars[i:j])
                    candidates = self.pinyin_index[sub_py]
                    if original not in candidates:
                        best = self._pick_best(original, candidates)
                        corrections.append((i, j, original, best, "同音"))
                    break

        # ── Pass 3: 近音模糊匹配（仅 enable_fuzzy=True 时启用）──
        if enable_fuzzy:
            for i in range(len(chars)):
                max_w = min(6, len(chars) - i)
                for w in range(max_w, 2, -1):
                    j = i + w
                    sub_py = tuple(full_pinyin[i:j])
                    matched = self._fuzzy_pinyin_match(sub_py)
                    if matched:
                        original = "".join(chars[i:j])
                        best = self._pick_best(original, matched)
                        corrections.append((i, j, original, best, "近音"))
                        break

        # ── 去重叠：优先保留跨度大、起始靠右的纠正 ──
        # 去重 + 从右往左应用，避免偏移问题
        # Step 1: 按 span 降序，同 span 按 start 降序
        corrections.sort(key=lambda x: (x[1] - x[0], x[0]), reverse=True)

        kept = []
        used_positions = set()
        for start, end, orig, corrected, method in corrections:
            if orig == corrected:
                continue
            if any(p in used_positions for p in range(start, end)):
                continue
            kept.append((start, end, orig, corrected, method))
            for p in range(start, end):
                used_positions.add(p)

        # Step 2: 从右往左应用（按 start 降序，避免位置偏移）
        kept.sort(key=lambda x: x[0], reverse=True)

        result = list(chars)
        for start, end, orig, corrected, method in kept:
            result[start:end] = list(corrected)
            print(f"  🔧 [{method}] [{start}:{end}] 「{orig}」→「{corrected}」")

        return "".join(result)

    def _fuzzy_pinyin_match(self, target_py: tuple) -> List[str]:
        """
        近音匹配：对 target_py 中的每个音节，
        尝试声韵母混淆规则变换，在索引中查找
        """
        candidates = set()
        for term_py, terms in self.pinyin_index.items():
            if len(term_py) != len(target_py):
                continue
            score = self._pinyin_similarity(target_py, term_py)
            if score >= 0.75:
                candidates.update(terms)
        return list(candidates)

    def _pinyin_similarity(self, py_a: tuple, py_b: tuple) -> float:
        if len(py_a) != len(py_b):
            return 0.0
        scores = []
        for a, b in zip(py_a, py_b):
            if a == b:
                scores.append(1.0)
            else:
                init_a, init_b = self._pinyin_initial(a), self._pinyin_initial(b)
                final_a, final_b = self._pinyin_final(a), self._pinyin_final(b)
                # 声母和韵母分别比较
                init_sim = self.PHONETIC_NEAR.get((init_a, init_b),
                                                  1.0 if init_a == init_b else 0.3)
                final_sim = self.PHONETIC_NEAR.get((final_a, final_b),
                                                   1.0 if final_a == final_b else 0.5)
                scores.append(min(init_sim, final_sim))
        return sum(scores) / len(scores) if scores else 0.0

    def _pick_best(self, original: str, candidates: List[str]) -> str:
        if len(candidates) == 1:
            return candidates[0]
        scored = []
        for cand in candidates:
            d = abs(len(original) - len(cand))
            for ca, cb in zip(original, cand):
                if ca != cb:
                    d += 1
            scored.append((d, cand))
        scored.sort()
        return scored[0][1]

    # ================================================================
    # 术语拼音表导出（给 LLM 用）
    # ================================================================

    def export_term_pinyin_list(self, output_path: str = None) -> List[Dict]:
        """导出术语拼音表，可直接嵌入 LLM prompt"""
        term_list = []
        for term, py_tuple in sorted(self.term_pinyin.items()):
            py_clean = " ".join(self._pinyin_strip_tone(p) for p in py_tuple)
            py_tone = " ".join(py_tuple)
            term_list.append({
                "term": term,
                "pinyin": py_clean,
                "pinyin_tone": py_tone,
                "length": len(term),
            })

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(term_list, f, ensure_ascii=False, indent=2)
            print(f"[导出] 术语拼音表 → {output_path} ({len(term_list)} 条)")

        return term_list

    def _term_pinyin_clean(self, term: str) -> str:
        py = self._get_pinyin_sequence(term)
        if not py:
            return ""
        return " ".join(self._pinyin_strip_tone(p) for p in py)

    def _select_relevant_terms(self, asr_text: str, terms: List[str],
                               max_terms: int) -> List[str]:
        """按与 ASR 文本的汉字重叠度挑选最相关术语。

        LLM 层有上千条术语，无法整表塞进 prompt。这里按输入文本里出现的
        汉字筛出最相关的子集，让全量词表「按需可达」而非被截断。
        """
        chars = set(asr_text)
        scored = []
        for t in terms:
            overlap = sum(1 for c in set(t) if c in chars)
            if overlap:
                scored.append((overlap, len(t), t))
        # 重叠多的优先，其次长词优先（更具体、误纠风险低）
        scored.sort(key=lambda x: (-x[0], -x[1]))
        relevant = [t for _, _, t in scored[:max_terms]]
        return relevant if relevant else terms[:max_terms]

    def format_term_list_for_prompt(self, max_terms: int = 200,
                                    asr_text: Optional[str] = None) -> str:
        """格式化为 LLM prompt 可用的术语参考表（含类别标注）。

        传入 asr_text 时按相关性挑选术语，否则取前 max_terms 条。
        """
        terms = sorted(self.llm_term_set) if self.llm_term_set \
            else sorted(self.term_pinyin.keys())
        if asr_text:
            terms = self._select_relevant_terms(asr_text, terms, max_terms)
        else:
            terms = terms[:max_terms]
        lines = []
        for t in terms:
            py = self._term_pinyin_clean(t)
            cat = self.term_meta.get(t, "")
            tag = f" [{cat}]" if cat else ""
            lines.append(f"  {t} (拼音: {py}){tag}")
        return "\n".join(lines)

    # ================================================================
    # Layer 2: LLM 纠错（用术语拼音表做 prompt）
    # ================================================================

    LLM_CORRECT_PROMPT = """你是眼科ASR（语音识别）文本纠错专家。请根据「眼科术语拼音参考表」纠正ASR识别错误。

【纠错规则】
1. ASR输出的拼音大概率正确，但汉字可能选错了
2. 参考术语表中的拼音，在ASR文本中找：拼音相同/相近但汉字不对的地方
3. 常见ASR错误模式：
   - 同音替换：「涨痛」→「胀痛」、「坠片」→「赘片」、「飞蚊症」→「非蚊症」
   - 字符拆分：「支部」→「眦」、「努肉」→「胬」
   - 近音混淆：「超生乳化」→「超声乳化」
4. 利用眼科上下文判断：如果文本在描述眼部症状/手术，优先选眼科术语
5. 不要改动语法结构、标点、非术语的普通用词
6. 不确定的地方保持原样
7. 只输出纠正后的文本，不要任何解释

【眼科术语拼音参考表】（仅列出最相关的术语）
{term_list}

【ASR原始文本】
{asr_text}

【纠正后文本】"""

    def llm_correct(self, client, asr_text: str,
                    temperature: float = 0.1, max_terms: int = 150) -> str:
        """
        用 LLM（本地 HuatuoGPT-72B）做上下文纠错

        client: openai.OpenAI(base_url="http://localhost:8080/v1", api_key="local")
        """
        term_list = self.format_term_list_for_prompt(max_terms, asr_text=asr_text)
        prompt = self.LLM_CORRECT_PROMPT.format(
            term_list=term_list,
            asr_text=asr_text,
        )
        resp = client.chat.completions.create(
            model="local-model",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=min(len(asr_text) * 4, 2048),
        )
        return resp.choices[0].message.content.strip()


# ================================================================
# 测试
# ================================================================
if __name__ == "__main__":
    import os

    glossary_path = os.path.join(
        os.path.dirname(__file__),
        "02-眼科日间手术专用术语库.md",
    )

    print("=" * 60)
    print("构建拼音纠错器...")
    print("=" * 60)
    corrector = PinyinOpthCorrector.from_glossary(glossary_path)

    print(f"\n分层术语统计：拼音规则层 {len(corrector.term_set)} 条 | "
          f"LLM 兜底层 {len(corrector.llm_term_set)} 条")

    # 导出拼音规则层术语表（term_pinyin_list.json = 拼音层）
    term_list = corrector.export_term_pinyin_list("term_pinyin_list.json")

    print("\n" + "=" * 60)
    print("Layer 1 测试：拼音规则纠错")
    print("=" * 60)

    tests = [
        "患者左眼内支部坠片生长8月，伴异物感",
        "患者双眼非蚊症半年，右眼为重",
        "右眼白内障朝生乳化，视力下降1年",
        "眼睛涨痛伴头痛，恶心",
        "左眼内自部坠片生长8月",
        "患者右眼视物莫糊，有飞蚊症",
        "眼睛干涩有异物赶",
        "左眼内眦部赘片生长六月伴异物感",  # 正确的不应被修改
        "患者右眼义状努肉，看见东西变形",
        "患者一般情况良好，无特殊不适",
    ]

    for test in tests:
        result = corrector.correct(test)
        if result != test:
            print(f"  ❌ 「{test}」")
            print(f"  ✅ 「{result}」")
        else:
            print(f"  ✓  「{test}」(未修改)")
        print()

    # 术语表样本
    print("=" * 60)
    print("术语拼音表样本（前 15 条，给 LLM 用）")
    print("=" * 60)
    for t in term_list[:15]:
        print(f"  {t['term']:20s} → {t['pinyin']:30s}  {t['pinyin_tone']}")
    print(f"  ... 共 {len(term_list)} 条")

    # LLM prompt 预览
    print("\n" + "=" * 60)
    print("LLM Prompt 预览（术语参考表部分，截取前 20 条）")
    print("=" * 60)
    print(corrector.format_term_list_for_prompt(20))
