#!/usr/bin/env python3
"""交互式测试拼音纠错层（不需要麦克风/模型）。

用法:
    uv run --with pypinyin python test_correction.py
然后逐行输入「模拟 ASR 文本」，回车看纠正结果。
输入 q 退出。前面加 ~ 可开启模糊匹配（更激进，可能误纠）。
"""
import os
from pinyin_opth_corrector import PinyinOpthCorrector

GLOSSARY = os.path.join(os.path.dirname(__file__), "02-眼科日间手术专用术语库.md")


def main():
    c = PinyinOpthCorrector.from_glossary(GLOSSARY)
    print(f"\n拼音规则层 {len(c.term_set)} 条 | LLM 兜底层 {len(c.llm_term_set)} 条")
    print("输入模拟 ASR 文本（q 退出，行首加 ~ 开模糊匹配）：\n")
    while True:
        try:
            text = input("ASR> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("q", "quit", "exit"):
            break
        if not text:
            continue
        fuzzy = text.startswith("~")
        if fuzzy:
            text = text[1:].strip()
        result = c.correct(text, enable_fuzzy=fuzzy)
        if result != text:
            print(f"  ✅ 纠正: {result}")
        else:
            print("  · 未改动")
        # 顺带看看 LLM 兜底层会注入哪些相关术语
        rel = c.format_term_list_for_prompt(6, asr_text=text)
        print("  ─ LLM 层相关术语:")
        for line in rel.splitlines():
            print("   " + line.strip())
        print()


if __name__ == "__main__":
    main()
