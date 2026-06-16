#!/usr/bin/env python3
"""麦克风语音实时转文字（本地 STT + 眼科拼音纠错）。

STT 后端可切换（默认 faster-whisper，用本机已下载模型，免再下载）:
    # 默认: faster-whisper-base
    uv run --with faster-whisper --with gradio --with soundfile \\
           --with sounddevice python realtime_asr.py

    # 切回 SenseVoice（需先下模型 + 装 funasr）
    ASR_BACKEND=sensevoice python realtime_asr.py

浏览器打开后:
    1. 点麦克风录音，说完点停止 → 自动转写并追加到文本框
    2. 可多次录音，文字会累积（方便分段口述主诉/现病史）
"""

from __future__ import annotations

import os

_LOCAL_HOSTS = "127.0.0.1,localhost,::1"
os.environ["NO_PROXY"] = _LOCAL_HOSTS
os.environ["no_proxy"] = _LOCAL_HOSTS
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_SSR_MODE", "False")

import re
import tempfile
import time
from functools import lru_cache

import gradio as gr
import numpy as np
import soundfile as sf

MODEL_DIR = os.path.join(
    os.path.dirname(__file__), "sensevoice_model/iic/SenseVoiceSmall"
)
SAMPLE_RATE = 16000

# STT 后端可切换：
#   faster-whisper（默认）→ 用本机已下载的 Systran/faster-whisper-base，CPU 即可
#   sensevoice            → 用本地 SenseVoiceSmall（需先下模型 + 装 funasr）
# 用环境变量覆盖：ASR_BACKEND=sensevoice python realtime_asr.py
ASR_BACKEND = os.environ.get("ASR_BACKEND", "faster-whisper").lower()
# faster-whisper 模型名（HF repo id，自动复用 ~/.cache/huggingface 缓存）
FASTER_WHISPER_MODEL = os.environ.get("FASTER_WHISPER_MODEL", "Systran/faster-whisper-base")

# Whisper initial_prompt：把输出偏置到「简体 + 眼科术语」，显著减少听岔。
DOMAIN_PROMPT = (
    "以下是简体中文的眼科日间手术病历口述，包含专业术语，例如："
    "白内障、超声乳化吸除术、人工晶状体、翼状胬肉、侵入角膜、飞蚊症、"
    "视网膜脱离、玻璃体切割术、黄斑前膜、内眦赘片、视物变形、视物模糊、"
    "眼胀痛、畏光流泪、年龄相关性黄斑变性、玻璃体腔注药。"
)


def _to_simplified(text: str) -> str:
    """繁体→简体（Whisper 中文常输出繁体，否则拼音纠错对不上）。
    zhconv 未安装时原样返回。"""
    if not text:
        return text
    try:
        import zhconv

        return zhconv.convert(text, "zh-cn")
    except Exception:
        return text


@lru_cache(maxsize=1)
def load_model():
    start = time.time()
    if ASR_BACKEND == "sensevoice":
        from funasr import AutoModel

        device = "mps"  # Apple Silicon 用 MPS；若报错可改成 "cpu"
        print(f"Loading SenseVoice from {MODEL_DIR} (device={device})...")
        model = AutoModel(model=MODEL_DIR, device=device)
    elif ASR_BACKEND == "faster-whisper":
        from faster_whisper import WhisperModel

        print(f"Loading faster-whisper: {FASTER_WHISPER_MODEL} (device=cpu, int8)...")
        model = WhisperModel(FASTER_WHISPER_MODEL, device="cpu", compute_type="int8")
    else:
        raise ValueError(f"未知 ASR_BACKEND: {ASR_BACKEND!r}（支持 faster-whisper / sensevoice）")
    print(f"Model ready in {time.time() - start:.1f}s")
    return model


def _asr_transcribe(model, wav_path: str) -> str:
    """按后端调用模型，返回原始转写文本。"""
    if ASR_BACKEND == "sensevoice":
        result = model.generate(input=wav_path, language="zh", use_itn=True, cache={})
        if isinstance(result, list):
            raw = result[0].get("text", "") if result else ""
        else:
            raw = result.get("text", "")
        return _to_simplified(_clean_sensevoice_text(raw))
    # faster-whisper：initial_prompt 偏置到简体 + 眼科术语
    segments, _info = model.transcribe(
        wav_path, language="zh", beam_size=5, initial_prompt=DOMAIN_PROMPT,
    )
    raw = "".join(seg.text for seg in segments).strip()
    return _to_simplified(raw)


@lru_cache(maxsize=1)
def load_corrector():
    """加载眼科 ASR 拼音纠错器（Layer 1，毫秒级）。"""
    from pinyin_opth_corrector import PinyinOpthCorrector

    glossary = os.path.join(os.path.dirname(__file__),
                            "02-眼科日间手术专用术语库.md")
    print("Loading PinyinOpthCorrector...")
    start = time.time()
    corrector = PinyinOpthCorrector.from_glossary(glossary)
    print(f"Corrector ready in {time.time() - start:.1f}s "
          f"({len(corrector.term_set)} terms)")
    return corrector


def _clean_sensevoice_text(raw: str) -> str:
    """去掉 SenseVoice 输出的标签，如 <|zh|><|NEUTRAL|><|Speech|>."""
    text = re.sub(r"<\|[^|]+\|>", "", raw)
    return text.strip()


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.dtype != np.float32:
        if np.issubdtype(audio.dtype, np.integer):
            audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
        else:
            audio = audio.astype(np.float32)
    return audio


def transcribe_chunk(audio, accumulated: str) -> tuple[str, str, str]:
    """Gradio Audio 回调: (sample_rate, ndarray) -> 原始文本, 纠错后文本, 累积文本。"""
    if audio is None:
        return accumulated, accumulated, accumulated

    sample_rate, waveform = audio
    if waveform is None or len(waveform) == 0:
        return accumulated, accumulated, accumulated

    waveform = _to_mono_float32(waveform)

    # SenseVoice 期望 16k；Gradio 通常是 44100/48000
    if sample_rate != SAMPLE_RATE:
        try:
            import torchaudio

            tensor = __import__("torch").from_numpy(waveform).unsqueeze(0)
            tensor = torchaudio.functional.resample(tensor, sample_rate, SAMPLE_RATE)
            waveform = tensor.squeeze(0).numpy()
        except Exception:
            # 简单线性重采样兜底
            duration = len(waveform) / sample_rate
            target_len = int(duration * SAMPLE_RATE)
            x_old = np.linspace(0, 1, num=len(waveform), endpoint=False)
            x_new = np.linspace(0, 1, num=target_len, endpoint=False)
            waveform = np.interp(x_new, x_old, waveform).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, waveform, SAMPLE_RATE)
        model = load_model()
        raw_text = _asr_transcribe(model, tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not raw_text:
        return accumulated, accumulated, accumulated

    # ── Layer 1 拼音纠错（只对新文本，不重复纠正历史累积）──
    corrector = load_corrector()
    corrected_text = corrector.correct(raw_text)

    # 累积纠错后的文本
    if accumulated:
        new_accumulated = f"{accumulated}\n{corrected_text}".strip()
    else:
        new_accumulated = corrected_text

    return raw_text, new_accumulated, new_accumulated


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="audioEmr 语音转写") as demo:
        gr.Markdown(
            """
            ## 眼科语音转写（SenseVoice + 拼音纠错 Layer 1）

            **用法：** 点击下方麦克风 → 说话 → 点停止。
            可多次录音，适合分段口述「主诉 / 现病史 / 既往史」。
            """
        )

        state = gr.State("")

        with gr.Row():
            audio_in = gr.Audio(
                sources=["microphone"],
                type="numpy",
                label="麦克风（录完点停止）",
            )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("**🔊 ASR 原始输出**")
                raw_out = gr.Textbox(
                    label="原始转写（SenseVoice）",
                    lines=8,
                    placeholder="SenseVoice 识别原文…",
                    interactive=False,
                )
            with gr.Column(scale=1):
                gr.Markdown("**✅ 拼音纠错后**")
                text_out = gr.Textbox(
                    label="纠错后文本（Layer 1）",
                    lines=8,
                    placeholder="录音结束后，纠错文字会出现在这里…",
                )

        with gr.Row():
            clear_btn = gr.Button("清空文本")
            copy_hint = gr.Markdown("*首次使用需在 macOS 系统设置中允许浏览器/终端访问麦克风*")

        audio_in.stop_recording(
            transcribe_chunk,
            inputs=[audio_in, state],
            outputs=[raw_out, text_out, state],
        )

        def clear_text():
            return "", "", ""

        clear_btn.click(clear_text, outputs=[raw_out, text_out, state])

        copy_hint.visible = True

    return demo


if __name__ == "__main__":
    if ASR_BACKEND == "sensevoice" and not os.path.isdir(MODEL_DIR):
        raise SystemExit(
            f"模型目录不存在: {MODEL_DIR}\n请先运行: python download_sensevoice.py"
        )
    print(f"[启动] ASR 后端 = {ASR_BACKEND}")

    demo = build_ui()
    saved = {
        k: os.environ.pop(k)
        for k in (
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
            "http_proxy", "https_proxy", "all_proxy",
        )
        if k in os.environ
    }
    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            show_error=True,
            ssr_mode=False,
        )
    finally:
        os.environ.update(saved)
