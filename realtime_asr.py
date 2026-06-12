#!/usr/bin/env python3
"""麦克风语音实时转文字（基于本地 SenseVoice）。

用法:
    conda activate sensevoice
    pip install gradio soundfile
    python realtime_asr.py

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


@lru_cache(maxsize=1)
def load_model():
    from funasr import AutoModel

    device = "mps"  # Apple Silicon 用 MPS；若报错可改成 "cpu"
    print(f"Loading SenseVoice from {MODEL_DIR} (device={device})...")
    start = time.time()
    model = AutoModel(model=MODEL_DIR, device=device)
    print(f"Model ready in {time.time() - start:.1f}s")
    return model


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
        result = model.generate(
            input=tmp_path,
            language="zh",
            use_itn=True,
            cache={},
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if isinstance(result, list):
        raw = result[0].get("text", "") if result else ""
    else:
        raw = result.get("text", "")

    raw_text = _clean_sensevoice_text(raw)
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
    if not os.path.isdir(MODEL_DIR):
        raise SystemExit(
            f"模型目录不存在: {MODEL_DIR}\n请先运行: python download_sensevoice.py"
        )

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
