#!/usr/bin/env python3
"""分章节语音转写（主诉 / 现病史 / 专科检查）。

每章独立：开始录音 → 说话 → 静音 N 秒自动转写 → 停止监听。
同一时刻仅一章占用麦克风；切换章节会自动停止上一章。

用法:
    conda activate sensevoice
    pip install -r requirements-asr.txt
    python realtime_listen.py
"""

from __future__ import annotations

import os

_LOCAL_HOSTS = "127.0.0.1,localhost,::1"
os.environ["NO_PROXY"] = _LOCAL_HOSTS
os.environ["no_proxy"] = _LOCAL_HOSTS
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_SSR_MODE", "False")

import queue
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import lru_cache

import gradio as gr
from gradio import skip, update
import numpy as np
import sounddevice as sd
import soundfile as sf

MODEL_DIR = os.path.join(
    os.path.dirname(__file__), "sensevoice_model/iic/SenseVoiceSmall"
)
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.1
MIN_SPEECH_SECONDS = 0.4
MAX_SEGMENT_SECONDS = 120

SECTIONS: dict[str, str] = {
    "chief": "主诉",
    "hpi": "现病史",
    "exam": "专科检查",
}


ASR_GENERATE_KWARGS = {
    "language": "zh",      # 中文口述；粤语可改 "yue"
    "use_itn": True,       # 开启标点与数字/日期规范化
    "cache": {},
}


@lru_cache(maxsize=1)
def load_model():
    from funasr import AutoModel

    device = "mps"
    print(f"Loading SenseVoice from {MODEL_DIR} (device={device})...")
    start = time.time()
    model = AutoModel(model=MODEL_DIR, device=device)
    print(f"Model ready in {time.time() - start:.1f}s")
    return model


def clean_sensevoice_text(raw: str) -> str:
    return re.sub(r"<\|[^|]+\|>", "", raw).strip()


def transcribe_audio(waveform: np.ndarray) -> str:
    waveform = waveform.astype(np.float32, copy=False)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, waveform, SAMPLE_RATE)
        result = load_model().generate(input=tmp_path, **ASR_GENERATE_KWARGS)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if isinstance(result, list):
        raw = result[0].get("text", "") if result else ""
    else:
        raw = result.get("text", "")
    return clean_sensevoice_text(raw)


@dataclass
class ListenerConfig:
    silence_seconds: float = 3.0
    energy_threshold: float = 0.008


@dataclass
class ListenerState:
    text: str = ""
    status: str = "未开始"
    is_listening: bool = False
    is_speaking: bool = False
    is_transcribing: bool = False
    last_error: str = ""


class SectionListener:
    """单章节：麦克风 + 静音分段 + 转写。"""

    def __init__(self, section_title: str) -> None:
        self.section_title = section_title
        self.config = ListenerConfig()
        self.state = ListenerState()
        self._lock = threading.Lock()
        self._segment_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._speech_chunks: list[np.ndarray] = []
        self._in_utterance = False
        self._last_voice_at = 0.0

    def _set_status(self, status: str) -> None:
        with self._lock:
            self.state.status = status

    def _append_text(self, piece: str) -> None:
        with self._lock:
            if self.state.text:
                self.state.text = f"{self.state.text}\n{piece}"
            else:
                self.state.text = piece

    def _chunk_rms(self, chunk: np.ndarray) -> float:
        if chunk.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))

    def _reset_utterance(self) -> None:
        self._speech_chunks = []
        self._in_utterance = False

    def _enqueue_segment(self) -> None:
        if not self._speech_chunks:
            self._reset_utterance()
            return
        segment = np.concatenate(self._speech_chunks)
        duration = len(segment) / SAMPLE_RATE
        self._reset_utterance()
        if duration < MIN_SPEECH_SECONDS:
            return
        if duration > MAX_SEGMENT_SECONDS:
            segment = segment[: int(MAX_SEGMENT_SECONDS * SAMPLE_RATE)]
        self._segment_queue.put(segment)

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            with self._lock:
                self.state.last_error = str(status)
        chunk = indata[:, 0].copy()
        rms = self._chunk_rms(chunk)
        now = time.time()
        with self._lock:
            threshold = self.config.energy_threshold
            silence_seconds = self.config.silence_seconds
            self.state.is_speaking = rms >= threshold
        if rms >= threshold:
            if not self._in_utterance:
                self._in_utterance = True
                self._set_status("正在说话…")
            self._speech_chunks.append(chunk)
            self._last_voice_at = now
            return
        if self._in_utterance:
            self._speech_chunks.append(chunk)
            if now - self._last_voice_at >= silence_seconds:
                self._set_status("检测到静音，转写中…")
                self._enqueue_segment()

    def _capture_loop(self) -> None:
        blocksize = int(SAMPLE_RATE * CHUNK_DURATION)
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                callback=self._audio_callback,
            ):
                while not self._stop_event.is_set():
                    time.sleep(0.05)
        except Exception as exc:
            with self._lock:
                self.state.last_error = str(exc)
                self.state.status = f"麦克风错误: {exc}"
                self.state.is_listening = False

    def _worker_loop(self) -> None:
        self._set_status("正在加载模型…")
        try:
            load_model()
        except Exception as exc:
            with self._lock:
                self.state.last_error = str(exc)
                self.state.status = f"模型加载失败: {exc}"
                self.state.is_listening = False
            self._stop_event.set()
            return
        self._set_status("监听中，请开始说话…")
        while not self._stop_event.is_set() or not self._segment_queue.empty():
            try:
                segment = self._segment_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if segment is None:
                break
            with self._lock:
                self.state.is_transcribing = True
                self.state.status = "模型转写中…"
            try:
                text = transcribe_audio(segment)
                if text:
                    self._append_text(text)
                    self._set_status("转写完成，继续监听…")
                else:
                    self._set_status("未识别到有效文字，继续监听…")
            except Exception as exc:
                with self._lock:
                    self.state.last_error = str(exc)
                    self.state.status = f"转写失败: {exc}"
            finally:
                with self._lock:
                    self.state.is_transcribing = False

    def start(self, silence_seconds: float, energy_threshold: float) -> None:
        if self.state.is_listening:
            return
        self.config.silence_seconds = float(silence_seconds)
        self.config.energy_threshold = float(energy_threshold)
        self._stop_event.clear()
        self._reset_utterance()
        with self._lock:
            self.state.is_listening = True
            self.state.last_error = ""
            self.state.status = "正在启动…"
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name=f"worker-{self.section_title}"
        )
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name=f"mic-{self.section_title}"
        )
        self._worker_thread.start()
        self._capture_thread.start()

    def stop(self) -> None:
        if not self.state.is_listening:
            return
        if self._in_utterance and self._speech_chunks:
            self._enqueue_segment()
        self._stop_event.set()
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2)
        self._segment_queue.put(None)
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=30)
        with self._lock:
            self.state.is_listening = False
            self.state.is_speaking = False
            self.state.status = "已停止"
        self._capture_thread = None
        self._worker_thread = None

    def clear_text(self) -> None:
        with self._lock:
            self.state.text = ""
            self.state.status = "未开始"

    def snapshot(self) -> tuple[str, str]:
        with self._lock:
            speaking = "是" if self.state.is_speaking else "否"
            transcribing = "转写中" if self.state.is_transcribing else "空闲"
            err = f" | 错误: {self.state.last_error}" if self.state.last_error else ""
            status = (
                f"**{self.section_title}** — {self.state.status} | "
                f"监听: {'进行中' if self.state.is_listening else '未开始'} | "
                f"说话: {speaking} | 转写: {transcribing}{err}"
            )
            return self.state.text, status


class SectionManager:
    """管理多章节，保证同时只有一章在录音。"""

    def __init__(self) -> None:
        self.listeners: dict[str, SectionListener] = {
            key: SectionListener(title) for key, title in SECTIONS.items()
        }
        self.active_key: str | None = None
        self._lock = threading.Lock()

    def start(self, key: str, silence: float, energy: float) -> None:
        with self._lock:
            if self.active_key and self.active_key != key:
                self.listeners[self.active_key].stop()
            self.listeners[key].start(silence, energy)
            self.active_key = key

    def stop(self, key: str) -> None:
        with self._lock:
            self.listeners[key].stop()
            if self.active_key == key:
                self.active_key = None

    def clear(self, key: str) -> None:
        self.listeners[key].clear_text()

    def global_status(self) -> str:
        if self.active_key:
            title = SECTIONS[self.active_key]
            return f"**当前录音章节：** {title}（其他章节请先停止后再录，或点击新章节会自动切换）"
        return "**当前录音章节：** 无（请选择一章开始录音）"

    def is_any_listening(self) -> bool:
        return self.active_key is not None and self.listeners[self.active_key].state.is_listening


MANAGER = SectionManager()

BTN_CSS = """
/* ── 页面宽度（比 A4 略宽，便于录入） ── */
.gradio-container {
    max-width: 280mm !important;
    margin: 0 auto !important;
    padding: 12px 16px 32px !important;
    background: #f5f6f8 !important;
}
.gradio-container .main,
.gradio-container .wrap,
.gradio-container .contain {
    max-width: 280mm !important;
    margin: 0 auto !important;
}
.a4-page {
    max-width: 280mm !important;
    width: 100% !important;
    margin: 0 auto !important;
}

/* ── 章节大卡片（灰底） ── */
.section-box {
    background: #e4e7ec !important;
    border: 1px solid #c9ced6 !important;
    border-radius: 16px !important;
    padding: 0 !important;
    margin-bottom: 22px !important;
    overflow: hidden !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.07) !important;
}
.section-header {
    background: #d5dae2 !important;
    border-bottom: 1px solid #c9ced6 !important;
    padding: 14px 18px 12px !important;
    margin: 0 !important;
}
.section-header p,
.section-header .markdown,
.section-header h1,
.section-header h2,
.section-header h3 {
    margin: 0 !important;
    font-size: 1.2rem !important;
    font-weight: 700 !important;
    color: #1e293b !important;
    letter-spacing: 0.02em;
}
.section-inner {
    padding: 14px 18px 18px !important;
    background: #e4e7ec !important;
}
.section-inner .gr-textbox,
.section-inner .gr-textbox textarea,
.section-inner textarea {
    background: #ffffff !important;
    border-radius: 10px !important;
    border-color: #cbd5e1 !important;
}
.section-inner .gr-textbox label {
    font-weight: 600 !important;
    color: #334155 !important;
}
.section-status {
    margin: 6px 0 10px !important;
    font-size: 0.85rem !important;
    color: #475569 !important;
}

/* ── 按钮行：紧凑宽度，禁止 Gradio 列均分拉宽 ── */
.section-actions,
.section-actions.gradio-row,
div.section-actions {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 8px !important;
    width: 100% !important;
}
.section-actions > div,
.section-actions > .column,
.section-actions > [class*="column"],
.section-actions .block,
.section-actions .form,
.section-actions .wrap,
.section-actions .gr-button,
.section-actions [class*="button"] {
    flex: 0 0 auto !important;
    flex-grow: 0 !important;
    flex-shrink: 0 !important;
    width: fit-content !important;
    min-width: 0 !important;
    max-width: fit-content !important;
    margin: 0 !important;
}

/* ── 通用按钮：窄 padding，宽度随文字 ── */
.section-actions button,
.section-actions .gr-button > button,
.section-actions .gr-button button {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: fit-content !important;
    min-width: unset !important;
    max-width: fit-content !important;
    height: auto !important;
    border-radius: 10px !important;
    padding: 7px 14px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    line-height: 1.3 !important;
    white-space: nowrap !important;
    letter-spacing: 0;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06) !important;
    transition: background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease, transform 0.12s ease !important;
}
.section-actions button:active:not(:disabled) {
    transform: scale(0.98);
}

/* 开始录音 — 蓝色 */
.listen-btn-on button {
    background: #2563eb !important;
    background-color: #2563eb !important;
    background-image: none !important;
    color: #fff !important;
    border: 1px solid #1d4ed8 !important;
}
.listen-btn-on button:hover:not(:disabled) {
    background: #1d4ed8 !important;
    border-color: #1e40af !important;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.28) !important;
}

/* 停止监听 — 深蓝 */
.listen-btn-stop-on button {
    background: #1d4ed8 !important;
    background-color: #1d4ed8 !important;
    background-image: none !important;
    color: #fff !important;
    border: 1px solid #1e40af !important;
}
.listen-btn-stop-on button:hover:not(:disabled) {
    background: #1e40af !important;
    border-color: #1e3a8a !important;
    box-shadow: 0 2px 8px rgba(29, 78, 216, 0.32) !important;
}

/* 禁用 / 录音中灰色 */
.listen-btn-off button {
    background: #e5e7eb !important;
    background-color: #e5e7eb !important;
    background-image: none !important;
    color: #9ca3af !important;
    border: 1px solid #d1d5db !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
    opacity: 1 !important;
}
.listen-btn-off button:hover,
.listen-btn-off button:active,
.listen-btn-off button:focus {
    background: #e5e7eb !important;
    border-color: #d1d5db !important;
    box-shadow: none !important;
    transform: none !important;
}

/* 清空本章 — 描边浅色 */
.listen-btn-clear button {
    background: #fff !important;
    background-color: #fff !important;
    background-image: none !important;
    color: #64748b !important;
    border: 1px solid #cbd5e1 !important;
}
.listen-btn-clear button:hover:not(:disabled) {
    background: #f8fafc !important;
    color: #475569 !important;
    border-color: #94a3b8 !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08) !important;
}
"""


def _btn_listening() -> tuple[dict, dict]:
    return (
        update(interactive=False, value="录音中…", elem_classes=["listen-btn-off"]),
        update(interactive=True, value="停止监听", elem_classes=["listen-btn-stop-on"]),
    )


def _btn_idle() -> tuple[dict, dict]:
    return (
        update(interactive=True, value="开始录音", elem_classes=["listen-btn-on"]),
        update(interactive=False, value="停止监听", elem_classes=["listen-btn-off"]),
    )


def _section_btn_states(key: str) -> tuple[dict, dict]:
    listener = MANAGER.listeners[key]
    if MANAGER.active_key == key and listener.state.is_listening:
        return _btn_listening()
    return _btn_idle()


def _pack_section(key: str) -> tuple[str, str, dict, dict]:
    text, status = MANAGER.listeners[key].snapshot()
    start_u, stop_u = _section_btn_states(key)
    return text, status, start_u, stop_u


def _pack_all_sections() -> tuple:
    parts = []
    for key in SECTIONS:
        parts.extend(_pack_section(key))
    parts.append(MANAGER.global_status())
    return tuple(parts)


def on_start_section(key: str, silence: float, energy: float):
    MANAGER.start(key, silence, energy)
    return (*_pack_all_sections(), update(active=True))


def on_stop_section(key: str):
    MANAGER.stop(key)
    timer_active = update(active=True) if MANAGER.is_any_listening() else update(active=False)
    return (*_pack_all_sections(), timer_active)


def on_clear_section(key: str):
    MANAGER.clear(key)
    return _pack_section(key)


def poll_all_sections():
    if not MANAGER.is_any_listening():
        return (skip(),) * 14
    return (*_pack_all_sections(), skip())


def build_section_block(key: str, title: str, placeholder: str):
    """返回 (start_btn, stop_btn, clear_btn, status_md, text_out)。"""
    with gr.Group(elem_classes=["section-box"]):
        with gr.Group(elem_classes=["section-header"]):
            gr.Markdown(f"## {title}")
        with gr.Group(elem_classes=["section-inner"]):
            with gr.Row(variant="compact", elem_classes=["section-actions"]):
                start_btn = gr.Button(
                    "开始录音",
                    variant="primary",
                    size="sm",
                    scale=0,
                    elem_classes=["listen-btn-on"],
                )
                stop_btn = gr.Button(
                    "停止监听",
                    size="sm",
                    scale=0,
                    interactive=False,
                    elem_classes=["listen-btn-off"],
                )
                clear_btn = gr.Button(
                    "清空本章",
                    size="sm",
                    scale=0,
                    elem_classes=["listen-btn-clear"],
                )
            status_md = gr.Markdown(f"**{title}** — 未开始", elem_classes=["section-status"])
            text_out = gr.Textbox(
                label=title,
                lines=6,
                placeholder=placeholder,
            )
    return start_btn, stop_btn, clear_btn, status_md, text_out


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="audioEmr 分章节转写") as demo:
        with gr.Column(elem_classes=["a4-page"]):
            gr.Markdown(
                """
                ## 眼科入出院记录 — 分章节语音转写

                按 **主诉 → 现病史 → 专科检查** 分开录音，每章写入独立文本框。  
                **说完一段后静音 3 秒** 自动转写；点 **停止监听** 结束本章录音。
                """
            )

            with gr.Row():
                silence_slider = gr.Slider(1, 8, value=3, step=0.5, label="静音多少秒后转写")
                energy_slider = gr.Slider(
                    0.001, 0.05, value=0.008, step=0.001, label="音量阈值"
                )

            global_md = gr.Markdown(MANAGER.global_status())

            chief_start, chief_stop, chief_clear, chief_status, chief_text = build_section_block(
                "chief",
                "主诉",
                "例：右眼渐进性视物模糊2年。",
            )
            hpi_start, hpi_stop, hpi_clear, hpi_status, hpi_text = build_section_block(
                "hpi",
                "现病史",
                "例：约2年前无明显诱因下自觉右眼视物模糊，呈渐进性加重…",
            )
            exam_start, exam_stop, exam_clear, exam_status, exam_text = build_section_block(
                "exam",
                "专科检查",
                "例：视力 OD 0.06，眼压 15mmHg，晶状体混浊…",
            )

            gr.Markdown("*请允许 Terminal / PyCharm 使用麦克风。*")

            poll_timer = gr.Timer(2, active=False)

            all_section_outputs = [
                chief_text, chief_status, chief_start, chief_stop,
                hpi_text, hpi_status, hpi_start, hpi_stop,
                exam_text, exam_status, exam_start, exam_stop,
                global_md,
            ]

            def wire_section(key: str, start_btn, stop_btn, clear_btn):
                start_btn.click(
                    on_start_section,
                    inputs=[gr.State(key), silence_slider, energy_slider],
                    outputs=[*all_section_outputs, poll_timer],
                )
                stop_btn.click(
                    on_stop_section,
                    inputs=[gr.State(key)],
                    outputs=[*all_section_outputs, poll_timer],
                )
                clear_btn.click(
                    on_clear_section,
                    inputs=[gr.State(key)],
                    outputs=[chief_text, chief_status, chief_start, chief_stop]
                    if key == "chief"
                    else [hpi_text, hpi_status, hpi_start, hpi_stop]
                    if key == "hpi"
                    else [exam_text, exam_status, exam_start, exam_stop],
                )

            wire_section("chief", chief_start, chief_stop, chief_clear)
            wire_section("hpi", hpi_start, hpi_stop, hpi_clear)
            wire_section("exam", exam_start, exam_stop, exam_clear)

            poll_timer.tick(poll_all_sections, outputs=[*all_section_outputs, poll_timer])

    return demo


_PROXY_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "all_proxy",
    "SOCKS_PROXY", "SOCKS5_PROXY", "socks_proxy", "socks5_proxy",
)


def launch_demo(demo: gr.Blocks, port: int = 7863) -> None:
    saved = {k: os.environ.pop(k) for k in _PROXY_KEYS if k in os.environ}
    try:
        demo.queue(default_concurrency_limit=1)
        demo.launch(
            server_name="127.0.0.1",
            server_port=port,
            show_error=True,
            ssr_mode=False,
            css=BTN_CSS,
        )
    finally:
        os.environ.update(saved)


if __name__ == "__main__":
    if not os.path.isdir(MODEL_DIR):
        raise SystemExit(
            f"模型目录不存在: {MODEL_DIR}\n请先运行: python download_sensevoice.py"
        )
    demo = build_ui()
    launch_demo(demo, port=7863)
