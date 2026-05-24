"""
视频字幕一站式生成脚本
Step 1: 用 faster-whisper 转写视频音频，生成原文字幕
Step 2: 用本地 Ollama 模型翻译为目标语言

输出: 与视频同目录，生成两个文件
    <视频名>.<原语言>.srt   (转写原文)
    <视频名>.<目标语言>.srt (翻译结果)

依赖:
    pip install faster-whisper requests

需要 ffmpeg (用于从视频提取音频):
    winget install Gyan.FFmpeg

需要本地运行 Ollama 服务:
    ollama serve
    ollama pull huihui_ai/qwen2.5-abliterate:3b

用法:
    python video_to_subtitle.py video.mp4
    python video_to_subtitle.py video.mp4 -l ja -t 中文
    python video_to_subtitle.py video.mp4 --skip-translate
    python video_to_subtitle.py existing.srt --skip-transcribe -t 中文
"""

import argparse
import re
import sys
import time
import requests
from pathlib import Path


# ============================================================
# 公共: SRT 解析与构建
# ============================================================

def format_timestamp(seconds: float) -> str:
    """将秒数转换为 SRT 时间戳格式 HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def parse_srt(content: str) -> list[dict]:
    """解析 SRT 文件内容，返回字幕条目列表。"""
    entries = []
    blocks = re.split(r"\n\s*\n", content.strip())

    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        entries.append({
            "index": lines[0].strip(),
            "timestamp": lines[1].strip(),
            "text": "\n".join(lines[2:]).strip(),
        })
    return entries


def build_srt(entries: list[dict]) -> str:
    """将字幕条目列表组装为 SRT 格式字符串。"""
    blocks = []
    for entry in entries:
        blocks.append(f"{entry['index']}\n{entry['timestamp']}\n{entry['text']}")
    return "\n\n".join(blocks) + "\n"


def write_srt_from_segments(segments: list[dict], output_path: str):
    """将转写 segments 写入 SRT 文件。"""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = format_timestamp(seg["start"])
            end = format_timestamp(seg["end"])
            text = seg["text"].strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")


# ============================================================
# Step 1: 转写
# ============================================================

def transcribe_video(
    input_path: str,
    output_path: str,
    model_size: str,
    language: str | None,
    device: str,
    compute_type: str,
) -> str:
    """使用 faster-whisper 将音视频转写为 SRT。返回检测到的语言代码。"""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("错误: 请先安装 faster-whisper: pip install faster-whisper")
        sys.exit(1)

    input_file = Path(input_path)
    if not input_file.exists():
        print(f"错误: 文件不存在 - {input_path}")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"  Step 1: 转写音频 -> {Path(output_path).name}")
    print(f"{'=' * 60}")
    print(f"加载 Whisper 模型: {model_size} (device={device}, compute_type={compute_type})")
    print("首次使用会自动下载模型，请稍候...")

    load_start = time.time()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    print(f"模型加载完成 ({time.time() - load_start:.1f}s)")
    print("-" * 60)

    transcribe_start = time.time()
    segments_iter, info = model.transcribe(
        str(input_file),
        language=language if language else None,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        initial_prompt="以下是普通话简体中文的句子。" if language == "zh" else None,
    )

    print(f"语言: {info.language} (置信度 {info.language_probability:.2f})")
    print(f"音频总长: {info.duration:.1f}s ({info.duration / 60:.1f} 分钟)")
    print("-" * 60)

    segments = []
    for seg in segments_iter:
        segments.append({"start": seg.start, "end": seg.end, "text": seg.text})

        elapsed = time.time() - transcribe_start
        speed = seg.end / elapsed if elapsed > 0 else 0
        remaining = (info.duration - seg.end) / speed if speed > 0 else 0
        print(
            f"[{format_timestamp(seg.start)}->{format_timestamp(seg.end)}] "
            f"{seg.end / info.duration * 100:.1f}% | "
            f"{speed:.1f}x | 剩余 {remaining / 60:.1f}min | "
            f"{seg.text.strip()[:40]}"
        )

        if len(segments) % 10 == 0:
            write_srt_from_segments(segments, output_path)

    write_srt_from_segments(segments, output_path)

    total = time.time() - transcribe_start
    print("-" * 60)
    print(f"转写完成: {len(segments)} 段，耗时 {total / 60:.1f} 分钟")
    print(f"输出: {output_path}")

    return info.language


# ============================================================
# Step 2: 翻译
# ============================================================

LANG_MAP = {
    "中文": "Simplified Chinese (简体中文)",
    "简体中文": "Simplified Chinese (简体中文)",
    "繁体中文": "Traditional Chinese (繁體中文)",
    "English": "English",
    "英文": "English",
    "日语": "Japanese",
    "日文": "Japanese",
    "韩语": "Korean",
    "韩文": "Korean",
}


def translate_text(text: str, target_lang: str, model: str) -> str:
    """调用本地 Ollama chat API 翻译单条文本。"""
    target = LANG_MAP.get(target_lang, target_lang)

    system_prompt = (
        f"You are a professional translator. Translate the user's input into {target}.\n"
        f"\n"
        f"STRICT RULES:\n"
        f"1. Output ONLY the {target} translation. No original text, no explanations, no notes.\n"
        f"2. ALWAYS translate, even if the input is short (e.g. 'あっ' -> '啊', 'おはようございます' -> '早上好').\n"
        f"3. The input may be Japanese, English, or other languages — always convert to {target}.\n"
        f"4. Do NOT mix languages. Output must be 100% in {target}.\n"
        f"5. Keep line breaks if the input has multiple lines."
    )

    if "Chinese" in target:
        examples = [
            ("Hello, how are you?", "你好，你好吗？"),
            ("おはようございます", "早上好"),
            ("ありがとうございます", "非常感谢"),
            ("君が、細田くんね", "你就是细田君吧"),
            ("あっ", "啊"),
        ]
    else:
        examples = [("你好", "Hello"), ("早上好", "Good morning")]

    messages = [{"role": "system", "content": system_prompt}]
    for src, dst in examples:
        messages.append({"role": "user", "content": src})
        messages.append({"role": "assistant", "content": dst})
    messages.append({"role": "user", "content": text})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 200},
    }

    try:
        resp = requests.post("http://localhost:11434/api/chat", json=payload, timeout=120)
        if resp.status_code == 404:
            print(f"错误: 模型 '{model}' 不存在，请用 ollama list 确认模型名称")
            sys.exit(1)
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "").strip()
        # 清理 think 标签残留
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content if content else text
    except requests.exceptions.ConnectionError:
        print("错误: 无法连接到 Ollama，请确认 Ollama 正在运行 (ollama serve)")
        sys.exit(1)
    except requests.exceptions.Timeout:
        print(f"  警告: 翻译超时，保留原文: {text[:30]}...")
        return text


def translate_srt_file(
    input_path: str,
    output_path: str,
    target_lang: str,
    model: str,
):
    """读取 SRT，逐条翻译，输出新 SRT。支持断点续传。"""
    print(f"\n{'=' * 60}")
    print(f"  Step 2: 翻译为{target_lang} -> {Path(output_path).name}")
    print(f"{'=' * 60}")

    input_file = Path(input_path)
    if not input_file.exists():
        print(f"错误: 文件不存在 - {input_path}")
        sys.exit(1)

    content = None
    for encoding in ["utf-8", "utf-8-sig", "gbk", "latin-1"]:
        try:
            content = input_file.read_text(encoding=encoding)
            break
        except (UnicodeDecodeError, ValueError):
            continue

    if content is None:
        print("错误: 无法读取文件，编码不支持")
        sys.exit(1)

    entries = parse_srt(content)
    total = len(entries)

    output_file = Path(output_path)
    start_index = 0
    translated_entries = []

    # 断点续传
    if output_file.exists():
        existing = parse_srt(output_file.read_text(encoding="utf-8"))
        valid = [e for e in existing if e["text"].strip()]
        if valid and len(valid) <= total:
            start_index = len(valid)
            translated_entries = valid
            print(f"检测到已翻译 {start_index} 条，从第 {start_index + 1} 条继续...")

    print(f"共 {total} 条字幕，模型: {model}")
    print("-" * 60)

    start_time = time.time()

    for i in range(start_index, total):
        entry = entries[i]
        item_start = time.time()
        translated = translate_text(entry["text"], target_lang, model)
        item_elapsed = time.time() - item_start

        translated_entries.append({
            "index": entry["index"],
            "timestamp": entry["timestamp"],
            "text": translated,
        })

        progress = i + 1
        elapsed = time.time() - start_time
        done = progress - start_index
        avg = elapsed / done if done > 0 else 0
        remaining_min = avg * (total - progress) / 60

        print(
            f"[{progress}/{total}] {progress * 100 // total}% | "
            f"{item_elapsed:.1f}s | 剩余 {remaining_min:.1f}min | "
            f"{entry['text'][:25]} → {translated[:25]}"
        )

        if done % 5 == 0 or progress == total:
            output_file.write_text(build_srt(translated_entries), encoding="utf-8")

    output_file.write_text(build_srt(translated_entries), encoding="utf-8")

    total_time = time.time() - start_time
    print("-" * 60)
    print(f"翻译完成! 耗时 {total_time / 60:.1f} 分钟")
    print(f"输出: {output_path}")


# ============================================================
# 主流程
# ============================================================

VIDEO_AUDIO_EXTS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv",
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac",
}


def main():
    parser = argparse.ArgumentParser(
        description="视频转字幕一站式工具：转写 + 翻译"
    )
    parser.add_argument("input", help="输入的视频/音频/字幕文件路径")

    # Whisper 参数
    parser.add_argument(
        "-l", "--source-lang", default=None,
        help="源语言代码 (ja/en/zh 等)，不填则自动检测",
    )
    parser.add_argument(
        "-w", "--whisper-model", default="large-v3",
        choices=["tiny", "base", "small", "medium",
                 "large-v1", "large-v2", "large-v3",
                 "large-v3-turbo", "turbo"],
        help="Whisper 模型 (默认: large-v3)",
    )
    parser.add_argument(
        "--device", default="cuda", choices=["cuda", "cpu", "auto"],
        help="Whisper 运行设备 (默认: cuda)",
    )
    parser.add_argument(
        "--compute-type", default="float16",
        choices=["float16", "int8_float16", "int8", "float32"],
        help="Whisper 计算精度 (默认: float16)",
    )

    # 翻译参数
    parser.add_argument(
        "-t", "--target-lang", default="中文",
        help="目标翻译语言 (默认: 中文)",
    )
    parser.add_argument(
        "-m", "--ollama-model",
        default="huihui_ai/qwen2.5-abliterate:3b",
        help="Ollama 翻译模型 (默认: huihui_ai/qwen2.5-abliterate:3b)",
    )

    # 流程控制
    parser.add_argument("--skip-transcribe", action="store_true",
                        help="跳过转写步骤 (输入必须是 .srt)")
    parser.add_argument("--skip-translate", action="store_true",
                        help="跳过翻译步骤，仅生成原文字幕")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 文件不存在 - {input_path}")
        sys.exit(1)

    # 输出目录 = 输入文件同目录
    output_dir = input_path.parent
    base_name = input_path.stem

    # CPU 不支持 float16
    if args.device == "cpu" and args.compute_type == "float16":
        print("提示: CPU 不支持 float16，改用 int8")
        args.compute_type = "int8"

    # ─── Step 1: 转写 ───
    if args.skip_transcribe or input_path.suffix.lower() == ".srt":
        # 直接使用已有的 SRT
        if input_path.suffix.lower() != ".srt":
            print("错误: --skip-transcribe 时输入必须是 .srt 文件")
            sys.exit(1)
        source_srt = str(input_path)
        # 用文件名猜测原语言（如 movie.ja.srt）
        detected_lang = args.source_lang or "unknown"
    else:
        # 检查输入扩展名
        if input_path.suffix.lower() not in VIDEO_AUDIO_EXTS:
            print(f"警告: 输入文件扩展名 {input_path.suffix} 不在常见音视频格式中，尝试继续...")

        # 先用占位语言名生成路径，转写后再获取真实语言重命名
        tmp_srt = output_dir / f"{base_name}.transcribed.srt"
        detected_lang = transcribe_video(
            str(input_path),
            str(tmp_srt),
            args.whisper_model,
            args.source_lang,
            args.device,
            args.compute_type,
        )

        # 用检测到的语言重命名
        source_srt = str(output_dir / f"{base_name}.{detected_lang}.srt")
        if Path(source_srt).exists():
            Path(source_srt).unlink()
        tmp_srt.rename(source_srt)
        print(f"重命名为: {source_srt}")

    # ─── Step 2: 翻译 ───
    if args.skip_translate:
        print(f"\n已跳过翻译。原文字幕: {source_srt}")
        return

    # 目标语言代码 -> 简短后缀
    lang_suffix_map = {
        "中文": "zh", "简体中文": "zh", "繁体中文": "zh-TW",
        "English": "en", "英文": "en",
        "日语": "ja", "日文": "ja",
        "韩语": "ko", "韩文": "ko",
    }
    target_suffix = lang_suffix_map.get(args.target_lang, args.target_lang)
    translated_srt = str(output_dir / f"{base_name}.{target_suffix}.srt")

    # 如果源字幕和翻译输出路径相同（源就是目标语言），跳过
    if Path(source_srt).resolve() == Path(translated_srt).resolve():
        print(f"\n源字幕已是目标语言 ({args.target_lang})，跳过翻译")
        return

    translate_srt_file(
        source_srt,
        translated_srt,
        args.target_lang,
        args.ollama_model,
    )

    print(f"\n{'=' * 60}")
    print("  全部完成!")
    print(f"{'=' * 60}")
    print(f"  原文字幕: {source_srt}")
    print(f"  翻译字幕: {translated_srt}")


if __name__ == "__main__":
    main()
