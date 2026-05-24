"""
视频/音频转字幕脚本
使用 faster-whisper 提取音频并转写为 SRT 字幕。

依赖:
    pip install faster-whisper

需要 ffmpeg (用于从视频提取音频):
    Windows: 从 https://www.gyan.dev/ffmpeg/builds/ 下载，加入 PATH
    或使用: winget install Gyan.FFmpeg

用法:
    python extract_subtitle.py video.mp4
    python extract_subtitle.py video.mp4 -o output.srt -l ja -m large-v3
    python extract_subtitle.py audio.mp3 -m medium --device cuda
"""

import argparse
import sys
import time
from pathlib import Path


def format_timestamp(seconds: float) -> str:
    """将秒数转换为 SRT 时间戳格式 HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(segments, output_path: str):
    """将转写结果写入 SRT 文件。"""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = format_timestamp(seg["start"])
            end = format_timestamp(seg["end"])
            text = seg["text"].strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")


def transcribe(
    input_path: str,
    output_path: str,
    model_size: str,
    language: str,
    device: str,
    compute_type: str,
):
    """使用 faster-whisper 转写音视频文件。"""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("错误: 请先安装依赖: pip install faster-whisper")
        sys.exit(1)

    input_file = Path(input_path)
    if not input_file.exists():
        print(f"错误: 文件不存在 - {input_path}")
        sys.exit(1)

    print(f"加载模型: {model_size} (device={device}, compute_type={compute_type})")
    print("首次使用会自动下载模型，请稍候...")
    load_start = time.time()

    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
    )

    print(f"模型加载完成，耗时 {time.time() - load_start:.1f}s")
    print("-" * 50)
    print(f"开始转写: {input_file.name}")
    if language:
        print(f"指定语言: {language}")
    else:
        print("自动检测语言...")
    print("-" * 50)

    transcribe_start = time.time()

    # faster-whisper 直接支持视频文件（内部用 ffmpeg），不需要单独提取音频
    segments_iter, info = model.transcribe(
        str(input_file),
        language=language if language else None,
        beam_size=5,
        vad_filter=True,  # 启用 VAD 过滤静音段，减少幻觉
        vad_parameters={"min_silence_duration_ms": 500},
        # 引导模型输出简体中文风格（仅在中文时生效）
        initial_prompt="以下是普通话简体中文的句子。" if language == "zh" else None,
    )

    print(f"检测到语言: {info.language} (置信度 {info.language_probability:.2f})")
    print(f"音频总长: {info.duration:.1f}s ({info.duration / 60:.1f} 分钟)")
    print("-" * 50)

    segments = []
    for seg in segments_iter:
        segments.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
        })
        # 实时显示进度
        progress = seg.end / info.duration * 100
        elapsed = time.time() - transcribe_start
        speed = seg.end / elapsed if elapsed > 0 else 0
        remaining = (info.duration - seg.end) / speed if speed > 0 else 0
        print(
            f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}] "
            f"{progress:.1f}% | 速度 {speed:.1f}x | 剩余约 {remaining / 60:.1f} 分钟"
        )
        print(f"  {seg.text.strip()}")

        # 每 10 段保存一次（防止中断丢失）
        if len(segments) % 10 == 0:
            write_srt(segments, output_path)

    write_srt(segments, output_path)

    total_time = time.time() - transcribe_start
    print("-" * 50)
    print(f"转写完成! 共 {len(segments)} 段")
    print(f"总耗时: {total_time / 60:.1f} 分钟 (实时倍速 {info.duration / total_time:.1f}x)")
    print(f"输出文件: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="使用 faster-whisper 将音视频转写为 SRT 字幕"
    )
    parser.add_argument("input", help="输入的音频或视频文件路径")
    parser.add_argument(
        "-o", "--output",
        help="输出 SRT 路径 (默认: 与输入同目录同名 .srt)",
    )
    parser.add_argument(
        "-m", "--model",
        default="large-v3",
        choices=[
            "tiny", "base", "small", "medium",
            "large-v1", "large-v2", "large-v3",
            "large-v3-turbo", "turbo",
        ],
        help="Whisper 模型大小 (默认: large-v3)",
    )
    parser.add_argument(
        "-l", "--language",
        default=None,
        help="音频语言代码，如 ja/en/zh，不填则自动检测",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu", "auto"],
        help="运行设备 (默认: cuda)",
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        choices=["float16", "int8_float16", "int8", "float32"],
        help="计算精度 (默认: float16，显存不够可用 int8_float16)",
    )

    args = parser.parse_args()

    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.with_suffix(".srt"))

    # CPU 不支持 float16
    if args.device == "cpu" and args.compute_type == "float16":
        print("提示: CPU 不支持 float16，改用 int8")
        args.compute_type = "int8"

    transcribe(
        args.input,
        args.output,
        args.model,
        args.language,
        args.device,
        args.compute_type,
    )


if __name__ == "__main__":
    main()
