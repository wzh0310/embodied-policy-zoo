# -*- coding: utf-8 -*-
"""把视觉 PPO 演示片段合成为成片：支持慢放与黑屏分隔。

原始片段由 record_vision_ppo_demo.py 录制（每步 1 帧、25fps），直接拼接会让
一个 32~50 步的回合不到 2 秒就播完，动作难以辨认。本脚本对每个片段做
setpts 慢放（默认 4 倍，即每帧重复约 4 次），片段间插入固定 1 秒黑屏，
最后用 concat demuxer 拼接并编码为 H.264。

用法：
  python scripts/compose_vision_demo.py --slow-factor 4.0
  python scripts/compose_vision_demo.py --slow-factor 6.0   # 想更慢
"""

import argparse
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips-dir", default="results/videos/.clips/vision_ppo")
    ap.add_argument(
        "--slow-factor",
        type=float,
        default=4.0,
        help="慢放倍数，每帧重复约该数值次（默认 4）",
    )
    ap.add_argument(
        "--separator-sec",
        type=float,
        default=1.0,
        help="片段间黑屏秒数，不随慢放拉长（默认 1）",
    )
    ap.add_argument("--out", default="assets/videos/VISION_PPO_DEMO.mp4")
    args = ap.parse_args()

    clips_dir = REPO / args.clips_dir
    clips = sorted(clips_dir.glob("0*.mp4"))
    assert len(clips) == 4, "期望 4 个原始片段，实际 %d 个" % len(clips)

    slowed = []
    for c in clips:
        out = clips_dir / ("slow_" + c.name)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(c),
                "-vf",
                "setpts=%.4f*PTS" % args.slow_factor,
                "-r",
                "25",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(out),
            ],
            check=True,
        )
        slowed.append(out)
        print("[COMPOSE] slowed x%.1f -> %s" % (args.slow_factor, out.name))

    sep = clips_dir / "separator.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=448x224:d=%.1f:r=25" % args.separator_sec,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sep),
        ],
        check=True,
    )

    lst = clips_dir / "concat_slow.txt"
    lines = []
    for i, c in enumerate(slowed):
        lines.append("file %s" % c.resolve())
        if i < len(slowed) - 1:
            lines.append("file %s" % sep.resolve())
    lst.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
    print(
        "COMPOSE_DONE ->",
        out,
        out.stat().st_size,
        "bytes",
        "slow_factor=%.1f" % args.slow_factor,
    )


if __name__ == "__main__":
    main()
