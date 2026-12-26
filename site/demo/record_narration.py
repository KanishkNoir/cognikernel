"""Render the demo narration locally with Kokoro ONNX and FFmpeg."""
from __future__ import annotations

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro

DEMO = Path(__file__).resolve().parent
SAMPLE_RATE = 24_000


def fit_clip(clip: np.ndarray, capacity: int) -> np.ndarray:
    if len(clip) <= capacity:
        return clip
    tempo = (len(clip) / capacity) * 1.04
    if tempo > 1.35:
        raise ValueError("Shorten the narration or allow more time for it.")
    adjusted = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(SAMPLE_RATE),
         "-ac", "1", "-i", "-", "-af", f"atempo={tempo:.4f}", "-f", "f32le", "-"],
        input=clip.astype("<f4", copy=False).tobytes(), capture_output=True, check=True, timeout=15,
    )
    result = np.frombuffer(adjusted.stdout, dtype="<f4")
    if len(result) > capacity:
        raise ValueError("Audio tempo adjustment did not fit the caption.")
    return result


def record(model_dir: Path, output: Path, voice: str, sample: bool) -> None:
    cues = json.loads((DEMO / "src" / "narration.json").read_text(encoding="utf-8"))
    if sample:
        cues = cues[:2]

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(model_dir / "kokoro-v1.0.int8.onnx"), sess_options=options, providers=["CPUExecutionProvider"],
    )
    kokoro = Kokoro.from_session(session, str(model_dir / "voices-v1.0.bin"))

    cache = DEMO / "out" / "kokoro-clips"
    cache.mkdir(parents=True, exist_ok=True)
    track = np.zeros((cues[-1]["end"] + 650) * 24, dtype=np.float32)
    for cue in cues:
        text = cue["text"].replace("CogniKernel", "Cognee Kernel").replace(" PR", " P R")
        start = cue["start"] * 24
        capacity = (cue["end"] - cue["start"]) * 24
        key = sha256(f"{model_dir.resolve()}\n{voice}\n{text}".encode()).hexdigest()
        file = cache / f"{key}.npy"
        if file.is_file():
            clip = np.load(file, allow_pickle=False)
        else:
            clip, rate = kokoro.create(text, voice=voice, speed=1, lang="en-us", trim=True)
            assert rate == SAMPLE_RATE
            np.save(file, clip, allow_pickle=False)
        clip = fit_clip(clip, capacity)
        track[start:start + len(clip)] = clip
        print(f"{cue['start'] / 1000:5.1f}s  {len(clip) / SAMPLE_RATE:.2f}s  {cue['text']}", flush=True)

    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SAMPLE_RATE),
         "-ac", "1", "-i", "-", "-af", "loudnorm=I=-17:TP=-1.5:LRA=8", "-ar", "48000",
         "-b:a", "128k", str(output)],
        input=track.astype("<f4", copy=False).tobytes(), check=True, timeout=45,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEMO / "out" / "kokoro-models")
    parser.add_argument("--output", type=Path, default=DEMO / "public" / "narration.mp3")
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--sample", action="store_true", help="Render only the first two cues")
    args = parser.parse_args()
    record(args.models, args.output, args.voice, args.sample)


if __name__ == "__main__":
    main()
