"""Record the lesson's narration into weightrecon/lesson/voice/.

Run this after changing a line in weightrecon/lesson/script.js; only changed lines are recorded again.

Needs Node.js and ffmpeg, plus:
    pip install kokoro-onnx soundfile
and two files from https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0

    python scripts/lesson_voice.py kokoro-v1.0.onnx voices-v1.0.bin
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

LESSON = Path(__file__).resolve().parent.parent / "weightrecon" / "lesson"
VOICE = LESSON / "voice"
SPEAKER, SPEED = "af_heart", 0.95
READ_SCRIPT = """
import(process.argv[1]).then(({ chapters }) => {
  const data = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));
  console.log(JSON.stringify(chapters(data).flatMap((c) => c.beats.map((b, i) => [`${c.id}-${i + 1}`, b.say]))));
});
"""


def script_lines() -> dict[str, str]:
    """Every narrated line, named by chapter and position, read from script.js itself."""
    with tempfile.TemporaryDirectory() as tmp:
        module = Path(tmp) / "script.mjs"
        module.write_bytes((LESSON / "script.js").read_bytes())
        out = subprocess.run(["node", "-e", READ_SCRIPT, module.as_uri(), str(LESSON / "data.json")],
                             check=True, capture_output=True, encoding="utf-8")
    return dict(json.loads(out.stdout))


def main(model: str, voices: str) -> None:
    from kokoro_onnx import Kokoro
    import soundfile

    index = VOICE / "lines.json"
    old = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    speaker, new = Kokoro(model, voices), {}
    VOICE.mkdir(exist_ok=True)
    for name, text in script_lines().items():
        target = VOICE / f"{name}.mp3"
        if old.get(name, {}).get("text") == text and target.exists():
            new[name] = old[name]
            continue
        samples, rate = speaker.create(text.replace("’", "'"), voice=SPEAKER, speed=SPEED, lang="en-us")
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "line.wav"
            soundfile.write(wav, samples, rate)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-af", "loudnorm=I=-16:TP=-1.5", "-ar", "24000",
                            "-ac", "1", "-b:a", "64k", target], check=True)
        new[name] = {"text": text, "seconds": round(len(samples) / rate, 2)}
        print(name, new[name]["seconds"], flush=True)
    index.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
