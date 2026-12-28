"""The lesson must stay true to the tool, and must work offline."""

import importlib.util
import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from weightrecon.learn import LESSON, make_server

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((LESSON / "data.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("lesson_data", ROOT / "scripts" / "lesson_data.py")
lesson_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lesson_data)
IMPORT = re.compile(r"""^\s*(?:import|export)\b[^;'"]*?from\s*['"]([^'"]+)['"]""", re.M)
STALE = "run: python scripts/lesson_data.py"


def test_code_shown_is_the_current_code():
    assert DATA["code"] == lesson_data.snippets(), STALE


def test_measurements_shown_are_current():
    now = lesson_data.measurements()
    for key in ("outliers", "copy", "vocab", "file"):
        assert DATA[key] == now[key], STALE
    for key in ("sweep", "spectrum", "edge"):
        assert DATA[key] == pytest.approx(now[key], rel=1e-2), STALE
    assert {w["token"] for w in DATA["words"]} == {w["token"] for w in now["words"]}


def test_claims_in_the_script_match_the_data():
    assert len(DATA["sweep"]) == 12 and round(DATA["sweep"][5]) == 5
    assert all(50 < v < 60 for i, v in enumerate(DATA["sweep"]) if i != 5)
    assert sum(v > DATA["edge"] for v in DATA["spectrum"]) == 1
    assert sum(not any(row) for row in DATA["dead"]) == 20
    assert sum(map(len, DATA["weights"])) == 2304
    assert len(DATA["words"]) == 12


def test_narration_matches_the_script():
    lines = json.loads((LESSON / "voice" / "lines.json").read_text(encoding="utf-8"))
    said = re.findall(r"say: '([^']+)'", (LESSON / "script.js").read_text(encoding="utf-8"))
    assert [line["text"] for line in lines.values()] == said, "run scripts/lesson_voice.py"
    for name in lines:
        assert (LESSON / "voice" / f"{name}.mp3").stat().st_size > 10_000


def test_every_import_is_on_disk():
    checked = 0
    for path in LESSON.rglob("*.js"):
        for target in IMPORT.findall(path.read_text(encoding="utf-8")):
            if target.startswith("three/addons/"):
                target = LESSON / "vendor" / "addons" / target.removeprefix("three/addons/")
            elif target == "three":
                target = LESSON / "vendor" / "three.module.min.js"
            else:
                assert target.startswith("."), f"{path.name} loads {target} from the network"
                target = path.parent / target
            assert target.is_file(), f"{path.name} imports a missing file: {target}"
            checked += 1
    assert checked > 20


def test_server_serves_the_lesson_and_nothing_else():
    server = make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    try:
        with urllib.request.urlopen(base + "main.js") as r:
            assert r.headers["Content-Type"] == "text/javascript"
        with urllib.request.urlopen(base + "voice/question-1.mp3") as r:
            assert r.headers["Content-Type"] == "audio/mpeg"
        with urllib.request.urlopen(base) as r:
            assert b"Inside the Weights" in r.read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "%2e%2e/learn.py")
    finally:
        server.shutdown()
        server.server_close()
