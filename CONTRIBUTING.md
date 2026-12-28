# Contributing

## Languages

| Language | Used for | Version |
|---|---|---|
| Python | the tool, the lesson's local server, tests | 3.10 or newer |
| JavaScript (ES modules) | the 3D lesson | any current browser with WebGL 2 |
| HTML and CSS | the lesson's page and controls | |
| Batch and POSIX shell | the two `start-lesson` launchers | |

There is no JavaScript build step. You only need Node.js to record new narration.

## Dependencies

| Package | Version | Needed for | Installed by |
|---|---|---|---|
| [NumPy](https://numpy.org) | 1.24 or newer | all measurements | always |
| [anthropic](https://pypi.org/project/anthropic/) | 2 or newer | Claude as the analyst | `.[anthropic]` |
| [mcp](https://pypi.org/project/mcp/) | 2 or newer | the MCP server | `.[mcp]` |
| [pytest](https://pytest.org) | any recent | tests | `.[dev]` |
| [kokoro-onnx](https://pypi.org/project/kokoro-onnx/), soundfile, Node.js, ffmpeg | any recent | recording narration, only after its words change | by hand, see `scripts/lesson_voice.py` |
| [three.js](https://threejs.org) | 0.180.0, fixed | the 3D lesson | included in `weightrecon/lesson/vendor` |

`pyproject.toml` is the source of truth for the Python packages. Everything else uses the standard library, and the
lesson alone runs on plain Python with nothing installed. Please open an issue before adding a dependency.

## Set up

```bash
git clone https://github.com/tesah-bot-accoint/weight-reconnaissance-.git
cd weight-reconnaissance-
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
pytest
```

The tests need no network, API key or GPU.

## Where things are

```
weightrecon/
  sources.py       reads bytes from a folder or the Hugging Face hub
  checkpoint.py    parses safetensors and decodes number formats
  analysis.py      the measurements
  toolbox.py       the table of tools an LLM can call, and its input checks
  providers.py     talks to the analyst LLM
  agent.py         the study loop and the analyst's instructions
  mcp_server.py    the same tools over MCP
  demo.py          makes the practice model
  cli.py           the command line
  learn.py         serves the lesson
  lesson/
    script.js      what the lesson says
    scenes.js      one 3D scene per chapter
    kit.js         materials, textures and props
    main.js        timeline, camera, voice and controls
    data.json      generated: do not edit
    voice/         recorded narration, generated: do not edit
    vendor/        three.js, unmodified
scripts/           lesson_data.py regenerates data.json, lesson_voice.py records the narration
tests/
docs/              images for the README
```

## Common changes

**Add a measurement.** Write a function in `analysis.py` that returns plain data and says when it sampled. Add a row to
`TOOLS` in `toolbox.py`. The command line, the MCP server and the analyst pick it up from there. Add a test that plants
something and checks that the tool finds it.

**Change the lesson.** Edit the words in `script.js` and the scene in `scenes.js`. A scene is a function of one number,
`s`: `2.5` is halfway through the third line. To look at one moment, open the browser console and run
`lesson.show(3, 2.5)` (chapter, `s`).

**Change what the lesson says.** After editing `script.js`, run `scripts/lesson_voice.py` to record the changed lines. Its
first lines explain the setup. A test fails if the voice and the words differ.

**Change code that the lesson shows.** Run `python scripts/lesson_data.py` and commit `data.json`. A test fails if you forget.

## Rules that protect users

- Never run or unpickle anything from a model repo.
- Treat tensor names, tokens and config values as untrusted. Check sizes and paths before using them.
- Never send the Hugging Face token to another host.
- The lesson must work offline, and its server must listen on `127.0.0.1` only.

## Commits and pull requests

- Branch from `main`, and keep each commit to one change that passes the tests.
- Write the subject as an instruction ("Add FP8 decoding"), and say why in the body if it isn't obvious.
- Open a pull request into `main`. CI runs the tests on Linux and Windows.
