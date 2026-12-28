![weight-reconnaissance: let one LLM study the weights of another](docs/banner.svg)

# weight-reconnaissance

Point one LLM at the weights of another. `weightrecon` opens an open-weight model, gives an analyst LLM
measurement tools for it, and saves the report the analyst writes.

The subject model is never run, so you don't need a GPU. No code from its repo is executed.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#d9c3a5", "primaryTextColor": "#211814", "primaryBorderColor": "#6b4630", "lineColor": "#a9764a", "edgeLabelBackground": "#f3ebdf", "tertiaryTextColor": "#211814"}}}%%
flowchart LR
  M[Open-weight model] --> T[Measurement tools]
  A[Analyst LLM] -- asks for a measurement --> T
  T -- returns numbers --> A
  A --> R[Report with evidence]
  style A fill:#6b4630,color:#f3ebdf
  style R fill:#c98d50,color:#211814
```

## Learn how it works

A narrated 3D lesson explains how we built this, in seven short chapters. The voice is recorded and included. It uses real measurements from the practice
model, and every chapter can show the code behind it.

**[Watch the video](docs/inside-the-weights.mp4)** (4 minutes, with sound), or run the lesson yourself to look around and
see the code.

| | |
|---|---|
| ![A phone taken apart into its layers](docs/lesson-question.jpg) | ![Word tiles in a data center aisle](docs/lesson-tokens.jpg) |
| ![A grid of posts, one per weight](docs/lesson-weights.jpg) | ![An open chip wired to the measurement tools](docs/lesson-analyst.jpg) |

You need [Python](https://www.python.org) 3.10 or newer. Nothing else has to be installed, and it works offline.

1. Download this repo (**Code > Download ZIP**) and unzip it, or clone it.
2. On Windows, double-click `start-lesson.bat`. On macOS or Linux, run `./start-lesson.sh`.

Space plays and pauses, the arrow keys step, and dragging looks around. If it runs slowly, turn off **High quality**.

## Install

```bash
pip install -e '.[anthropic,mcp]'     # both extras are optional
```

## Rehearse before the real model is out

```bash
weightrecon demo demo/
```

This writes a tiny fake model with five planted oddities, plus its unedited base, and lists what was planted.
Run your analyst on it and see how many it finds. That tells you how far to trust it on a real model.

## Study a model

The model is a local folder or a Hugging Face repo id. Hub models are read in pieces, without a full download.

```bash
# Claude as the analyst
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
weightrecon study org/new-model --analyst MODEL_ID

# Any OpenAI-compatible server, such as a local Ollama (set OPENAI_API_KEY if it needs a key)
weightrecon study ./new-model --provider openai --base-url http://localhost:11434/v1 --analyst MODEL_ID

# Compare a tuned model with its base, with a specific question
weightrecon study ./tuned --base ./original --analyst MODEL_ID --goal "Which layers were changed, and how?"
```

The analyst has to support tool calling. Each run writes to `runs/<model>-<time>/`:

- `report.md`: the final report
- `findings.jsonl`: each finding with its evidence and confidence
- `transcript.jsonl`: every tool call and result, so claims can be checked

## Other ways in

**From an MCP client.** The client's own LLM becomes the analyst. For Claude Code:

```bash
claude mcp add weightrecon -- weightrecon mcp /path/to/model
```

**By hand, with no LLM:**

```bash
weightrecon tool ./new-model list
weightrecon tool ./new-model layer_sweep pattern=mlp.down_proj.weight
```

## What the analyst can measure

| Tool | Shows |
|---|---|
| `overview` | architecture, dtypes, and where the config and the tensors disagree |
| `list_tensors`, `read_text` | tensor names; text files in the repo |
| `tensor_stats` | distribution, zeros, NaNs, dead rows |
| `spectrum` | singular values and rank, against a random matrix |
| `layer_sweep` | one tensor family across depth, flagging layers that break the trend |
| `compare_tensors` | copied or near-copied layers |
| `token_neighbors`, `embedding_outliers` | embedding structure; under-trained or undocumented tokens |
| `direction_tokens` | which tokens a matrix's strongest directions point at |
| `diff_base`, `diff_spectrum` | what changed from a base model, and whether the change is low rank |

## Limits

- **Safetensors only.** GGUF is not supported. Pickle files (`.bin`, `.pt`) are refused because loading them can run code.
- **Quantized integer weights** (GPTQ, AWQ, bitsandbytes and similar) show up as raw codes. Study the full-precision
  release if there is one. FP8 (E4M3, E5M2) works.
- **Large tensors are sampled**, and results say so. `--read-budget-gb` raises how much one call may read. The
  vocabulary tools need the whole embedding matrix, which for a hub model often means raising it from 0.25.
- **For a thorough study, download the model first.** Hub reads are many small requests, and are cached in
  `~/.cache/weightrecon` (`WEIGHTRECON_CACHE` moves it).
- **Weights are weak evidence of behaviour.** Treat the report as leads to test on the running model.
- **Measurements go to the analyst's provider.** Use a local analyst if the subject model is confidential.

Set `HF_TOKEN` for gated repos. `--refusal-fallback` lets the Anthropic API retry a declined request on another model.

## Contribute

[CONTRIBUTING.md](CONTRIBUTING.md) lists the languages, dependencies and setup, and explains the code layout.
The 3D lesson includes [three.js](weightrecon/lesson/vendor/README.md), under the MIT licence.
