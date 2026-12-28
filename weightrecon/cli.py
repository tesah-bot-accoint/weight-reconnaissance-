from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from . import ReconError, learn
from .checkpoint import Checkpoint
from .sources import open_source
from .toolbox import Toolbox


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="weightrecon", description="Let one LLM study the weights of another.")
    sub = p.add_subparsers(dest="command", required=True)

    def subject(name: str, text: str):
        s = sub.add_parser(name, help=text, description=text)
        s.add_argument("model", help="a local folder, or a Hugging Face repo id (org/name)")
        s.add_argument("--base", help="a second model to compare with, such as the one it was tuned from")
        s.add_argument("--revision", default="main", help="hub branch, tag or commit of the model")
        s.add_argument("--read-budget-gb", type=float, help="most data one tool call may read (default 8 local, 0.25 hub)")
        return s

    s = subject("study", "have an analyst LLM study the model and write a report")
    s.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic",
                   help="openai means any OpenAI-compatible server, local ones included")
    s.add_argument("--analyst", default=os.environ.get("WEIGHTRECON_ANALYST"), help="model id of the analyst LLM")
    s.add_argument("--base-url", help="API address, e.g. http://localhost:11434/v1 for Ollama")
    s.add_argument("--effort", help="reasoning effort, if the analyst supports it")
    s.add_argument("--refusal-fallback", action="store_true",
                   help="anthropic only: let the API retry a declined request on another model")
    s.add_argument("--goal", help="what to investigate (default: a general first look)")
    s.add_argument("--max-steps", type=int, default=40)
    s.add_argument("--out", type=Path, help="output folder (default runs/<model>-<time>)")
    subject("mcp", "serve the tools over MCP (stdio), for use from an MCP client")
    s = subject("tool", "run one tool yourself, without an LLM")
    s.add_argument("name", help="tool name, or 'list'")
    s.add_argument("args", nargs="*", metavar="key=value")
    s = sub.add_parser("learn", help="open the 3D lesson on how this tool works")
    learn.add_options(s)
    s = sub.add_parser("demo", help="write a small fake model with planted oddities, to rehearse on")
    s.add_argument("out", type=Path)
    return p


def _toolbox(a, notebook: Path | None = None) -> Toolbox:
    if a.read_budget_gb is not None and a.read_budget_gb <= 0:
        raise ReconError("--read-budget-gb must be positive")
    budget = int(a.read_budget_gb * 2**30) if a.read_budget_gb else None
    ck = Checkpoint(open_source(a.model, a.revision), budget)
    return Toolbox(ck, Checkpoint(open_source(a.base), budget) if a.base else None, notebook)


def _tool_args(tools: Toolbox, name: str, pairs: list[str]) -> dict:
    spec = next((s for s in tools.specs() if s["name"] == name), None)
    props = spec["input_schema"]["properties"] if spec else {}
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ReconError(f"expected key=value, got {pair!r}")
        numeric = "integer" in props.get(key, {}).get("type", "")
        out[key] = int(value) if numeric and re.fullmatch(r"-?\d+", value) else value
    return out


def _study(a) -> None:
    from .agent import DEFAULT_GOAL, study
    from .providers import AnthropicAnalyst, OpenAICompatibleAnalyst
    if not a.analyst:
        raise ReconError("choose the analyst LLM with --analyst MODEL_ID (or set WEIGHTRECON_ANALYST)")
    if a.refusal_fallback and a.provider != "anthropic":
        raise ReconError("--refusal-fallback only works with --provider anthropic")
    slug = re.sub(r"[^\w.-]+", "-", a.model).strip("-.") or "model"
    out = a.out or Path("runs") / f"{slug[-60:]}-{time.strftime('%Y%m%d-%H%M%S')}"
    tools = _toolbox(a, out / "findings.jsonl")
    analyst = (AnthropicAnalyst(a.analyst, a.base_url, a.effort, a.refusal_fallback) if a.provider == "anthropic"
               else OpenAICompatibleAnalyst(a.analyst, a.base_url, a.effort))
    out.mkdir(parents=True, exist_ok=True)
    print(f"writing to {out}/", file=sys.stderr)
    print(study(analyst, tools, a.goal or DEFAULT_GOAL, out, a.max_steps, lambda m: print(m, file=sys.stderr)))


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        if a.command == "learn":
            return learn.run(a.port, not a.no_browser)
        if a.command == "demo":
            from .demo import PLANTED, make_demo
            model, base = make_demo(a.out)
            print(f"{PLANTED}\nweightrecon study {model} --base {base} --analyst MODEL_ID")
        elif a.command == "study":
            _study(a)
        elif a.command == "mcp":
            from .mcp_server import serve
            serve(_toolbox(a))
        else:
            tools = _toolbox(a)
            if a.name == "list":
                for s in tools.specs():
                    print(f"{s['name']}({', '.join(s['input_schema']['properties'])})\n    {s['description']}")
            else:
                print(json.dumps(tools.run(a.name, _tool_args(tools, a.name, a.args)), indent=2, ensure_ascii=False))
    except ReconError as e:
        print(f"weightrecon: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:  # output piped into something like head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0
