"""Everything runs offline: a fake hub and fake analyst servers stand in for the network."""

import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from weightrecon import ReconError
from weightrecon.agent import study
from weightrecon.checkpoint import Checkpoint, decode
from weightrecon.cli import main
from weightrecon.demo import make_demo, write_safetensors
from weightrecon.providers import AnthropicAnalyst, OpenAICompatibleAnalyst
from weightrecon.sources import HubSource, LocalSource
from weightrecon.toolbox import Toolbox

DOWN = "model.layers.{n}.mlp.down_proj.weight"
EDITED = "model.layers.5.mlp.down_proj.weight"


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    return make_demo(tmp_path_factory.mktemp("demo"))


@pytest.fixture
def tools(demo, tmp_path):
    model, base = (Checkpoint(LocalSource(p)) for p in demo)
    return Toolbox(model, base, tmp_path / "findings.jsonl")


@pytest.fixture
def server():
    """Start an HTTP server around handle(request) -> (status, headers, body)."""
    running = []

    def start(handle):
        class H(BaseHTTPRequestHandler):
            def _go(self):
                n = int(self.headers.get("Content-Length") or 0)
                self.body = self.rfile.read(n)
                status, headers, body = handle(self)
                self.send_response(status)
                for k, v in {**headers, "Content-Length": len(body)}.items():
                    self.send_header(k, str(v))
                self.end_headers()
                self.wfile.write(body)
            do_GET = do_POST = _go

            def log_message(self, *a):
                pass
        s = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        running.append(s)
        return f"http://127.0.0.1:{s.server_port}"
    yield start
    for s in running:
        s.shutdown()


# -- decoding and parsing --------------------------------------------------

def test_decode_known_bit_patterns():
    assert decode(np.array([0x3F80, 0xC000], "<u2").tobytes(), "BF16").tolist() == [1.0, -2.0]
    assert decode(bytes([0x38, 0xB8, 0x7E, 0x01]), "F8_E4M3").tolist() == [1.0, -1.0, 448.0, 2.0**-9]
    assert np.isnan(decode(bytes([0x7F]), "F8_E4M3")[0])
    assert decode(bytes([0x3C, 0xC0]), "F8_E5M2").tolist() == [1.0, -2.0]


@pytest.mark.parametrize("header, message", [
    ({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 999]}}, "outside the file"),
    ({"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 16]}}, "does not match"),
    ({"a": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 16]}}, "bad shape"),
    ({"a": 3}, "malformed"),
])
def test_bad_headers_are_rejected(tmp_path, header, message):
    raw = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(16))
    with pytest.raises(ReconError, match=message):
        Checkpoint(LocalSource(tmp_path))


def test_index_cannot_escape_the_folder(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "../../etc/passwd"}}))
    with pytest.raises(ReconError, match="unsafe file name"):
        Checkpoint(LocalSource(tmp_path))


def test_pickle_only_repo_is_refused(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(ReconError, match="does not read"):
        Checkpoint(LocalSource(tmp_path))


# -- the tools find what was planted, and little else ----------------------

def test_overview_reports_layer_mismatch(tools):
    out = tools.run("overview", {})
    assert any("config says 14 layers" in w for w in out["warnings"])
    assert next(g for g in out["groups"] if g["pattern"] == DOWN)["count"] == 12


def test_sweep_flags_only_the_edited_layer(tools):
    out = tools.run("layer_sweep", {"pattern": DOWN})
    assert {o["name"] for o in out["outliers"]} == {EDITED}
    assert tools.run("layer_sweep", {"pattern": "layers.{n}.self_attn.k_proj.weight"})["outliers"] == []


def test_stats_match_numpy(tools):
    x = np.concatenate([tools.ck.read_flat(tools.ck.get(EDITED), 0, 128 * 384)]).astype(np.float64)
    out = tools.run("tensor_stats", {"name": EDITED})
    z = (x - x.mean()) / x.std()
    assert not out["sampled"]
    assert out["std"] == pytest.approx(x.std(), rel=1e-4)
    assert out["excess_kurtosis"] == pytest.approx((z**4).mean() - 3, abs=1e-3)


def test_dead_rows(tools):
    assert tools.run("tensor_stats", {"name": "model.layers.3.mlp.up_proj.weight"})["row_norms"]["near_zero_rows"] == 20


def test_spectrum_matches_svd_and_counts_signal(tools):
    m, _, _ = tools.ck.matrix(EDITED, 2**24)
    out = tools.run("spectrum", {"name": EDITED})
    assert out["top_singular_values"][:5] == pytest.approx(np.linalg.svd(m, compute_uv=False)[:5].tolist(), rel=1e-3)
    assert out["values_above_random_edge"] == 1


def test_copied_layer(tools):
    name = "model.layers.{}.self_attn.q_proj.weight".format
    assert tools.run("compare_tensors", {"a": name(8), "b": name(9)})["equal_fraction"] == 1
    assert abs(tools.run("compare_tensors", {"a": name(7), "b": name(8)})["cosine"]) < 0.1


def test_direction_reads_as_cities(tools):
    top = tools.run("direction_tokens", {"name": EDITED, "directions": 1, "k": 12})["directions"][0]
    cities = {i for i in range(500, 512)}
    assert max(len(cities & {t["id"] for t in top[s]}) for s in ("positive", "negative")) == 12


def test_tokens(tools):
    assert tools.run("embedding_outliers", {"k": 1})["smallest"][0]["token"] == "<|reserved_7|>"
    near = tools.run("token_neighbors", {"token": "paris", "k": 11})["neighbors"]
    assert all(n["id"] >= 500 for n in near)


def test_diff_finds_the_rank_one_edit(tools):
    out = tools.run("diff_base", {})
    assert out["identical_in_sample"] == out["compared"] - 1
    assert out["most_changed"][0]["name"] == EDITED
    assert tools.run("diff_spectrum", {"name": EDITED})["rank_for_99pct_energy"] == 1


def test_sampling_is_reported(demo):
    ck = Checkpoint(LocalSource(demo[0]), read_budget=20_000)
    out = Toolbox(ck).run("tensor_stats", {"name": EDITED})
    assert out["sampled"] and 0 < out["fraction_read"] < 1
    with pytest.raises(ReconError, match="read-budget"):
        Toolbox(ck).run("embedding_outliers", {})


def test_nan_is_reported_and_results_stay_json(tmp_path):
    a = np.ones((8, 8))
    a[2, 3] = np.nan
    write_safetensors(tmp_path / "model.safetensors", {"w": a})
    box = Toolbox(Checkpoint(LocalSource(tmp_path)))
    assert box.run("tensor_stats", {"name": "w"})["nonfinite"] == 1
    assert box.call("spectrum", {"name": "w"})[1]
    json.loads(box.call("tensor_stats", {"name": "w"})[0], parse_constant=pytest.fail)


@pytest.mark.parametrize("name, args", [
    ("nope", {}), ("tensor_stats", {}), ("tensor_stats", {"name": 3}), ("tensor_stats", {"name": "missing"}),
    ("list_tensors", {"limit": 10**9}), ("overview", {"x": 1}), ("read_text", {"file": "../secret.json"}), ("overview", [1])])
def test_bad_calls_become_error_text(tools, name, args):
    text, failed = tools.call(name, args)
    assert failed and text.startswith("Error")


# -- hub -------------------------------------------------------------------

def test_hub_reads_ranges_caches_and_protects_the_token(demo, server, tmp_path):
    seen = {"cdn": [], "hub": []}

    def cdn(r):
        seen["cdn"].append(r.headers.get("Authorization"))
        data = (demo[0] / r.path.rsplit("/", 1)[1]).read_bytes()
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", r.headers["Range"]).groups())
        return 206, {"Content-Range": f"bytes {a}-{b}/{len(data)}"}, data[a:b + 1]
    cdn_url = server(cdn)

    def hub(r):
        seen["hub"].append(r.headers.get("Authorization"))
        if r.path.startswith("/api/"):
            files = [{"rfilename": p.name} for p in demo[0].iterdir()]
            return 200, {}, json.dumps({"sha": "abc123", "siblings": files}).encode()
        assert "/resolve/abc123/" in r.path
        return 302, {"Location": cdn_url + r.path}, b""

    ck = Checkpoint(HubSource("org/name", endpoint=server(hub), token="secret", cache_dir=tmp_path))
    box, local = Toolbox(ck), Toolbox(Checkpoint(LocalSource(demo[0])))
    args = {"name": EDITED}
    assert box.run("tensor_stats", args) == local.run("tensor_stats", args)
    assert set(seen["hub"]) == {"Bearer secret"} and set(seen["cdn"]) == {None}
    count = len(seen["cdn"])
    box.run("tensor_stats", args)
    assert len(seen["cdn"]) == count


def test_missing_repo_message(server):
    with pytest.raises(ReconError, match="not released yet"):
        HubSource("org/name", endpoint=server(lambda r: (404, {}, b"")))


# -- analysts --------------------------------------------------------------

FINDING = {"title": "t", "evidence": "e", "interpretation": "i", "confidence": "high"}


def test_openai_compatible_study(tools, server, tmp_path):
    bodies = []

    def call(i, name, args):
        return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}

    def handle(r):
        body = json.loads(r.body)
        bodies.append(body)
        turns = [[call("1", "overview", "{}"), call("2", "tensor_stats", "{broken")],
                 [call("3", "record_finding", json.dumps(FINDING))]]
        i = len(bodies) - 1
        msg = {"role": "assistant", "content": None, "tool_calls": turns[i]} if i < 2 else {
            "role": "assistant", "content": "# Report"}
        return 200, {}, json.dumps({"choices": [{"message": msg}], "usage": {"total_tokens": 5}}).encode()

    analyst = OpenAICompatibleAnalyst("m", server(handle) + "/v1")
    assert study(analyst, tools, "g", tmp_path, log=lambda m: None) == "# Report"
    assert (tmp_path / "report.md").read_text() == "# Report\n"
    assert json.loads((tmp_path / "findings.jsonl").read_text())["title"] == "t"
    results = [m for m in bodies[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["1", "2"]
    assert "not valid JSON" in results[1]["content"]


def test_step_limit_forces_a_report(tools, server, tmp_path):
    def handle(r):
        body = json.loads(r.body)
        if body["tool_choice"] == "none":
            assert "step limit" in body["messages"][-1]["content"]
            msg = {"role": "assistant", "content": "partial"}
        else:
            msg = {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "overview", "arguments": "{}"}}]}
        return 200, {}, json.dumps({"choices": [{"message": msg}]}).encode()
    analyst = OpenAICompatibleAnalyst("m", server(handle))
    assert study(analyst, tools, "g", tmp_path, max_steps=3, log=lambda m: None) == "partial"


def _sse(blocks, stop):
    events = [{"type": "message_start", "message": {
        "id": "msg", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": None,
        "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}]
    for i, (block, delta) in enumerate(blocks):
        events += [{"type": "content_block_start", "index": i, "content_block": block},
                   {"type": "content_block_delta", "index": i, "delta": delta},
                   {"type": "content_block_stop", "index": i}]
    events += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": {"output_tokens": 2}}, {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def test_anthropic_study(tools, server, tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    bodies = []

    def handle(r):
        bodies.append(json.loads(r.body))
        if len(bodies) == 1:
            out = _sse([({"type": "tool_use", "id": "tu", "name": "overview", "input": {}},
                         {"type": "input_json_delta", "partial_json": "{}"})], "tool_use")
        else:
            out = _sse([({"type": "text", "text": ""}, {"type": "text_delta", "text": "# Done"})], "end_turn")
        return 200, {"Content-Type": "text/event-stream"}, out

    assert study(AnthropicAnalyst("m", server(handle)), tools, "g", tmp_path, log=lambda m: None) == "# Done"
    result = bodies[1]["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "tu" and "config says 14 layers" in result["content"]


def test_anthropic_refusal_is_an_error(tools, server, tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    url = server(lambda r: (200, {"Content-Type": "text/event-stream"}, _sse([], "refusal")))
    with pytest.raises(ReconError, match="refusal"):
        study(AnthropicAnalyst("m", url), tools, "g", tmp_path, log=lambda m: None)


def test_mcp_round_trip(demo):
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "weightrecon", "mcp", str(demo[0])])
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            assert "overview" in names and "diff_base" not in names
            good = await s.call_tool("overview", {})
            bad = await s.call_tool("tensor_stats", {"name": "missing"})
            assert "config says 14 layers" in good.content[0].text
            assert "no tensor named" in bad.content[0].text
    anyio.run(go)


def test_cli(demo, capsys, tmp_path):
    assert main(["tool", str(demo[0]), "token_neighbors", "token=501", "k=2"]) == 0
    assert json.loads(capsys.readouterr().out)["query"]["id"] == 501
    assert main(["study", str(demo[0]), "--analyst", ""]) == 1
    assert main(["tool", str(tmp_path / "none" / "x" / "y"), "overview"]) == 1
    assert "neither a folder" in capsys.readouterr().err
