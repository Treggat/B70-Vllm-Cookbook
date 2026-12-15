"""Offline tests for serve/tb_filter.py. They use placeholder mode texts, not DavidAU's, so they run without his
template. Run from the recipe folder: python -m pytest -q scripts/test_tb_filter.py"""
import asyncio, copy, json, os, sys, tempfile
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "serve"))
_FAKE = {n: f"PLACEHOLDER {n.upper()} MODE TEXT\n\n" for n in ("coder", "vader", "story")}
_fd, _MODES = tempfile.mkstemp(suffix=".json")
with os.fdopen(_fd, "w", encoding="utf-8") as _f:
    json.dump({"modes": _FAKE}, _f)
os.environ["TB_MODES"] = _MODES
os.environ.pop("TB_CUSTOM_DIR", None)
import tb_filter as tb
U = lambda s: {"role": "user", "content": s}
A = lambda s: {"role": "assistant", "content": s}
def run(body, default=None):
    b = copy.deepcopy(body); note = tb.rewrite(b, default); return b, note
def test_no_tag_untouched():
    body = {"messages": [{"role": "system", "content": "s"}, U("hi")], "reasoning_effort": "high"}
    b, note = run(body); assert note is None and b == body
def test_mode_before_every_user_message_only():
    b, _ = run({"messages": [{"role": "system", "content": "s"}, U("{REASON:coder} hi"), A("yo"), {"role": "tool", "content": "r"}, U("more")]})
    roles = [m["role"] for m in b["messages"]]
    assert roles == ["system", "user", "user", "assistant", "tool", "user", "user"]
    assert b["messages"][1]["content"] == tb.MODES["coder"] == b["messages"][5]["content"]
    assert b["messages"][2]["content"] == "hi" and b["messages"][6]["content"] == "more"
    assert "reasoning_effort" not in b
def test_first_tag_sticks_later_tag_stripped():
    b, note = run({"messages": [U("{REASON:coder} a"), A("x"), U("{REASON:vader} b")]})
    assert "mode=coder" in note and b["messages"][3]["content"] == tb.MODES["coder"] and b["messages"][4]["content"] == "b"
def test_prefixes_set_effort():
    for p, e in (("x", "xhigh"), ("0", "low"), ("i", "none")):
        b, _ = run({"messages": [U("{REASON:%scoder} a" % p)], "reasoning_effort": "high"})
        assert b["reasoning_effort"] == e and b["messages"][0]["content"] == tb.MODES["coder"]
def test_plain_effort_tag_no_text():
    b, _ = run({"messages": [U("{REASON:xhigh} a")]})
    assert b["reasoning_effort"] == "xhigh" and b["messages"] == [U("a")]
def test_unknown_tag_left_alone():
    body = {"messages": [U("{REASON:nope} a")]}
    b, note = run(body); assert note is None and b == body
def test_content_parts_and_default():
    b, _ = run({"messages": [{"role": "user", "content": [{"type": "text", "text": "{REASON:vader} look"}, {"type": "image_url", "image_url": {"url": "x"}}]}]})
    assert b["messages"][0]["content"] == tb.MODES["vader"] and b["messages"][1]["content"][0]["text"] == "look"
    b, note = run({"messages": [U("a")]}, default="story"); assert b["messages"][0]["content"] == tb.MODES["story"]
def test_prefix_stable_across_turns():
    one, _ = run({"messages": [U("{REASON:coder} a")]})
    two, _ = run({"messages": [U("{REASON:coder} a"), A("x"), U("b")]})
    assert two["messages"][:2] == one["messages"]
def test_asgi_roundtrip():
    seen = {}
    async def app(scope, receive, send):
        ev = await receive(); seen["body"] = json.loads(ev["body"]); seen["len"] = dict(scope["headers"])[b"content-length"]; seen["raw"] = len(ev["body"])
    raw = json.dumps({"messages": [U("{REASON:coder} hi")]}).encode()
    parts = [{"type": "http.request", "body": raw[:10], "more_body": True}, {"type": "http.request", "body": raw[10:], "more_body": False}]
    async def receive(): return parts.pop(0)
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [(b"content-length", str(len(raw)).encode())]}
    asyncio.run(tb.TurboBrilliance(app)(scope, receive, None))
    assert len(seen["body"]["messages"]) == 2 and int(seen["len"]) == seen["raw"]
def test_asgi_other_paths_pass():
    hit = []
    async def app(scope, receive, send): hit.append(scope["path"])
    asyncio.run(tb.TurboBrilliance(app)({"type": "http", "method": "GET", "path": "/health", "headers": []}, None, None))
    assert hit == ["/health"]
def test_custom_folder_hot_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(tb, "CUSTOM_DIR", str(tmp_path)); monkeypatch.setattr(tb, "_custom_seen", None)
    tb.refresh(now=100.0); assert "pirate" not in tb.MODES and "vader" in tb.MODES
    (tmp_path / "Pirate.md").write_text("Talk like a pirate.", encoding="utf-8")
    (tmp_path / "bad name.md").write_text("x", encoding="utf-8"); (tmp_path / "high.md").write_text("x", encoding="utf-8")
    tb.refresh(now=100.5); assert "pirate" not in tb.MODES          # inside the check interval
    tb.refresh(now=103.0); assert tb.MODES["pirate"].startswith("Talk like a pirate.")
    assert "bad name" not in tb.MODES and "high" not in tb.MODES
    b = {"messages": [U("{REASON:xpirate} ahoy")]}; tb.rewrite(b)
    assert b["messages"][0]["content"].startswith("Talk like a pirate.") and b["messages"][1]["content"] == "ahoy" and b["reasoning_effort"] == "xhigh"
    monkeypatch.setattr(tb, "_custom_checked", 0.0)   # rewrite() above checked with the real clock
    (tmp_path / "vader.txt").write_text("Custom vader.", encoding="utf-8"); tb.refresh(now=106.0)
    assert tb.MODES["vader"].startswith("Custom vader.")
    (tmp_path / "vader.txt").unlink(); (tmp_path / "Pirate.md").unlink(); tb.refresh(now=109.0)
    assert "pirate" not in tb.MODES and tb.MODES["vader"] == tb.BUILTIN["vader"]
def test_custom_folder_missing_is_harmless(monkeypatch):
    monkeypatch.setattr(tb, "CUSTOM_DIR", "Z:/no/such/folder"); monkeypatch.setattr(tb, "_custom_seen", None)
    tb.refresh(now=500.0); assert "vader" in tb.MODES
def test_strip_header():
    assert tb.strip_header("---\nlabel: Narrator\ngroup: Fiction\n---\nBody line\nmore") == "Body line\nmore"
    assert tb.strip_header("No header\n---\nstill body") == "No header\n---\nstill body"
    assert tb.strip_header("---\nlabel: x\nnever closed") == "---\nlabel: x\nnever closed"
def test_custom_file_header_not_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(tb, "CUSTOM_DIR", str(tmp_path)); monkeypatch.setattr(tb, "_custom_seen", None)
    (tmp_path / "narrator.md").write_text("---\nlabel: Narrator\ngroup: Fiction\n---\nYou are a narrator.", encoding="utf-8")
    tb.refresh(now=900.0); assert tb.MODES["narrator"].startswith("You are a narrator.") and "label:" not in tb.MODES["narrator"]
