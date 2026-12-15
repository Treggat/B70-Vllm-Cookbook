"""Turbo Brilliance request filter for vLLM (2026-12-13). Load it with `--middleware tb_filter.TurboBrilliance`.

WHY: DavidAU's Turbo Brilliance modes live in a Jinja chat template, and vLLM's Qwen 4 renderer refuses Jinja
templates. This ASGI middleware does the same job on the request before the engine sees it, so the tag from the
model card works from every client with nothing changed on the client side.

WHAT IT DOES to POST /v1/chat/completions:
- Looks for `{REASON:<mode>}` in the user messages. The FIRST tag of the chat picks the mode and it stays for the
  whole chat (a later, different tag is ignored: changing it would rewrite earlier turns and throw the KV cache away).
- Before EVERY user message it inserts one user message holding that mode's text (the template's own layout,
  limited to user turns). Same text every time, so prefix caching holds.
- Removes every tag from the user text.
- Effort prefix on the tag, as on the model card: x = xhigh, 0 = low, i = off (instruct), none = leave the request's
  own reasoning_effort alone. The plain tags {REASON:xhigh|high|low|off} set the effort only.
- No tag and no TB_DEFAULT_MODE: the request passes through byte for byte.

CONFIG (env): TB_MODES = path of modes.json (made by scripts/extract_modes.py from DavidAU's template; the texts
are DavidAU's, all rights reserved: keep the file on your server, do not publish it);
TB_CUSTOM_DIR = folder of your own modes, one text file each, picked up without a reload;
TB_DEFAULT_MODE = mode used when a chat carries no tag (unset = none); TB_LOG=1 logs one line per rewritten request.
A broken modes file or any error in here lets the request through untouched: this must never take the server down.
"""
import json
import os
import re
import sys
import time

TAG = re.compile(r"\{REASON:([A-Za-z0-9_-]+)\}[ \t]?")
PLAIN = {"xhigh": "xhigh", "high": "high", "low": "low", "off": "none"}   # the API spells off as "none"; the renderer maps it back
PREFIX = {"x": "xhigh", "0": "low", "i": "none"}


def _load():
    try:
        with open(os.environ.get("TB_MODES", ""), encoding="utf-8") as f:
            return json.load(f)["modes"]
    except Exception as e:  # noqa: BLE001
        print(f"tb_filter: no modes loaded ({e}); requests pass through", file=sys.stderr)
        return {}


BUILTIN = _load()
MODES = dict(BUILTIN)          # built-in modes plus our own; rebuilt by refresh() when the custom folder changes

# YOUR OWN MODES: one plain text file per mode in TB_CUSTOM_DIR, named <mode>.md or <mode>.txt
# (letters, digits, - and _; lower-cased). The file's text is the mode; an optional `---` header block is dropped.
# A file with a built-in mode's name replaces that mode. The folder is re-read when a file is added, removed or edited, at most every CUSTOM_CHECK_S seconds, so
# a new mode needs no server restart. Editing a mode in the middle of a chat changes that chat's prefix: one cache miss.
CUSTOM_DIR = os.environ.get("TB_CUSTOM_DIR", "")
CUSTOM_CHECK_S = 2.0
CUSTOM_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_custom_seen = None
_custom_checked = 0.0


def strip_header(text):
    """Drop the optional header a mode file may start with: a `---` line, `key: value` lines (label, group, order,
    hidden: for a client's mode picker; the filter ignores them), and a closing `---` line. No such block = the text is returned unchanged."""
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        return text
    for i in range(1, min(len(lines), 40)):
        if lines[i].strip() == "---":
            return "\n".join(lines[i + 1:])
    return text


def refresh(now=None):
    """Re-read the custom folder if it changed. Never raises: a bad folder leaves the current modes in place."""
    global _custom_seen, _custom_checked
    if not CUSTOM_DIR:
        return
    now = time.monotonic() if now is None else now
    if _custom_seen is not None and now - _custom_checked < CUSTOM_CHECK_S:
        return
    _custom_checked = now
    try:
        seen, found = [], {}
        for entry in sorted(os.scandir(CUSTOM_DIR), key=lambda e: e.name):
            stem, ext = os.path.splitext(entry.name.lower())
            if not entry.is_file() or ext not in (".md", ".txt") or not CUSTOM_NAME.match(stem) or stem in PLAIN:
                continue
            st = entry.stat()
            seen.append((entry.name, st.st_mtime_ns, st.st_size))
            found[stem] = entry.path
        if seen == _custom_seen:
            return
        merged = dict(BUILTIN)
        for stem, path in found.items():
            with open(path, encoding="utf-8") as f:
                text = strip_header(f.read()).strip()
            if text:
                merged[stem] = text + "\n\n"
        MODES.clear()
        MODES.update(merged)
        _custom_seen = seen
        print(f"tb_filter: custom modes now {sorted(found)}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"tb_filter: custom folder not read ({e})", file=sys.stderr)


def resolve(name):
    """-> (mode or None, effort or None, known). `known` False = not a Turbo Brilliance name: leave the text alone."""
    name = name.lower()
    if name in PLAIN:
        return None, PLAIN[name], True
    if name in MODES:
        return name, None, True
    if name[:1] in PREFIX and name[1:] in MODES:
        return name[1:], PREFIX[name[:1]], True
    return None, None, False


def _texts(message):
    """Yield (setter, text) for each text part of a message's content."""
    content = message.get("content")
    if isinstance(content, str):
        def put(v, m=message):
            m["content"] = v
        yield put, content
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                def put(v, p=part):
                    p["text"] = v
                yield put, part["text"]


def rewrite(body, default_mode=None):
    """Apply the mode to a chat-completions body in place. Returns a short note, or None when nothing changed."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    refresh()
    mode = effort = None
    decided = False
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        for put, text in _texts(message):
            found = [m for m in TAG.finditer(text) if resolve(m.group(1))[2]]
            if not found:
                continue
            if not decided:
                mode, effort, _ = resolve(found[0].group(1))
                decided = True
            put(TAG.sub(lambda m: "" if resolve(m.group(1))[2] else m.group(0), text))
    if not decided:
        if not default_mode:
            return None
        mode, effort, known = resolve(default_mode)
        if not known:
            return None
    if effort is not None:
        body["reasoning_effort"] = effort
        ctk = body.get("chat_template_kwargs")
        if isinstance(ctk, dict):
            ctk.pop("reasoning_effort", None)
            ctk.pop("enable_thinking", None)
            ctk.pop("thinking", None)
    if mode is not None:
        text = MODES[mode]
        out = []
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                out.append({"role": "user", "content": text})
            out.append(message)
        body["messages"] = out
    return f"mode={mode} effort={effort}"


class TurboBrilliance:
    """Pure ASGI middleware: buffers the JSON body of chat requests, rewrites it, replays it to the app."""

    def __init__(self, app):
        self.app = app
        self.default_mode = os.environ.get("TB_DEFAULT_MODE") or None
        self.log = os.environ.get("TB_LOG") == "1"

    async def __call__(self, scope, receive, send):
        if (scope.get("type") != "http" or scope.get("method") != "POST"
                or not scope.get("path", "").endswith("/chat/completions") or not (MODES or CUSTOM_DIR)):
            return await self.app(scope, receive, send)
        chunks = []
        while True:
            event = await receive()
            if event["type"] != "http.request":      # client went away before the body arrived
                async def gone(e=event):
                    return e
                return await self.app(scope, gone, send)
            chunks.append(event.get("body", b""))
            if not event.get("more_body"):
                break
        raw = b"".join(chunks)
        try:
            body = json.loads(raw)
            note = rewrite(body, self.default_mode) if isinstance(body, dict) else None
            if note:
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                scope = dict(scope)
                scope["headers"] = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"content-length"]
                scope["headers"].append((b"content-length", str(len(raw)).encode()))
                if self.log:
                    print(f"tb_filter: {note} bytes={len(raw)}", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"tb_filter: left request untouched ({e})", file=sys.stderr)
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)
