"""Extract the Turbo Brilliance mode texts from DavidAU's chat_template.jinja into modes.json for serve/tb_filter.py.
The template is DavidAU's and marked all rights reserved: download it from his repo yourself, and keep modes.json on
your own server. Do not publish either file.
For each mode it renders `{REASON:<mode>} hi` and keeps the block the template emits before the user message.
  python extract_modes.py chat_template.jinja modes.json"""
import json, re, sys, jinja2
src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", open(sys.argv[1], encoding="utf-8").read())
env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
def _raise(m): raise Exception(m)
env.globals["raise_exception"] = _raise
tpl = env.from_string(src)
mods = []
for m in re.findall(r"'([^']+)'", re.search(r"reason_mods = \[(.*?)\]", src, re.S).group(1)):
    if m not in mods: mods.append(m)
PLAIN = {"off", "high", "xhigh", "low"}          # Qwen 4's own effort names: no text, effort only
out, skipped = {}, []
for mode in mods:
    if mode in PLAIN: continue
    text = tpl.render(messages=[{"role": "user", "content": "{REASON:%s} hi" % mode}], add_generation_prompt=True, tools=None)
    blocks = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, re.S)
    if len(blocks) == 2 and blocks[1].strip() == "hi" and len(blocks[0]) > 200:
        out[mode] = blocks[0]
    else:
        skipped.append((mode, [len(b) for b in blocks]))
json.dump({"source": "DavidAU Qwen4-35B-A3B-Heavy-Deckard Turbo-Brilliance 2.0 chat_template.jinja (all rights reserved)", "modes": out},
          open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print(len(out), "modes written;", "skipped:", skipped)
print("sizes:", ", ".join(f"{k}={len(v)}" for k, v in sorted(out.items(), key=lambda kv: len(kv[1]))))
