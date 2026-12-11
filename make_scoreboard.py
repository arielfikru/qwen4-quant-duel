"""Render results/scoreboard.png (and .html) from results/summary.json.

    uv run --no-project --with playwright python3 make_scoreboard.py
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).parent
S = json.loads((ROOT / "results/summary.json").read_text())

COLS = [  # (arm, top line, bottom line)
    ("gemma4-12b-q4km", "Gemma 4 12B", "Q4_K_M"),
    ("qwen4-q3-k-xl", "Qwen4 35B, Q3", "Q3_K_XL"),
    ("qwen4-iq3-s", "Qwen4 35B, Q3", "IQ3_S"),
    ("qwen4-iq3-xxs", "Qwen4 35B, Q3", "IQ3_XXS"),
    ("qwen4-q2-k-xl", "Qwen4 35B, Q2", "Q2_K_XL"),
    ("qwen4-iq2-m", "Qwen4 35B, Q2", "IQ2_M"),
    ("qwen4-iq2-s", "Qwen4 35B, Q2", "IQ2_S"),
    ("qwen4-iq2-xs", "Qwen4 35B, Q2", "IQ2_XS"),
    ("qwen4-iq2-xxs", "Qwen4 35B, Q2", "IQ2_XXS"),
    ("qwen4-iq1-m", "Qwen4 35B, Q1", "IQ1_M"),
    ("qwen4-iq1-s", "Qwen4 35B, Q1", "IQ1_S"),
    ("strata-compact", "Qwen4 35B, Strata", "Compact"),
]
FEATURED = "gemma4-12b-q4km"


def acc(track):
    return lambda s: round(s["acc"][track] * 100, 1)


def mtp(s):
    m = s.get("speed_mtp") or {}
    return m.get("tok_s_median")


def vram(s):
    return round(int(str(s["vram_after_load_mib"]).split(",")[0]) / 1024, 1)


VERDICT = {"no clear difference": "tie", "dense better": "loses", "low-bit better": "wins"}


def verdict(s):
    v = s.get("vs", {}).get(FEATURED)
    return VERDICT.get(v["verdict"], v["verdict"]) if v else None


ROWS = [  # (name, subtitle, getter, best: max|min|None, format)
    ("Average", "Mean of the 6 tracks below", lambda s: round(s["score"] * 100, 1), "max", "{:.1f}"),
    ("MATH-500 L4-5", "Competition math, 150", acc("math"), "max", "{:.1f}%"),
    ("MMLU-Pro", "Hard knowledge, 300", acc("mmlupro"), "max", "{:.1f}%"),
    ("IndoMMLU", "Indonesian school exams, 300", acc("indommlu"), "max", "{:.1f}%"),
    ("GPQA Diamond", "Graduate-level science, 198", acc("gpqa"), "max", "{:.1f}%"),
    ("LiveCodeBench", "Coding, tests executed, 175", acc("lcb"), "max", "{:.1f}%"),
    ("BFCL v3", "Tool calling, 400", acc("tools"), "max", "{:.1f}%"),
    ("vs Gemma 4 12B Q4", "Paired bootstrap, 95% CI", verdict, None, "{}"),
    ("Speed", "tok/s, one stream, A10G", lambda s: s["speed_plain"]["tok_s_median"], "max", "{:.0f}"),
    ("Speed + MTP", "tok/s, MTP draft 2", mtp, "max", "{:.0f}"),
    ("VRAM", "GB used, 24 GB card", vram, None, "{:.1f}"),
]


def cell_html(arm, row):
    name, _, get, best, fmt = row
    s = S[arm]
    v = get(s)
    vals = [get(S[a]) for a, _, _ in COLS]
    nums = [x for x in vals if isinstance(x, (int, float))]
    cls = []
    if best and isinstance(v, (int, float)) and nums and v == (max(nums) if best == "max" else min(nums)):
        cls.append("win-feat" if arm == FEATURED else "win")
    if v is None:
        text = "baseline" if (name.startswith("vs") and arm == FEATURED) else "–"
        cls.append("muted")
    else:
        text = fmt.format(v)
        if name.startswith("vs"):
            cls.append("v-" + text)
    return f'<td class="{" ".join(cls)}">{text}</td>'


head = "".join(f"<th><span>{t}</span>{b}</th>" for _, t, b in COLS)
body = ""
for i, r in enumerate(ROWS):
    sep = ' class="gap"' if r[0] == "Speed" else ""
    tds = "".join(cell_html(a, r) for a, _, _ in COLS)
    body += f'<tr{sep}><th class="row"><b>{r[0]}</b><i>{r[1]}</i></th>{tds}</tr>\n'

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Qwen4 low-bit vs Gemma 4 12B Q4</title>
<style>
* {{ box-sizing: border-box; margin: 0; }}
body {{ background: #000; color: #f2f2f2; font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; padding: 24px 28px 20px; }}
table {{ border-collapse: collapse; }}
th, td {{ text-align: left; vertical-align: middle; }}
thead th {{ font-size: 19px; font-weight: 600; padding: 18px 14px 18px; border-bottom: 1px solid #262626; white-space: nowrap; }}
thead th span {{ display: block; font-size: 14px; font-weight: 400; color: #a3a3a3; margin-bottom: 4px; }}
thead th:first-child {{ font-size: 21px; padding-left: 20px; vertical-align: bottom; }}
td {{ font-size: 22px; font-weight: 500; padding: 0 14px; width: 132px; border-bottom: 1px solid #1c1c1c; font-variant-numeric: tabular-nums; }}
th.row {{ padding: 16px 20px; width: 330px; border-bottom: 1px solid #1c1c1c; }}
th.row b {{ display: block; font-size: 21px; font-weight: 600; }}
th.row i {{ display: block; font-size: 15px; font-weight: 500; color: #bdbdbd; margin-top: 6px; }}
td.win-feat {{ background: #1f3a73; }}
td.win {{ background: #333; }}
td.muted {{ color: #7a7a7a; }}
td.v-loses {{ color: #ff8a80; }}
td.v-tie {{ color: #d6d6d6; }}
td.v-wins {{ color: #8fd19e; }}
tr.gap th, tr.gap td {{ border-top: 2px solid #3a3a3a; }}
.foot {{ color: #8c8c8c; font-size: 14px; margin-top: 14px; padding-left: 20px; }}
</style></head><body>
<table><thead><tr><th>Benchmark</th>{head}</tr></thead><tbody>
{body}</tbody></table>
<p class="foot">llama.cpp on one A10G 24 GB, greedy, thinking off, same 1,523 items for every model. Highlight = best in row. Data and scripts: github.com/arielfikru/qwen4-quant-duel</p>
</body></html>"""

out = ROOT / "results/scoreboard.html"
out.write_text(html)

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None)  # run `playwright install chromium` first, or set CHROME
    pg = b.new_page(viewport={"width": 2200, "height": 900}, device_scale_factor=1)
    pg.goto(out.resolve().as_uri())
    w = pg.evaluate("document.querySelector('table').getBoundingClientRect().right + 28")
    h = pg.evaluate("document.body.scrollHeight")
    pg.set_viewport_size({"width": int(w), "height": int(h)})
    pg.screenshot(path=str(ROOT / "results/scoreboard.png"), full_page=True)
    b.close()
print("wrote results/scoreboard.png")
