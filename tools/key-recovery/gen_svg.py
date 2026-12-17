"""Build the animated key-recovery SVG (light and dark) from cpa.py output.

Each of the 16 cells shows the attack's best guess for one byte of the AES-128
last round key at a given number of traces. Nothing is simulated: every frame
is a row of the replayed attack.

Usage: gen_svg.py <cpa.json> <out_dir> [pause_at_seconds]
"""
import json
import sys

src, out_dir = sys.argv[1], sys.argv[2]
pause_at = float(sys.argv[3]) if len(sys.argv) > 3 else None  # debug: freeze a frame

d = json.load(open(src))
steps, guesses, k10, total = d["steps"], d["guesses"], d["k10"], d["n_traces"]

# Fine steps while most bytes settle, coarser afterwards.
frames = [n for n in steps if n <= 2000 or (n <= 11000 and n % 250 == 0) or n % 1000 == 0]
idx = [steps.index(n) for n in frames]
FRAME_S, HOLD_S = 0.12, 4.0
T = len(frames) * FRAME_S + HOLD_S


def pct(i):
    return f"{100 * i * FRAME_S / T:.3f}".rstrip("0").rstrip(".") + "%"


THEMES = {
    # surface is GitHub's page background; inks and status green from the chart palette
    "light": dict(ink="#191919", ink2="#666666", line="#d0d0d0", track="#e7e7e7", good="#0aac23"),
    "dark": dict(ink="#efefef", ink2="#9c9c9c", line="#444444", track="#303030", good="#0aac23"),
}

W, PAD, CELL_W, CELL_H, GAP, CELL_Y = 840, 8, 44, 56, 8, 46
H = 134
keyframes, body = [], []
kid = 0


def run(first, last, inner):
    """Wrap `inner` so it is visible from frame `first` up to (not incl.) frame `last`."""
    global kid
    start, end = first == 0, last is None
    cls = "r e" if end else "r"
    if start and end:
        return f"<g>{inner}</g>"
    kid += 1
    name = f"k{kid}"
    if start:
        kf = f"0%{{opacity:1}}{pct(last)}{{opacity:0}}"
    elif end:
        kf = f"0%{{opacity:0}}{pct(first)},100%{{opacity:1}}"
    else:
        kf = f"0%{{opacity:0}}{pct(first)}{{opacity:1}}{pct(last)}{{opacity:0}}"
    keyframes.append(f"@keyframes {name}{{{kf}}}")
    return f'<g class="{cls}" style="animation-name:{name}">{inner}</g>'


# Counter: one group per frame.
for i, (n, s) in enumerate(zip(frames, idx)):
    right = sum(guesses[b][s] == k10[b] for b in range(16))
    inner = (
        f'<text class="n" x="{PAD}" y="20">{n:,} traces</text>'
        f'<text class="m" x="{W - PAD}" y="20" text-anchor="end">{right} of 16 key bytes right</text>'
    )
    body.append(run(i, i + 1 if i + 1 < len(frames) else None, inner))

# Progress bar: three linear segments in traces-per-frame, so four keyframes.
marks = [0, frames.index(2000), frames.index(11000), len(frames) - 1]
bar_kf = "".join(f"{pct(i)}{{transform:scaleX({frames[i] / total:.4f})}}" for i in marks)
keyframes.append(f"@keyframes bar{{{bar_kf}100%{{transform:scaleX(1)}}}}")
body.append(f'<rect class="t" x="{PAD}" y="30" width="{W - 2 * PAD}" height="4" rx="2"/>')
body.append(f'<rect class="b" x="{PAD}" y="30" width="{W - 2 * PAD}" height="4" rx="2"/>')

# Cells: one group per run of identical guesses.
for b in range(16):
    x = PAD + b * (CELL_W + GAP)
    cx, cy = x + CELL_W / 2, CELL_Y + CELL_H / 2 + 7
    body.append(f'<rect class="c" x="{x + 0.5}" y="{CELL_Y + 0.5}" width="{CELL_W - 1}" height="{CELL_H - 1}" rx="6"/>')
    seq = [guesses[b][s] for s in idx]
    i = 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        v = seq[i]
        if v == k10[b]:  # right: heavier border, bottom bar and bold text, not colour alone
            inner = (
                f'<rect class="g" x="{x + 1}" y="{CELL_Y + 1}" width="{CELL_W - 2}" height="{CELL_H - 2}" rx="6"/>'
                f'<rect class="u" x="{x + 8}" y="{CELL_Y + CELL_H - 10}" width="{CELL_W - 16}" height="4" rx="2"/>'
                f'<text class="y" x="{cx}" y="{cy - 3}">{v:02X}</text>'
            )
        else:
            inner = f'<text class="x" x="{cx}" y="{cy}">{v:02X}</text>'
        body.append(run(i, j if j < len(seq) else None, inner))
        i = j

body.append(f'<text class="m s" x="{PAD}" y="124">AES-128 last round key: best guess for each byte as EM traces accumulate</text>')

for theme, c in THEMES.items():
    pause = f"animation-play-state:paused;animation-delay:-{pause_at}s;" if pause_at is not None else ""
    css = (
        "text{font-family:ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,'Liberation Mono',monospace}"
        f".n{{font-size:14px;font-weight:600;fill:{c['ink']}}}"
        f".m{{font-size:13px;fill:{c['ink2']}}}.s{{font-size:11px}}"
        f".x,.y{{font-size:20px;text-anchor:middle}}.x{{fill:{c['ink2']}}}.y{{fill:{c['ink']};font-weight:700}}"
        f".c{{fill:none;stroke:{c['line']}}}.g{{fill:none;stroke:{c['good']};stroke-width:2}}.u{{fill:{c['good']}}}"
        f".t{{fill:{c['track']}}}"
        f".b{{fill:{c['ink2']};transform-box:fill-box;transform-origin:left;animation:bar {T:.2f}s linear infinite;{pause}}}"
        f".r{{opacity:0;animation:{T:.2f}s step-end infinite;{pause}}}"
        "@media (prefers-reduced-motion:reduce){.r{animation:none}.e{opacity:1}.b{animation:none}}"
        + "".join(keyframes)
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">'
        '<title id="t">AES-128 key recovery by correlation power analysis</title>'
        f'<desc id="d">Sixteen cells show the best guess for each byte of the last round key as the number of '
        f'electromagnetic traces grows from {frames[0]} to {total:,}. All sixteen bytes are right at the end.</desc>'
        f"<style>{css}</style>{''.join(body)}</svg>\n"
    )
    suffix = "" if pause_at is None else f"-paused-{pause_at:g}"
    path = f"{out_dir}/key-recovery-{theme}{suffix}.svg"
    open(path, "w").write(svg)
    print(path, len(svg), "bytes")

print(f"frames={len(frames)} duration={T:.2f}s runs={kid}")
