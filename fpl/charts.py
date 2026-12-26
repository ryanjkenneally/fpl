"""Charts drawn as SVG in plain Python. Hover details use CSS, so there is no JavaScript."""
from html import escape


def weekly_points(weeks, link):
    """A column per gameweek, with the average manager's score marked across it."""
    W, H, L, R, T, B = 960, 250, 34, 6, 46, 26
    top = max([w["points"] for w in weeks] + [w["average"] or 0 for w in weeks] + [60])
    top = int(-(-top // 20) * 20)
    slot = (W - L - R) / 38
    y = lambda v: T + (H - T - B) * (1 - max(v, 0) / top)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" '
           'aria-label="Points in each gameweek against the average manager">']
    for v in range(0, top + 1, 40 if top > 100 else 20):
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="tick" x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    for w in weeks:
        x = L + (w["gw"] - 1) * slot
        bw, h = slot - 8, y(0) - y(w["points"])
        r = min(4, h)
        kind = "" if w["real"] else " projected"
        bar = (f'M{x + 4:.1f},{y(0):.1f}v{-(h - r):.1f}q0,{-r} {r},{-r}h{bw - 2 * r:.1f}'
               f'q{r},0 {r},{r}v{h - r:.1f}z')
        avg = "" if not w["average"] else (
            f'<line class="avg" x1="{x + 1:.1f}" x2="{x + slot - 1:.1f}" '
            f'y1="{y(w["average"]):.1f}" y2="{y(w["average"]):.1f}"/>')
        num = f'{w["points"]:.0f}'
        tip = [f'GW{w["gw"]}: {num} ' + ("points" if w["real"] else "expected")]
        if w["average"]:
            tip.append(f'average {w["average"]:.0f}')
        if w["chip_name"]:
            tip.append(w["chip_name"])
        text = escape(" · ".join(tip))
        tw = len(text) * 6.9 + 20
        tx = min(max(x + slot / 2 - tw / 2, L), W - R - tw)
        label = "" if w["gw"] % 2 == 0 else (
            f'<text class="tick" x="{x + slot / 2:.1f}" y="{H - 8}" text-anchor="middle">{w["gw"]}</text>')
        chip = "" if not w["chip"] else (
            f'<circle class="chipdot" cx="{x + slot / 2:.1f}" cy="{y(max(w["points"], w["average"] or 0)) - 10:.1f}" r="4"/>')
        out.append(
            f'<a href="{escape(link(w["gw"]))}" class="week" aria-label="{text}">'
            f'<rect class="hit" x="{x:.1f}" y="{T}" width="{slot:.1f}" height="{H - T}"/>'
            f'<path class="bar{kind}" d="{bar}"/>{avg}{chip}{label}'
            f'<g class="tip"><rect x="{tx:.1f}" y="4" width="{tw:.1f}" height="26" rx="5"/>'
            f'<text x="{tx + tw / 2:.1f}" y="21" text-anchor="middle">{text}</text></g></a>')
    return "".join(out) + "</svg>"
