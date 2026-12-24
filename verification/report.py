"""Build local, offline figures and videos from one researcher's recorded trial."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def movie(source):
    import imageio_ffmpeg as ffmpeg

    dest = source.with_suffix(".mp4")
    with Image.open(source) as frames:
        output_size = tuple(v + v % 2 for v in frames.size)
        encoder = ffmpeg.write_frames(
            str(dest),
            output_size,
            codec="libx264",
            fps=25,
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            output_params=["-movflags", "+faststart"],
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
        encoder.send(None)
        try:
            for i in range(frames.n_frames):
                frames.seek(i)
                rgb = Image.new("RGB", output_size, "white")
                rgb.paste(frames.convert("RGB"))
                raw = rgb.tobytes()
                for _ in range(max(1, round(frames.info.get("duration", 80) / 40))):
                    encoder.send(raw)
        finally:
            encoder.close()
    if not dest.exists() or dest.stat().st_size < 100:
        raise RuntimeError(f"MP4 encoding failed for {source.name}")
    return dest.name


def chart(title, lines, unit, filename):
    colors = ["#09685F", "#9D5223"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="300" viewBox="0 0 720 300">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#14283C">',
        f'<text x="20" y="30" font-size="19" font-weight="bold">{title}</text>',
    ]
    top = 100 if unit == "%" else max(max(v) for _, v in lines) * 1.12 or 1
    for f in (0, 0.25, 0.5, 0.75, 1):
        y = 234 - 154 * f
        x = 87 + 597 * f
        svg.extend(
            [
                f'<path d="M87 {y}H684M{x} 80V234" stroke="#E4EAEC"/>',
                f'<text x="77" y="{y + 4}" font-size="12" text-anchor="end">{top * f:.3g}{unit}</text>',
                f'<text x="{x}" y="253" font-size="12" text-anchor="middle">{100 * f:.0f}%</text>',
            ]
        )
    for j, (label, values) in enumerate(lines):
        points = []
        last = 234.0
        for i, v in enumerate(values):
            fraction = i / (len(values) - 1) if unit == "%" else (i + 1) / len(values)
            x = 87 + 597 * fraction
            y = 234 - 154 * v / top
            if unit == "%" and i:
                points.append(f"{x:.2f},{last:.2f}")
            points.append(f"{x:.2f},{y:.2f}")
            last = y
        svg.append(
            f'<text x="{87 + 295 * j}" y="57" font-size="14" fill="{colors[j]}">{label}</text>'
        )
        svg.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[j]}" stroke-width="2.1"/>'
        )
    svg.append(
        '<text x="385" y="283" font-size="13" text-anchor="middle">Action budget used</text></g></svg>'
    )
    filename.write_text("\n".join(svg), encoding="utf8")


def export(out):
    out = Path(out)
    panel = json.loads((out / "panel.json").read_bytes())
    k = panel["environment"]
    n = panel["steps"]
    widths = {"pusht": 2, "ant": 8, "fourroom": 2, "cube": 5}
    pairs = panel["pairs"]
    if (
        k not in widths
        or not 1 <= len(pairs) <= 150
        or not all(
            type(s) is int and s in (42, 43, 44) and type(i) is int and 0 <= i < 50
            for s, i in pairs
        )
    ):
        raise ValueError("invalid experiment panel")
    if (
        type(n) is not int
        or n not in (30, 90, 210, 350)
        or len(set(map(tuple, pairs))) != len(pairs)
    ):
        raise ValueError("invalid budget or duplicate episode")
    rows = []
    series = []
    calls = []
    listing = []
    chunks = {}
    for s, i in panel["pairs"]:
        prefix = f"{k}-{s}-{i}"
        chunk = chunks.get(s, 0)
        chunks[s] = chunk + 1
        data = json.loads(
            (
                out / f"seed-{s}/chunks/tasks_{chunk:03d}-{chunk + 1:03d}.json"
            ).read_bytes()
        )
        ok = bool(data["episode_successes"][0])
        step = int(data["steps_to_success"][0]) if ok else None
        record = json.loads((out / (prefix + ".json")).read_bytes())
        times = np.asarray(record["samples"], dtype=float)
        if (
            times.shape != (n, 2)
            or not np.isfinite(times).all()
            or (times < 0).any()
            or (step is not None and not 1 <= step <= n)
        ):
            raise ValueError("invalid trial data")
        actions = np.asarray(record["actions"], dtype=np.float32)
        if (
            actions.shape != (n, widths[k])
            or not np.isfinite(actions).all()
            or (abs(actions) > 1).any()
        ):
            raise ValueError("invalid actions")
        for t, (a, b) in enumerate(times, 1):
            calls.append([s, i, t, a, b, *actions[t - 1].tolist()])
        series.append(times)
        video = movie(out / (prefix + ".webp"))
        rows.append([s, i, int(ok), step, n, float(data["evaluation_time"]), video])
        listing.append(
            f"<tr><td>{s}</td><td>{i}</td><td>{step or 'Miss'}</td>"
            f'<td><a href="{video}">MP4</a> · <a href="{prefix}.webp">Animation</a></td></tr>'
        )
    for stem, names, items in [
        ("episodes", "seed task success first budget evaluator_seconds video", rows),
        (
            "actions",
            "seed task step controller_ms roundtrip_ms "
            + " ".join(f"action_{d}" for d in range(widths[k])),
            calls,
        ),
    ]:
        with (out / (stem + ".csv")).open("w", encoding="utf-8", newline="") as file:
            table = csv.writer(file)
            table.writerow(names.split())
            table.writerows(items)
    lat = np.stack(series)
    rate = [
        100 * sum(r[3] is not None and r[3] <= t for r in rows) / len(rows)
        for t in range(n + 1)
    ]
    chart(
        "First success", [("Share reaching the goal", rate)], "%", out / "success.svg"
    )
    chart(
        "Median latency by action step",
        [
            (name, np.median(lat[:, :, j], axis=0))
            for j, name in enumerate(("SenSa controller", "Client round trip"))
        ],
        " ms",
        out / "latency.svg",
    )
    summary = dict(
        environment=k,
        episodes=len(rows),
        goals=sum(r[2] for r in rows),
        calls=len(calls),
        latency_ms={
            name: dict(
                zip(
                    ("median", "p95", "p99"),
                    np.percentile(lat[:, :, j], [50, 95, 99]).tolist(),
                )
            )
            for j, name in enumerate(("controller", "roundtrip"))
        },
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SenSa · Experimental results</title>
<style>body{{max-width:1020px;margin:4vw auto;padding:0 18px;font:16px/1.5 system-ui;color:#14283c}}
a{{color:#09685f}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(390px,100%),1fr))}}
img{{width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:.6em;border-bottom:1px solid #dfe6e9}}
video{{display:block;max-width:100%;margin:1em auto}}p{{max-width:77ch}}</style>
<h1>SenSa · {k}</h1><h2>{summary["goals"]} of {len(rows)} goals reached</h2>
<p>{len(calls):,} actions. Median controller time {summary["latency_ms"]["controller"]["median"]:.3f} ms.
Median round trip {summary["latency_ms"]["roundtrip"]["median"]:.3f} ms.
Controller time comes from the service. Round trips include communication.</p>
<p><a href="episodes.csv">Episodes</a> · <a href="actions.csv">Per-action measurements</a> ·
<a href="summary.json">Summary</a> · <a href="experiment.json">Experiment record</a> ·
<a href="service.json">Service signature</a> · <a href="receipt.json">File hashes</a></p>
<section><img alt="Cumulative success" src="success.svg"><img alt="Latencies" src="latency.svg"></section>
<video controls playsinline preload="metadata" src="{rows[0][-1]}"></video>
<p>The player shows the first episode. Select any other recording below. Playback speed is for display.</p>
<table><thead><tr><th>Seed</th><th>Task</th><th>First success</th><th>Recording</th></tr></thead>
<tbody>{"".join(listing)}</tbody></table></html>"""
    (out / "index.html").write_text(page, encoding="utf8")
    print("Local results", out / "index.html")


if __name__ == "__main__":
    import sys

    export(Path(sys.argv[1]))
