"""Build a local-only review page from the outputs of each release stage."""

import json
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parents[1]
review = root / "review"


def player(path, title):
    if not path.is_file():
        return ""
    rel = path.relative_to(review).as_posix()
    return f'<figure><video src="{escape(rel)}" controls loop muted playsinline preload="metadata"></video><figcaption>{escape(title)}</figcaption></figure>'


sections = []
for folder in sorted((review / "preprocessing").glob("*")):
    if not folder.is_dir():
        continue
    content = "".join(
        player(folder / name, title)
        for name, title in [
            ("crop-overlay.mp4", "Source RGB · green detections, red fixed crop"),
            ("crop.mp4", "Fixed crop"),
            ("rgb.mp4", "Training RGB · 480 × 832"),
            ("jkp.mp4", "DWPose input · white body keypoints"),
        ]
    )
    meta = folder / "metadata.json"
    details = ""
    if meta.is_file():
        record = json.loads(meta.read_text())
        details = f"<details><summary>Recorded settings</summary><pre>{escape(json.dumps(record, indent=2))}</pre></details>"
    sections.append(
        f'<section><h2>{escape(folder.name)}</h2><div class="row">{content}</div>{details}</section>'
    )
inputs = {
    "pickup": "S001C001P001R001A006_rgb",
    "throw": "S001C001P001R001A007_rgb",
    "sitting-down": "S001C001P001R001A008_rgb",
}
for output in sorted((review / "inference").glob("*.mp4")):
    inp = review / "inference-inputs" / output.name
    sections.append(
        f'<section><h2>Inference · {escape(output.stem)}</h2><div class="row">'
        + player(inp, "Input keypoints")
        + player(output, "Generated RGB · trained step-3000 adapter")
        + "</div></section>"
    )
latent_root = review / ("latents-production" if (review / "latents-production").is_dir() else "latents")
for branch in ("decoded_videos", "decoded_reference_videos"):
    videos = list((latent_root / branch).rglob("*.mp4"))
    if videos:
        sections.append(
            f'<section><h2>Latent round trip · {escape(branch)}</h2><div class="row">'
            + "".join(player(p, str(p.relative_to(latent_root / branch))) for p in videos)
            + "</div></section>"
        )
public = review / "public-example"
if (public / "two-people.mp4").is_file():
    sections.append(
        '<section><h2>Public example · two people</h2><div class="row">'
        + player(public / "input.mp4", "Published input (full length)")
        + player(public / "two-people.mp4", "Generated RGB (81-frame setup check)")
        + "</div></section>"
    )
training = review / "training-smoke"
if training.is_dir():
    logs = "\n".join(str(p.relative_to(training)) for p in sorted(training.rglob("*")) if p.is_file())
    sections.append(
        "<section><h2>Training smoke test</h2><p>Three optimizer steps. This verifies the pipeline; it is not a quality model.</p>"
        + player(training / "sample.mp4", "Reloaded step-3 adapter · generated sample")
        + "<pre>"
        + escape(logs)
        + "</pre></section>"
    )
page = (
    """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>RBI release review</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1280px;margin:40px auto;padding:0 24px;color:#222;background:#fafafa}h1{font-size:30px}h2{font-size:20px}section{border-top:1px solid #ddd;padding:24px 0}.row{display:flex;gap:16px;align-items:start;flex-wrap:wrap}figure{margin:0;flex:1;min-width:200px;max-width:600px}video{width:100%;height:380px;object-fit:contain;background:#111}figcaption{font-size:13px;color:#555;margin-top:8px}pre{white-space:pre-wrap;word-break:break-all;font-size:12px;background:#eee;padding:16px}button{padding:8px 14px;margin-right:8px}details{margin:16px 0}
</style><h1>Recognition-by-Imagination · release review</h1><p>Local review artifacts. Check that the crop preserves the whole action, the keypoints align with the RGB, and generated motion follows the input.</p><p><button id="play">Play all</button><button id="pause">Pause all</button><button id="reset">Restart all</button></p>"""
    + "".join(sections)
    + """<script>const vs=[...document.querySelectorAll('video')];document.querySelector('#play').onclick=()=>vs.forEach(v=>v.play().catch(()=>{}));document.querySelector('#pause').onclick=()=>vs.forEach(v=>v.pause());document.querySelector('#reset').onclick=()=>vs.forEach(v=>{v.currentTime=0;});</script></html>"""
)
(review / "index.html").write_text(page)
print(review / "index.html")
