"""Build the static GitHub Pages edition from the local reference demo."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import demo

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
OUT = ROOT / "docs"
REPO = "https://github.com/xxsteven69xx/codec-lab"


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    data = demo.evidence()
    records = set(data) | {"folio-train"}
    for model in demo.library()["models"].values():
        key = model["memory"]["evidence"]
        records.update((key, key.removesuffix("hardware") + "dense"))
    for key in sorted(records):
        name = key + ".jsonl"
        shutil.copyfile(ROOT / "results" / name, OUT / "results" / name)
    extra = json.loads((ROOT / "models/learned.json").read_text())
    info = dict(backend="numpy", examples=demo.examples(), hevc=True,
                filters=dict(**demo.FILTERS, learned=extra["taps"]),
                stories=demo.library(), evidence=data, story=False, folio=False)
    (OUT / "info.json").write_text(json.dumps(info, separators=(",", ":"), allow_nan=False))
    for filename in ("app.js", "worker.js", "pages.js"):
        shutil.copyfile(WEB / filename, OUT / filename)
    for filename in ("LICENSE", "THIRD_PARTY.md"):
        shutil.copyfile(ROOT / filename, OUT / filename)
    shutil.copytree(WEB / "fonts", OUT / "fonts", dirs_exist_ok=True)
    shutil.copytree(ROOT / "licenses", OUT / "licenses", dirs_exist_ok=True)
    html = (WEB / "index.html").read_text()
    html = html.replace('href="/app.css"', 'href="./app.css"')
    html = html.replace('<script defer src="/app.js">', '<script defer src="./pages.js"></script>\n  <script defer src="./app.js">')
    html = html.replace('Connecting…', 'Browser · CPU')
    html = html.replace('</head>', '''  <meta name="description" content="Draw a digit, tune an AV1 filter and inspect the arithmetic. See how NVIDIA video engines reached 97.95% on MNIST.">
  <meta property="og:title" content="Codec Lab · Training neural networks with video engines">
  <meta property="og:description" content="Try the browser demo, inspect H.264 dot products and compare NVENC, NVDEC and CUDA on an RTX 4070 Ti.">
</head>''')
    html = html.replace("Draw a digit or try a sample. See how AV1 changes the prediction.",
                        'Draw a digit or try a sample. The model runs in your browser. '
                        f'<a href="{REPO}">Code and weights ↗</a>')
    html = html.replace('id="mode-line">Codec Lab', 'id="mode-line">NumPy reference · loading…')
    html = html.replace('<a href="#results">See recorded runs ↗</a>',
                        f'<a href="{REPO}/blob/main/LICENSE">MITNC-1.0</a><a href="{REPO}">GitHub ↗</a>')
    html = html.replace("Start with random weights. Watch the encoder compute gradients and the decoder update a weight.",
                        "Follow a recorded run from random weights. NVENC computed gradients and NVDEC updated the weights.")
    html = html.replace("<h2>Fresh run</h2>", "<h2>Recorded training</h2>")
    html = html.replace('<label>Steps<select id="steps">', '<label>Steps<select id="steps" disabled>')
    html = html.replace('id="train-seed"', 'id="train-seed" disabled')
    html = html.replace('Start training</button>', 'GPU required</button>')
    html = html.replace('<div class="row"><button id="train"', '<div class="row" hidden><button id="train"')
    html = html.replace('<p class="status" id="train-state"', f'<a href="{REPO}#start-or-verify">Run on your hardware ↗</a><p class="status" id="train-state"')
    (OUT / "index.html").write_text(html)
    for source, before, after in [(WEB / "app.css", 'url("/tokens.css")', 'url("./tokens.css")'),
                                  (ROOT / "tokens.css", "url(/fonts/", "url(./fonts/")]:
        (OUT / source.name).write_text(source.read_text().replace(before, after))
    files = ["LICENSE", "THIRD_PARTY.md", "models/learned.json"]
    files += [f"tools/{name}.py" for name in ("reference", "corpus", "codec", "digits", "templates", "av1_tile")]
    files += [f"models/{name}.npz" for name in ("mnist", "robust", "video", "tricodec", "textnet")]
    files += [f"licenses/{name}.txt" for name in ("libaom", "libaom-patents", "tinygrad")]
    with ZipFile(OUT / "engine.zip", "w") as z:
        for name in sorted(files):
            z.writestr(ZipInfo(name, date_time=(2026, 12, 24, 0, 0, 0)),
                       (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    print(f"Built {OUT} with {len(records)} evidence files.")


if __name__ == "__main__":
    main()
