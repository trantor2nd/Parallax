"""Build a sleek self-contained local HTML video gallery (`index.html`) for all exported MP4 videos."""
from __future__ import annotations

import json
from pathlib import Path


def build_gallery(videos_root: Path) -> Path:
    manifest_path = videos_root / "manifest.json"
    items: list[dict] = []
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        for it in raw:
            rel = str(it["file"]).replace("\\", "/")
            if (videos_root / rel).is_file():
                items.append({**it, "file": rel})

    # Fallback: pick up any local .mp4 not yet in manifest.json
    known = {it["file"] for it in items}
    for mp4 in sorted(videos_root.rglob("*.mp4")):
        rel = mp4.relative_to(videos_root).as_posix()
        if rel not in known:
            folder = mp4.parent.name
            bench = {
                "libero_pro_v3_holdfix": "LIBERO-PRO-v3-HoldFix",
                "libero_pro": "LIBERO-PRO",
                "libero_standard": "LIBERO",
                "rmbench": "RMBench",
                "robotwin2": "RoboTwin2",
            }.get(folder, folder)
            items.append({
                "file": rel,
                "benchmark": bench,
                "suite": folder,
                "task": mp4.stem,
                "instruction": mp4.stem.replace("_", " "),
                "success": mp4.stem.endswith("_OK"),
                "steps": 0,
                "skills": 0,
            })

    # Sort successes first inside each benchmark for quick inspection
    bench_order = {"LIBERO-PRO-v3-HoldFix": 0, "LIBERO-PRO": 1, "RMBench": 2, "RoboTwin2": 3, "LIBERO": 4}
    items.sort(key=lambda x: (bench_order.get(x["benchmark"], 9), not x["success"], x["file"]))

    data_json = json.dumps(items, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ICL_harness — All Task Execution Videos</title>
<style>
  :root {{ --bg:#0e1217; --card:#171d26; --border:#273142; --fg:#e8eef6; --muted:#95a5bd; --ok:#2ecc71; --fail:#f39c12; --accent:#4da3ff; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ position:sticky; top:0; z-index:10; background:rgba(14,18,23,0.95); backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:14px 22px; }}
  h1 {{ margin:0 0 8px 0; font-size:20px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  button {{ background:#1f2836; color:var(--fg); border:1px solid var(--border); padding:6px 12px; border-radius:8px; cursor:pointer; font-size:13px; }}
  button.active {{ background:var(--accent); color:#0b1017; border-color:var(--accent); font-weight:600; }}
  input {{ background:#121720; color:var(--fg); border:1px solid var(--border); padding:6px 10px; border-radius:8px; font-size:13px; min-width:220px; }}
  .stats {{ margin-left:auto; color:var(--muted); font-size:13px; }}
  main {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(360px, 1fr)); gap:16px; padding:18px 22px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; display:flex; flex-direction:column; }}
  .card video {{ width:100%; background:#000; display:block; aspect-ratio:2/1; object-fit:contain; }}
  .meta {{ padding:10px 12px; display:flex; flex-direction:column; gap:5px; }}
  .row {{ display:flex; align-items:center; justify-content:space-between; gap:8px; }}
  .title {{ font-weight:600; font-size:14px; }}
  .badge {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px; color:#0b1017; }}
  .badge.ok {{ background:var(--ok); }}
  .badge.fail {{ background:var(--fail); }}
  .instr {{ font-size:12px; color:var(--muted); line-height:1.35; }}
  .foot {{ font-size:11px; color:#7c8da6; display:flex; justify-content:space-between; }}
</style>
</head>
<body>
<header>
  <h1>ICL_harness — Execution Video Gallery (Zero-Leakage Real2Sim-3D)</h1>
  <div class="controls">
    <button class="active" data-bench="ALL">All</button>
    <button data-bench="LIBERO-PRO-v3-HoldFix">LIBERO-PRO (HoldFix v3)</button>
    <button data-bench="LIBERO-PRO">LIBERO-PRO (Before)</button>
    <button data-bench="RMBench">RMBench</button>
    <button data-bench="RoboTwin2">RoboTwin 2.0</button>
    <button data-bench="LIBERO">LIBERO Standard</button>
    <button id="onlyOkBtn">Success Only</button>
    <input id="searchBox" placeholder="Filter by task / instruction..." />
    <span class="stats" id="stats"></span>
  </div>
</header>
<main id="grid"></main>
<script>
const ITEMS = {data_json};
let curBench = "ALL";
let onlyOk = false;
let query = "";

function render() {{
  const grid = document.getElementById("grid");
  const q = query.trim().toLowerCase();
  const list = ITEMS.filter(it => {{
    if (curBench !== "ALL" && it.benchmark !== curBench) return false;
    if (onlyOk && !it.success) return false;
    if (q && !(it.file + " " + it.suite + " " + it.task + " " + it.instruction).toLowerCase().includes(q)) return false;
    return true;
  }});
  const okCount = list.filter(x => x.success).length;
  document.getElementById("stats").textContent = `Showing ${{list.length}} / ${{ITEMS.length}} videos (${{okCount}} official success)`;
  grid.innerHTML = list.map(it => `
    <div class="card">
      <video controls preload="none" src="${{it.file}}"></video>
      <div class="meta">
        <div class="row">
          <span class="title">${{it.benchmark}} · ${{it.suite}} · ${{it.task}}</span>
          <span class="badge ${{it.success ? 'ok' : 'fail'}}">${{it.success ? 'SUCCESS' : 'INCOMPLETE'}}</span>
        </div>
        <div class="instr">${{it.instruction}}</div>
        <div class="foot"><span>steps: ${{it.steps}} | skills: ${{it.skills}}</span><span>${{it.file}}</span></div>
      </div>
    </div>
  `).join("");
}}

document.querySelectorAll("button[data-bench]").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll("button[data-bench]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curBench = btn.dataset.bench;
    render();
  }};
}});
document.getElementById("onlyOkBtn").onclick = (e) => {{
  onlyOk = !onlyOk;
  e.target.classList.toggle("active", onlyOk);
  render();
}};
document.getElementById("searchBox").oninput = (e) => {{
  query = e.target.value;
  render();
}};
render();
</script>
</body>
</html>
"""
    out_html = videos_root / "index.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Built gallery with {len(items)} videos -> {out_html}")
    return out_html


if __name__ == "__main__":
    import sys

    build_gallery(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/videos"))
