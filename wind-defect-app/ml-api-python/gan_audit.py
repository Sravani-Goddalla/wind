"""
US-GAN-01 label audit: turn detector guesses into verified labels.

Runs the existing anomaly model over the real frames and, for every detection,
saves a zoomed crop (with a margin) plus a context thumbnail. It then writes a
single self-contained HTML sheet where a reviewer clicks each detection to mark
it Real / False / Unsure. The verdicts are saved in the browser and can be
exported to audit_verdicts.json, which build_holdout.py turns into a locked,
verified hold-out label set (AC-3).

Only reads the source images. Writes to gan_data/audit/.

Usage:
  python gan_audit.py "<image folder>" [--conf 0.25] [--max-per-frame 40]
"""
import argparse
import glob
import json
import os
import gan_curation as gc

import cv2

from advanced_combined_inference import AdvancedCombinedWindTurbineInference

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gan_data", "audit")
CROPS = os.path.join(OUT, "crops")
CTX = os.path.join(OUT, "context")
CLASS_COLORS = {
    "crack": (60, 60, 230), "damage": (230, 160, 40), "erosion": (40, 200, 230),
    "corrosion": (40, 120, 230), "shoe mark": (200, 80, 200),
}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def main(folder, conf, max_per_frame):
    for d in (CROPS, CTX):
        os.makedirs(d, exist_ok=True)
    files = sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True)
                   + glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True))
    files = [f for f in files if not gc.is_poc_working_data(f)]  # PoC working data is never a real frame
    model = AdvancedCombinedWindTurbineInference(
        components_model_path="parts_model.pt",
        anomaly_model_path="best_data_patch_v8s.pt",
        slice_size=1024,
    )
    items_path = os.path.join(OUT, "audit_items.json")
    items = []
    done_frames = set()
    if os.path.exists(items_path):  # resume: keep frames already audited
        with open(items_path) as f:
            items = json.load(f)
        done_frames = {it["frame_path"] for it in items}
        print(f"Resuming: {len(items)} items from {len(done_frames)} frames already done")

    for fi, path in enumerate(files):
        if path in done_frames:
            continue
        img = cv2.imread(path)
        H, W = img.shape[:2]
        res = model.process_single_image(path, save_slices=False)
        dets = sorted(res["anomalies"], key=lambda a: -a["confidence"])[:max_per_frame]
        for di, a in enumerate(dets):
            if a["confidence"] < conf:
                continue
            x1, y1, x2, y2 = [int(v) for v in a["bbox"]]
            bw, bh = x2 - x1, y2 - y1
            m = int(max(bw, bh) * 0.6) + 20  # margin around the box
            cx1, cy1 = clamp(x1 - m, 0, W), clamp(y1 - m, 0, H)
            cx2, cy2 = clamp(x2 + m, 0, W), clamp(y2 + m, 0, H)
            crop = img[cy1:cy2, cx1:cx2].copy()
            col = CLASS_COLORS.get(a["class"], (0, 255, 0))
            cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), col, 2)
            if crop.shape[1] > 320:
                s = 320 / crop.shape[1]
                crop = cv2.resize(crop, (320, int(crop.shape[0] * s)))
            cid = f"{fi:03d}_{di:03d}"
            cv2.imwrite(os.path.join(CROPS, cid + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])

            ctx = img.copy()
            cv2.rectangle(ctx, (x1, y1), (x2, y2), col, 6)
            ctx = cv2.resize(ctx, (480, 270))
            cv2.imwrite(os.path.join(CTX, cid + ".jpg"), ctx, [cv2.IMWRITE_JPEG_QUALITY, 80])

            items.append({
                "id": cid, "frame": os.path.basename(path), "frame_path": path,
                "class": a["class"], "confidence": a["confidence"],
                "bbox_xyxy": [x1, y1, x2, y2], "img_w": W, "img_h": H,
            })
        print(f"[{fi + 1}/{len(files)}] {os.path.basename(path)} -> {len(dets)} dets", flush=True)
        with open(items_path, "w") as f:  # save after every frame so a timeout can resume
            json.dump(items, f, indent=2)

    write_html(items)
    by_cls = {}
    for it in items:
        by_cls[it["class"]] = by_cls.get(it["class"], 0) + 1
    print("AUDIT ITEMS", len(items), by_cls)
    print("Open:", os.path.join(OUT, "audit.html"))


def write_html(items):
    data = json.dumps(items)
    html = """<!doctype html><html><head><meta charset="utf-8">
<title>Defect label audit</title><style>
body{font-family:system-ui,Arial;margin:0;background:#f4f5f7;color:#1c2330}
header{position:sticky;top:0;background:#1c2330;color:#fff;padding:10px 16px;z-index:5}
header b{font-size:16px} #stats{font-size:13px;margin-left:12px;color:#b9c3d6}
.bar{padding:8px 16px;background:#fff;border-bottom:1px solid #dde1e8;position:sticky;top:44px;z-index:4}
button{font:inherit;padding:6px 10px;border:1px solid #c3c9d4;background:#fff;border-radius:6px;cursor:pointer}
button.active{background:#1c2330;color:#fff;border-color:#1c2330}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px;padding:16px}
.card{background:#fff;border:2px solid #e3e6ec;border-radius:10px;overflow:hidden}
.card.real{border-color:#1a9e4b}.card.false{border-color:#d23b3b}.card.unsure{border-color:#e4a11b}
.card img.crop{width:100%;display:block}
.meta{display:flex;justify-content:space-between;font-size:12px;padding:5px 8px;background:#fafbfc}
.cls{font-weight:600;text-transform:capitalize}.ctx{width:100%;opacity:.85}
.btns{display:flex}.btns button{flex:1;border:none;border-top:1px solid #e3e6ec;border-radius:0;padding:8px}
.btns button.r.on{background:#1a9e4b;color:#fff}.btns button.f.on{background:#d23b3b;color:#fff}
.btns button.u.on{background:#e4a11b;color:#fff}
</style></head><body>
<header><b>Defect label audit</b><span id="stats"></span></header>
<div class="bar">
 Filter:
 <button data-f="all" class="active">All</button>
 <button data-f="todo">Unreviewed</button>
 <button data-f="real">Real</button>
 <button data-f="false">False</button>
 <span style="margin-left:16px"></span>
 <button id="exp">Export verdicts JSON</button>
 <button id="clr">Clear all</button>
</div>
<div id="grid"></div>
<script>
const ITEMS=__DATA__;
const KEY='defect_audit_verdicts';
let V=JSON.parse(localStorage.getItem(KEY)||'{}');
let filter='all';
function save(){localStorage.setItem(KEY,JSON.stringify(V));stats();}
function stats(){
 let r=0,f=0,u=0;for(const k in V){if(V[k]==='real')r++;else if(V[k]==='false')f++;else if(V[k]==='unsure')u++;}
 document.getElementById('stats').textContent=
   `${ITEMS.length} detections | real ${r} | false ${f} | unsure ${u} | left ${ITEMS.length-r-f-u}`;
}
function show(it){
 if(filter==='all')return true;
 const v=V[it.id];
 if(filter==='todo')return !v;
 return v===filter;
}
function render(){
 const g=document.getElementById('grid');g.innerHTML='';
 ITEMS.filter(show).forEach(it=>{
  const v=V[it.id]||'';
  const c=document.createElement('div');c.className='card '+v;
  c.innerHTML=
   `<img class="crop" src="crops/${it.id}.jpg" loading="lazy">
    <div class="meta"><span class="cls">${it.class}</span><span>${it.confidence.toFixed(2)}</span></div>
    <img class="ctx" src="context/${it.id}.jpg" loading="lazy" title="${it.frame}">
    <div class="btns">
      <button class="r ${v==='real'?'on':''}">Real</button>
      <button class="f ${v==='false'?'on':''}">False</button>
      <button class="u ${v==='unsure'?'on':''}">Unsure</button>
    </div>`;
  const [rb,fb,ub]=c.querySelectorAll('button');
  rb.onclick=()=>{V[it.id]='real';save();render();};
  fb.onclick=()=>{V[it.id]='false';save();render();};
  ub.onclick=()=>{V[it.id]='unsure';save();render();};
  g.appendChild(c);
 });
}
document.querySelectorAll('.bar button[data-f]').forEach(b=>{
 b.onclick=()=>{filter=b.dataset.f;
  document.querySelectorAll('.bar button[data-f]').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');render();};
});
document.getElementById('exp').onclick=()=>{
 const out=ITEMS.map(it=>({...it,verdict:V[it.id]||'unreviewed'}));
 const blob=new Blob([JSON.stringify(out,null,2)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);
 a.download='audit_verdicts.json';a.click();
};
document.getElementById('clr').onclick=()=>{if(confirm('Clear all verdicts?')){V={};save();render();}};
stats();render();
</script></body></html>"""
    html = html.replace("__DATA__", data)
    with open(os.path.join(OUT, "audit.html"), "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-per-frame", type=int, default=40)
    a = ap.parse_args()
    main(a.folder, a.conf, a.max_per_frame)
