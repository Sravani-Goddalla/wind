"""A/B POC - human QC of the imported GAN erosion boxes (POC_DEMO_NOT_PRODUCTION).

The human boxes in gan_labels/ are write-once and are never edited. A named human reviews every item on a page that shows the
healthy source, the CycleGAN output with the EXISTING human boxes, and records one of
ACCEPT_LABELS / REJECT_LABELS / NEEDS_BOX_CORRECTION (nothing pre-selected; a note is required for REJECT_LABELS; a corrected
item needs freshly drawn boxes). Nothing is accepted automatically and no model prediction is shown.

Import writes (never overwrites):
  gan_qc/records/qc_001.json   the audit record of all decisions
  gan_labels_final/<id>.txt/.json  ONLY accepted or corrected items (qc.decision = ACCEPTED_BY_HUMAN, decided_by = reviewer)
Rejected items get no final label and are excluded from Dataset B. The CycleGAN outputs are only read.
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import os
from typing import Any, Dict, List, Sequence

from .. import synthetic_labels as sl
from .. import yolo_retrain as yr
from . import ab_poc as ab

QC_DECISIONS = ("ACCEPT_LABELS", "REJECT_LABELS", "NEEDS_BOX_CORRECTION")
ACCEPTED_BY_HUMAN = "ACCEPTED_BY_HUMAN"
KIND = "AB_POC_GAN_QC"
FINAL_DIR, QC_DIR = "gan_labels_final", "gan_qc"


def _label_metas(root: str) -> List[Dict[str, Any]]:
    d = os.path.join(root, "gan_labels")
    if not os.path.isdir(d):
        raise ab.AbPocError(["no GAN labels imported yet"], "GAN_LABELS_MISSING")
    return [ab._rj(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".json")]


def qc_binding(metas: Sequence[Dict[str, Any]]) -> str:
    """Hash of every (id, label, image) the review is about: a changed label or image invalidates an old export."""
    lines = sorted(f"{m['id']}:{m['label_sha256']}:{m['image_sha256']}" for m in metas)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def box_stats(boxes: Sequence[Dict[str, Any]], size: int = 256) -> Dict[str, Any]:
    areas = [(b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) / float(size * size) for b in boxes]
    return {"n_boxes": len(boxes), "largest_area_pct": round(100 * max(areas), 1) if areas else 0.0}


QC_CORE_JS = r"""/*QC_CORE_START*/
function qClamp(v,a,b){return Math.max(a,Math.min(b,v));}
function qR2(v){return Math.round(v*100)/100;}
function qBox(x1,y1,x2,y2,S){return {x1:qR2(qClamp(Math.min(x1,x2),0,S)),y1:qR2(qClamp(Math.min(y1,y2),0,S)),x2:qR2(qClamp(Math.max(x1,x2),0,S)),y2:qR2(qClamp(Math.max(y1,y2),0,S))};}
function qBoxOk(b,m){return (b.x2-b.x1)>=m&&(b.y2-b.y1)>=m;}
function qcProblems(cfg,ann,reviewer){var p=[],rv=(reviewer||'').trim();
 if(rv.length<2||!/[A-Za-z]/.test(rv)||cfg.reserved.indexOf(rv.toLowerCase())>=0){p.push('Enter your full name as reviewer.');}
 cfg.items.forEach(function(it){var a=ann[it.id];
  if(!a||!a.decision){p.push('No decision for '+it.crop_id);return;}
  if(cfg.decisions.indexOf(a.decision)<0){p.push('Invalid decision for '+it.crop_id);return;}
  if(a.decision==='REJECT_LABELS'&&!(a.notes||'').trim()){p.push('A note is required to reject '+it.crop_id);}
  if(a.decision==='NEEDS_BOX_CORRECTION'&&(!a.boxes||a.boxes.length===0)){p.push('Redraw at least one erosion box for '+it.crop_id);}});
 return p;}
function qcExport(cfg,ann,reviewer,nowIso){
 return {schema:1,kind:cfg.kind,experiment_id:cfg.experiment_id,manifest_sha256:cfg.manifest_sha256,reviewer:(reviewer||'').trim(),exported_at:nowIso,
  items:cfg.items.map(function(it){var a=ann[it.id];
   return {id:it.id,decision:a.decision,notes:(a.notes||''),boxes:a.decision==='NEEDS_BOX_CORRECTION'?a.boxes.map(function(b){return {class:'erosion',x1:b.x1,y1:b.y1,x2:b.x2,y2:b.y2};}):[]};})};}
/*QC_CORE_END*/"""

QC_UI_JS = r"""
(function(){
var S=CFG.size,Z=2,ann={},KEY='abpocqc:'+CFG.manifest_sha256;
CFG.items.forEach(function(it){ann[it.id]={decision:null,notes:'',boxes:[]};});
try{var s=JSON.parse(localStorage.getItem(KEY)||'null');if(s&&s.ann){CFG.items.forEach(function(it){if(s.ann[it.id]){ann[it.id]=s.ann[it.id];}});document.getElementById('reviewer').value=s.reviewer||'';}}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify({ann:ann,reviewer:document.getElementById('reviewer').value}));}catch(e){}}
function rect(ctx,b,col,dash,lab){ctx.strokeStyle=col;ctx.lineWidth=2;ctx.setLineDash(dash?[6,4]:[]);ctx.strokeRect(b.x1*Z,b.y1*Z,(b.x2-b.x1)*Z,(b.y2-b.y1)*Z);ctx.setLineDash([]);
 if(lab){ctx.fillStyle=col;ctx.font='12px sans-serif';ctx.fillText(lab,b.x1*Z+2,Math.max(12,b.y1*Z-3));}}
function paint(it,cv,img,mode,drag){var ctx=cv.getContext('2d');ctx.imageSmoothingEnabled=false;ctx.drawImage(img,0,0,S*Z,S*Z);
 if(mode==='overlay'){it.boxes.forEach(function(b,i){rect(ctx,b,'#00e5ff',false,'human #'+(i+1));});}
 else{it.boxes.forEach(function(b){rect(ctx,b,'#ff5252',true,null);});ann[it.id].boxes.forEach(function(b,i){rect(ctx,b,'#ffea00',false,'new #'+(i+1));});
  if(drag){ctx.strokeStyle='#ff4081';ctx.setLineDash([5,3]);ctx.strokeRect(drag.sx,drag.sy,drag.cx-drag.sx,drag.cy-drag.sy);ctx.setLineDash([]);}}}
var host=document.getElementById('cards');
CFG.items.forEach(function(it,n){
 var div=document.createElement('div');div.className='item';div.id='c_'+it.id;
 var opts=CFG.decisions.map(function(d){return '<label><input type="radio" name="d_'+it.id+'" value="'+d+'"> '+d+'</label><br>';}).join('');
 div.innerHTML='<h3>#'+(n+1)+'  '+it.crop_id+'</h3>'+
  '<table><tr><th>Original healthy source</th><th>CycleGAN output + existing human box(es)</th><th class="rd" style="display:none">Redraw erosion region (original boxes dashed red)</th></tr><tr>'+
  '<td><img class="src" width="'+S*Z+'" height="'+S*Z+'" style="image-rendering:pixelated"></td>'+
  '<td><canvas class="ov" width="'+S*Z+'" height="'+S*Z+'"></canvas></td>'+
  '<td class="rd" style="display:none"><canvas class="rc" width="'+S*Z+'" height="'+S*Z+'" style="cursor:crosshair"></canvas><br>'+
  '<button class="undo">Undo last box</button> <button class="clr">Clear new boxes</button> <span class="cnt"></span></td></tr></table>'+
  '<div class="facts"><b>Crop ID:</b> '+it.crop_id+' &nbsp; <b>Boxes:</b> '+it.n_boxes+' &nbsp; <b>Largest box:</b> '+it.largest_area_pct+'% of the image &nbsp; '+
  '<b>QC flags:</b> '+(it.flags.length?it.flags.join(', '):'none')+'<br><b>Existing note:</b> '+(it.note?it.note.replace(/&/g,'&amp;').replace(/</g,'&lt;'):'(none)')+'</div>'+
  '<fieldset><legend>QC decision (required, nothing pre-selected)</legend>'+opts+'<label>Notes (required for REJECT_LABELS)<br><textarea rows="2" cols="70"></textarea></label></fieldset>';
 host.appendChild(div);
 var si=div.querySelector('.src'),ov=div.querySelector('.ov'),rc=div.querySelector('.rc'),rds=div.querySelectorAll('.rd'),ta=div.querySelector('textarea'),cnt=div.querySelector('.cnt');
 var out=new Image(),drag=null;si.src=it.src_rel;
 function show(){var on=ann[it.id].decision==='NEEDS_BOX_CORRECTION';for(var i=0;i<rds.length;i++){rds[i].style.display=on?'':'none';}cnt.textContent=ann[it.id].boxes.length+' new box(es)';if(out.complete&&out.naturalWidth){paint(it,rc,out,'redraw',drag);}}
 out.onload=function(){paint(it,ov,out,'overlay',null);show();};out.src=it.out_rel;
 ta.value=ann[it.id].notes||'';
 div.querySelectorAll('input[type=radio]').forEach(function(r){if(ann[it.id].decision===r.value){r.checked=true;}
  r.addEventListener('change',function(){ann[it.id].decision=r.value;save();show();});});
 ta.addEventListener('input',function(){ann[it.id].notes=ta.value;save();});
 function pos(e){var r=rc.getBoundingClientRect();return {x:(e.clientX-r.left)*rc.width/r.width,y:(e.clientY-r.top)*rc.height/r.height};}
 rc.addEventListener('mousedown',function(e){if(e.button!==0){return;}var p=pos(e);drag={sx:p.x,sy:p.y,cx:p.x,cy:p.y};});
 rc.addEventListener('mousemove',function(e){if(drag){var p=pos(e);drag.cx=p.x;drag.cy=p.y;show();}});
 window.addEventListener('mouseup',function(){if(!drag){return;}var d=drag;drag=null;var b=qBox(d.sx/Z,d.sy/Z,d.cx/Z,d.cy/Z,S);
  if(qBoxOk(b,CFG.min_box_px)){ann[it.id].boxes.push(b);save();}else if(Math.abs(d.cx-d.sx)+Math.abs(d.cy-d.sy)>=5){alert('Box too small (minimum '+CFG.min_box_px+' px in the 256 px image).');}show();});
 div.querySelector('.undo').onclick=function(){ann[it.id].boxes.pop();save();show();};
 div.querySelector('.clr').onclick=function(){ann[it.id].boxes=[];save();show();};
});
document.getElementById('export').onclick=function(){var rv=document.getElementById('reviewer').value,p=qcProblems(CFG,ann,rv),box=document.getElementById('problems');
 if(p.length){box.textContent=p.join('\n');return;}box.textContent='';var now=new Date().toISOString(),o=qcExport(CFG,ann,rv,now);
 var a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,2)],{type:'application/json'}));a.download='ab_poc_gan_qc_'+now.replace(/[:.]/g,'-')+'.json';a.click();};
document.getElementById('reviewer').addEventListener('input',save);
})();
"""


def qc_page_html(cfg: Dict[str, Any]) -> str:
    e = _html.escape
    cfg_json = json.dumps(cfg, ensure_ascii=False).replace("</", "<\\/")
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>A/B POC - human QC of GAN erosion boxes</title><style>"
            "body{font-family:sans-serif;margin:16px}h1{color:#b00;font-size:20px}.item{border:1px solid #bbb;padding:8px;margin:12px 0}"
            ".wm{position:fixed;top:40%;left:5%;font-size:56px;color:rgba(200,0,0,.07);transform:rotate(-20deg);pointer-events:none}"
            ".bar{position:sticky;top:0;background:#fff;padding:6px;border-bottom:2px solid #b00;z-index:2}#problems{color:#b00;white-space:pre-line}"
            "td,th{vertical-align:top;padding:4px}canvas{border:1px solid #444}.facts{margin:6px 0}</style></head><body>"
            f"<div class='wm'>{e(ab.PURPOSE)}</div><h1>CYCLEGAN POC - DEMO EXPERIMENT ONLY<br>{e(ab.PURPOSE)} - QC OF HUMAN EROSION BOXES</h1>"
            "<p>Cyan boxes are the <b>existing human boxes</b>. No model prediction is shown and nothing is accepted automatically. Choose "
            "<b>ACCEPT_LABELS</b>, <b>REJECT_LABELS</b> (note required; the image leaves Dataset B) or <b>NEEDS_BOX_CORRECTION</b> (redraw the erosion "
            "region; your new boxes replace the old ones). Large boxes and 'unclear' notes are flagged here for your attention only. The CycleGAN "
            "outputs are never modified.</p>"
            "<div class='bar'><label>Reviewer (full name) <input id='reviewer' size='30'></label> <button id='export'>Export QC JSON</button>"
            "<div id='problems'></div></div><div id='cards'></div>"
            "<script>const CFG=" + cfg_json + ";\n" + QC_CORE_JS + "\n" + QC_UI_JS + "</script></body></html>")


def build_gan_qc(root: str) -> Dict[str, Any]:
    metas = _label_metas(root)
    if not metas:
        raise ab.AbPocError(["no GAN labels to review"], "GAN_LABELS_MISSING")
    man = ab._rj(os.path.join(root, "gan_review", "review_manifest.json"))
    by = {i["output_id"]: i for i in man["items"]}
    items = []
    for m in metas:
        it = by[m["id"]]
        s = box_stats(m["boxes_px_256"])
        items.append({"id": m["id"], "crop_id": it["source_crop_id"], "src_rel": f"../gan_review/{it['source_rel']}",
                      "out_rel": f"../gan_review/{it['output_rel']}", "boxes": m["boxes_px_256"], "n_boxes": s["n_boxes"],
                      "largest_area_pct": s["largest_area_pct"], "note": m.get("notes") or "", "flags": (m.get("qc") or {}).get("flags", [])})
    cfg = {"kind": KIND, "experiment_id": man["experiment_id"], "manifest_sha256": qc_binding(metas), "items": items, "size": 256,
           "decisions": list(QC_DECISIONS), "min_box_px": ab.MIN_BOX_PX_GAN, "reserved": sorted(sl.RESERVED_REVIEWERS)}
    ab._write_new(os.path.join(root, QC_DIR, "index.html"), qc_page_html(cfg))
    return {"page": f"{QC_DIR}/index.html", "images": len(items)}


def latest_qc(root: str):
    return ab.latest_record(os.path.join(root, QC_DIR, "records"), "qc")


def import_gan_qc(root: str, export_path: str, names: Sequence[str]) -> Dict[str, Any]:
    metas = {m["id"]: m for m in _label_metas(root)}
    man = ab.load_manifest(root)
    ex = ab._load_export(export_path, KIND)
    problems: List[str] = []
    if ex.get("experiment_id") != man["experiment_id"] or ex.get("manifest_sha256") != qc_binding(list(metas.values())):
        problems.append("export does not belong to the current GAN labels (labels or images changed)")
    reviewer = ex.get("reviewer")
    if not ab._named(reviewer) or not yr._named_human(reviewer):
        problems.append("reviewer must be a named person")
    if not ab._iso(ex.get("exported_at")):
        problems.append("exported_at is not an ISO date-time")
    if latest_qc(root) is not None:
        problems.append("a QC record was already imported (write-once)")
    cid = ab.class_ids(names)[ab.EROSION]
    seen, decisions, corrected = set(), {}, {}
    for it in ex.get("items") or []:
        oid = it.get("id")
        if oid not in metas:
            problems.append(f"unknown item {oid!r}")
            continue
        if oid in seen:
            problems.append(f"duplicate item {oid}")
        seen.add(oid)
        d, notes, boxes = it.get("decision"), str(it.get("notes") or ""), it.get("boxes") or []
        bad = [k for k in ab.FORBIDDEN if k in it]
        if bad:
            problems.append(f"{oid}: an item cannot set {bad}")
        if d not in QC_DECISIONS:
            problems.append(f"{oid}: invalid decision {d!r}")
            continue
        decisions[oid] = {"decision": d, "notes": notes}
        if d == "REJECT_LABELS" and not notes.strip():
            problems.append(f"{oid}: a note is required for REJECT_LABELS")
        if d != "NEEDS_BOX_CORRECTION" and boxes:
            problems.append(f"{oid}: boxes are only allowed with NEEDS_BOX_CORRECTION")
        if d == "NEEDS_BOX_CORRECTION":
            if not boxes:
                problems.append(f"{oid}: NEEDS_BOX_CORRECTION requires redrawn boxes")
                continue
            parsed, lines = [], []
            for j, b in enumerate(boxes):
                try:
                    x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
                except (KeyError, TypeError, ValueError):
                    problems.append(f"{oid} box {j}: bad coordinates")
                    continue
                if b.get("class") != ab.EROSION:
                    problems.append(f"{oid} box {j}: class must be {ab.EROSION}")
                    continue
                if not (0 <= x1 < x2 <= 256 and 0 <= y1 < y2 <= 256) or (x2 - x1) < ab.MIN_BOX_PX_GAN or (y2 - y1) < ab.MIN_BOX_PX_GAN:
                    problems.append(f"{oid} box {j}: outside the 256 px image or smaller than {ab.MIN_BOX_PX_GAN} px")
                    continue
                parsed.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
                lines.append(ab.pixel_box_to_yolo(parsed[-1], 256, 256, cid))
            text = "".join(lines)
            try:
                sl.validate_yolo_text(text, n_classes=len(names), expected_class_id=cid)   # US-GAN-03 validator
            except sl.LabelInvalid as exc:
                problems += [f"{oid}: US-GAN-03 validator: {p}" for p in exc.problems]
                continue
            if len(parsed) == len(boxes):
                corrected[oid] = (parsed, text)
    missing = sorted(set(metas) - seen)
    if missing:
        problems.append(f"no QC decision for {len(missing)} item(s): {missing[:4]}")
    for oid, m in metas.items():       # the CycleGAN outputs must be exactly what was reviewed
        ip = os.path.join(root, m["image"])
        if not os.path.isfile(ip) or ab.sha256_file(ip) != m["image_sha256"]:
            problems.append(f"{oid}: CycleGAN output missing or changed")
    if problems:
        raise ab.AbPocError(problems)

    fdir, when = os.path.join(root, FINAL_DIR), ab._now()
    final, acc, cor, rej = [], [], [], []
    for oid in sorted(metas):
        d, m = decisions[oid], metas[oid]
        if d["decision"] == "REJECT_LABELS":
            rej.append(oid)
            continue
        if d["decision"] == "NEEDS_BOX_CORRECTION":
            parsed, text = corrected[oid]
            basis = "CORRECTED_BY_HUMAN"
            cor.append(oid)
        else:
            parsed, text = m["boxes_px_256"], open(os.path.join(root, m["label"]), encoding="utf-8").read()
            basis = "ACCEPT_LABELS"
            acc.append(oid)
        qc = ab.gan_box_qc(parsed, m.get("notes") or "")
        qc.update(decision=ACCEPTED_BY_HUMAN, decided_by=str(reviewer).strip(), decided_at=when, decision_basis=basis,
                  note="a named human reviewed the image and boxes (heuristic flags kept for the record)")
        fm = dict(m, label=f"{FINAL_DIR}/{oid}.txt", label_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), boxes_px_256=parsed, qc=qc,
                  training_use="ALLOWED_IN_MODEL_B_ONLY", label_validation={"validator": yr.POC_LABEL_VALIDATOR, "status": "PASSED", "validated_at": when})
        fm["provenance"] = dict(m["provenance"], qc_reviewed_by=str(reviewer).strip(), qc_reviewed_at=when)
        if basis == "CORRECTED_BY_HUMAN":
            fm["provenance"].update(boxes_corrected_by=str(reviewer).strip(), original_label_sha256=m["label_sha256"], original_boxes_px_256=m["boxes_px_256"])
        final.append((oid, text, fm))
    contract = yr.validate_poc_items([dict(fm, image=os.path.join(root, fm["image"])) for _, _, fm in final])
    if contract:       # refuse BEFORE anything is written
        raise ab.AbPocError(contract, "FINAL_LABELS_FAIL_CONTRACT")
    for oid, text, fm in final:
        ab._write_new(os.path.join(fdir, oid + ".txt"), text)
        ab._write_new(os.path.join(fdir, oid + ".json"), ab._json(fm))
    final_metas = [fm for _, _, fm in final]
    n, p = ab._next_record(os.path.join(root, QC_DIR, "records"), "qc")
    rec = {"schema": 1, "record": n, "experiment_id": man["experiment_id"], "imported_at": when, "export_sha256": ab.sha256_file(export_path),
           "reviewer": str(reviewer).strip(), "exported_at": ex["exported_at"],
           "decisions": [{"id": o, "source_crop_id": o.split("__")[0], **decisions[o]} for o in sorted(decisions)],
           "accepted": acc, "corrected": cor, "rejected": rej, "final_usable": sorted(acc + cor),
           "final_erosion_boxes": sum(len(fm["boxes_px_256"]) for fm in final_metas), "model_b_scope": "AB_POC_MODEL_B_TRAINING_ONLY", **ab.FIXED_POLICY}
    ab._write_new(p, ab._json(rec))
    ab._lock(p)
    return rec


def freeze_datasets(root: str) -> Dict[str, Any]:
    """Write-once A/B dataset definitions, built only after split_frozen.json exists. Dataset A and Dataset B list the SAME
    real training frames (name, frame SHA-256, label SHA-256); B additionally lists exactly the human-accepted GAN items.
    Evaluation is the frozen evaluation set for both and contains no GAN image. Nothing is trained or tiled here."""
    out_p = os.path.join(root, "ab_datasets_frozen.json")
    if os.path.exists(out_p):
        raise ab.AbPocError(["dataset definitions are already frozen"])
    sp = os.path.join(root, "split_frozen.json")
    if not os.path.isfile(sp):
        raise ab.AbPocError(["freeze the real split first (split_frozen.json missing)"], "SPLIT_NOT_FROZEN")
    split = ab._rj(sp)
    qrec = latest_qc(root)
    if qrec is None:
        raise ab.AbPocError(["GAN QC has not been imported"], "GAN_QC_MISSING")
    gan = final_gan_items(root)
    if sorted(i["id"] for i in gan) != sorted(qrec["final_usable"]):
        raise ab.AbPocError(["final GAN labels do not match the QC record"], "GAN_QC_MISMATCH")
    if not gan:
        raise ab.AbPocError(["no GAN image was accepted: Model B would equal Model A"], "NO_ACCEPTED_GAN_IMAGE")

    def real(part):
        rows = []
        for f in split[part]:
            stem = os.path.splitext(f["frame"])[0]
            meta = ab._rj(os.path.join(root, "real_labels", "frames", "eval" if part == "evaluation" else "train", stem + ".json"))
            rows.append({"frame": f["frame"], "frame_sha256": f["sha256"], "label_sha256": meta["label_sha256"], "status": meta["status"],
                         "erosion_boxes": sum(1 for b in meta["boxes_px"] if b["class"] == ab.EROSION)})
        return rows
    train, ev = real("training"), real("evaluation")
    gan_rows = [{"id": i["id"], "image": i["image"], "image_sha256": i["image_sha256"], "label": i["label"], "label_sha256": i["label_sha256"],
                 "erosion_boxes": len(i["boxes_px_256"]), "qc_decision": i["qc"]["decision"], "decided_by": i["qc"]["decided_by"]} for i in gan]
    a = {"name": "dataset_A_REAL_ONLY", "real_training": train, "gan_training": []}
    b = {"name": "dataset_B_REAL_PLUS_GAN", "real_training": train, "gan_training": gan_rows}
    gan_sha = {g["image_sha256"] for g in gan_rows}
    checks = {"SAME_REAL_DATA_A_B": a["real_training"] == b["real_training"],
              "B_ADDS_ONLY_ACCEPTED_GAN": sorted(g["id"] for g in gan_rows) == sorted(qrec["final_usable"]),
              "NO_GAN_IN_EVALUATION": not (gan_sha & {r["frame_sha256"] for r in ev}),
              "NO_GAN_IN_REAL_TRAINING": not (gan_sha & {r["frame_sha256"] for r in train})}
    if not all(checks.values()):
        raise ab.AbPocError([k for k, v in checks.items() if not v], "DATASET_DEFINITION_CHECK_FAILED")
    rec = {"schema": 1, "status": "FROZEN", "frozen_at": ab._now(), "experiment_id": ab.load_manifest(root)["experiment_id"],
           "split_frozen_sha256": ab.sha256_file(sp), "gan_qc_record": qrec["record"],
           "params_proposed_sha256": ab.sha256_file(os.path.join(root, "params_proposed.json")),
           "only_difference": "dataset B adds the human-accepted GAN images to the training set; everything else is identical",
           "dataset_A": a, "dataset_B": b, "evaluation_for_both": ev, "checks": checks,
           "totals": {"real_training_frames": len(train), "real_training_erosion_boxes": sum(r["erosion_boxes"] for r in train),
                      "gan_images_B": len(gan_rows), "gan_erosion_boxes_B": sum(g["erosion_boxes"] for g in gan_rows),
                      "evaluation_frames": len(ev), "evaluation_erosion_boxes": sum(r["erosion_boxes"] for r in ev)},
           "yolo_training_started": False, **ab.FIXED_POLICY}
    ab._write_new(out_p, ab._json(rec))
    ab._lock(out_p)
    return rec


def final_gan_items(root: str) -> List[Dict[str, Any]]:
    """The only GAN labels Dataset B may use: human-accepted or human-corrected, contract-validated."""
    d = os.path.join(root, FINAL_DIR)
    if latest_qc(root) is None or not os.path.isdir(d):
        return []
    items = [ab._rj(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".json")]
    bad = yr.validate_poc_items([dict(i, image=os.path.join(root, i["image"])) for i in items])
    if bad:
        raise ab.AbPocError(bad, "FINAL_LABELS_FAIL_CONTRACT")
    return items
