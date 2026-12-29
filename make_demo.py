"""Prepare an offline CPU demo from your finished FruitVeg training run.

Run this file once with the VS Code terminal, on the laptop that trained the
model, while the FruitVeg environment still exists. Send the resulting HTML
as a document. The recipient only needs a browser. No training images,
Roboflow links, keys or training directories are included in the output.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import gzip

ROOT = Path.home() / "FruitVeg"
WEIGHTS = ROOT / "best.pt"
RESULTS = ROOT / "runs" / "fruit_veg"
OUTPUT = ROOT / "FruitVeg_Demo.html"
LOCAL_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
CACHE = ROOT / "demo_runtime_1.22.0"

# Pinned Microsoft ONNX Runtime Web assets from the npm package.
ASSETS = {
    "ort.wasm.min.js": "65e09376df69107e881b5c34d2d37aed333a366b6d941073ec518168e269b87d",
    "ort-wasm-simd-threaded.mjs": "30dd851d9c00622940500f71ddd2ff8820c5cb65270816080175b958705385a8",
    "ort-wasm-simd-threaded.wasm": "71aef04959c5c1b6de461b6538e2058e306610034a85aad2742d0c7fd4533fe4",
}

def asset(filename):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / filename
    def valid(data):
        return hashlib.sha256(data).hexdigest() == ASSETS[filename]
    if path.is_file():
        data = path.read_bytes()
        if valid(data):
            return data
    for root in ("https://cdn.jsdelivr.net/npm/", "https://unpkg.com/"):
        try:
            url = root + "onnxruntime-web@1.22.0/dist/" + filename
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read(16 * 1024 * 1024)
            if valid(data):
                path.write_bytes(data)
                return data
        except OSError:
            continue
    raise RuntimeError(f"Could not download and verify {filename}. Check your internet connection and rerun.")

def report(weights):
    path = RESULTS / "test_metrics.json"
    original = RESULTS / "weights" / "best.pt"
    if not path.is_file() or not original.is_file():
        return {}
    if original.read_bytes() != weights.read_bytes() or path.stat().st_mtime < original.stat().st_mtime:
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        result = {key:float(raw[key]) for key in ("precision","recall","mAP50","mAP50-95")}
        if all(math.isfinite(v) and 0 <= v <= 1 for v in result.values()):
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}

def export_model():
    import torch
    import onnx
    from ultralytics import YOLO
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        temp = Path(folder) / "best.pt"
        shutil.copyfile(WEIGHTS, temp)
        model = YOLO(str(temp))
        if model.task != "detect":
            raise ValueError("Use the YOLO11n object detection checkpoint created by train.py.")
        names = [str(model.names[i]) for i in range(len(model.names))]
        out = Path(model.export(format="onnx", imgsz=640, batch=1, opset=17, device="cpu",
                                dynamic=False, simplify=False, nms=False))
        graph = onnx.load(str(out))
        shape = [d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim]
        if len(shape) != 3 or shape[0] != 1 or shape[1] != 4 + len(names) or shape[2] < 1:
            raise RuntimeError(f"Unexpected detection output {shape}. Use your original YOLO11n best.pt.")
        # Keep descriptive metadata while excluding local paths in the exported model.
        for item in list(graph.metadata_props):
            if item.key not in {"author","docs","license","version","imgsz","task","names","stride"}:
                graph.metadata_props.remove(item)
        graph.doc_string = ""
        graph.graph.doc_string = ""
        for node in graph.graph.node:
            node.doc_string = ""
        onnx.checker.check_model(graph)
        return graph.SerializeToString(), names

def encode(value):
    return base64.b64encode(value).decode("ascii")

def build():
    print("1/3  Exporting the finished detector on CPU. This does not retrain it.", flush=True)
    model, names = export_model()
    print("2/3  Preparing the offline browser runtime...", flush=True)
    runtime = asset("ort.wasm.min.js").decode("utf-8").split("//# sourceMappingURL=")[0]
    wasm = asset("ort-wasm-simd-threaded.wasm")
    glue = asset("ort-wasm-simd-threaded.mjs")
    meta = {"names": names, "scores": report(WEIGHTS)}
    print("3/3  Building the standalone HTML file...", flush=True)
    page = PAGE.replace("@@RUNTIME@@",runtime).replace("@@METADATA@@",encode(json.dumps(meta).encode()))
    page = page.replace("@@NOTICES@@",encode(gzip.decompress(base64.b64decode(NOTICES))))
    page = page.replace("@@GLUE@@",encode(glue)).replace("@@WASM@@",encode(wasm)).replace("@@MODEL@@",encode(model))
    temp = OUTPUT.with_suffix(".html.tmp")
    temp.write_text(page,encoding="utf-8")
    temp.replace(OUTPUT)
    print(f"\nREADY   {OUTPUT}  ({OUTPUT.stat().st_size / 1e6:.1f} MB)")
    print("Send just the HTML as a document. Save it locally and open it in Chrome or Edge.")
    print("Select a photo or take a snapshot. The demo runs offline on the CPU.")
    if not meta["scores"]:
        print("No matching final test scores yet. Rerun after training prints FINISHED to include them.")

def main():
    if not WEIGHTS.is_file():
        raise RuntimeError(f"Wait for train.py to print FINISHED. Expected the trained weights at {WEIGHTS}.")
    if not LOCAL_PYTHON.is_file():
        raise RuntimeError(f"Use this on the training laptop while the project environment exists at {LOCAL_PYTHON}.")
    if Path(sys.executable).resolve() != LOCAL_PYTHON.resolve():
        os.environ.pop("PYTHONPATH", None)
        os.environ.pop("PYTHONHOME", None)
        code = subprocess.call([str(LOCAL_PYTHON),"-I","-X","utf8","-u",str(Path(__file__).resolve())],cwd=ROOT)
        raise SystemExit(code)
    os.chdir(ROOT)
    try:
        import onnx
    except ImportError:
        print("One-time setup for ONNX export in the FruitVeg project environment...", flush=True)
        subprocess.run([sys.executable, "-I", "-m", "pip", "install", "--disable-pip-version-check",
                        "--no-cache-dir", "--timeout", "150", "onnx==1.19.1"], check=True)
    build()


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Harvest • Fruit &amp; vegetable detection</title>
<style>
*{box-sizing:border-box}
:root{--paper:#f5f6f0;--ink:#182e28;--fog:#5b6c65;--leaf:#145b42;--line:#d9e1d8;--mint:#e8f4eb}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.45 "Segoe UI",Arial,sans-serif}
button,input{font:inherit}button{display:inline-flex;align-items:center;justify-content:center;gap:8px;border:1px solid var(--line);background:white;color:var(--ink);font-weight:600;font-size:14px;border-radius:9px;min-height:40px;padding:9px 15px;cursor:pointer;white-space:nowrap}
button:disabled{opacity:.47;cursor:default}button:enabled:hover{background:#eef3ed;border-color:#8ca49b}button:focus-visible,input:focus-visible{outline:3px solid #87b382;outline-offset:3px}
button.primary{color:white;background:var(--leaf);border-color:var(--leaf)}button.primary:enabled:hover{background:#0c462f}
button.minor{color:var(--fog);border:0;font-size:13px;padding:4px 9px;background:transparent;min-height:34px}
svg{width:18px;height:18px;flex:none;fill:none;stroke:currentColor;stroke-width:1.75;stroke-linejoin:round;stroke-linecap:round}
[hidden]{display:none!important}.wrap{width:min(1150px,94vw);margin:auto}header{border-bottom:1px solid var(--line);background:#fcfdf9}
.top,.flex,.head,.foot,.pair,.act{display:flex;align-items:center;justify-content:space-between;gap:12px}
.top{height:72px}.brand{font-size:24px;font-weight:750;letter-spacing:-1.1px;display:flex;align-items:center;gap:9px}.brand svg{width:32px;height:36px;stroke:none}
.status{display:inline-flex;gap:8px;align-items:center;font-weight:600;color:var(--leaf);font-size:13px;padding-right:10px}
.status:before{width:8px;height:8px;background:#dba23a;content:'';border-radius:50%}.status.ok:before{background:#24865e}.status.bad:before{background:#b94733}
h1,h2,h3,p{margin:0}h1{font-size:clamp(28px,3vw,39px);line-height:1.1;letter-spacing:-1.55px;font-weight:680}
h2{font-size:18px;letter-spacing:-.5px}h3{font-size:16px}p,small{color:var(--fog)}
.head{margin:36px 0 24px;flex-wrap:wrap}.head p{margin-top:8px}.act{gap:9px;flex-wrap:wrap}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:20px}
.panel,dialog{background:#fff;border-radius:18px;border:1px solid var(--line);box-shadow:0 3px 8px #14352304}
.picture{padding:13px}.stage{height:clamp(360px,50vh,550px);display:grid;place-items:center;position:relative;background:#f1f5ed;border-radius:11px;overflow:hidden}
.stage.empty{background-color:#f3f7f0;background-image:radial-gradient(#cbd9ca 0.8px,transparent 1px);background-size:19px 19px;border:1.5px dashed #b7cbb9}
.stage.drag{box-shadow:inset 0 0 0 4px #319567}.stage.busy{opacity:.63}
#empty{display:flex;align-items:center;flex-direction:column;text-align:center;margin:10px;padding:22px 16px;background:radial-gradient(ellipse,#f3f7f0 54%,transparent 74%)}
#empty svg{width:112px;height:96px;stroke:none;margin-bottom:15px}
#empty h2{font-size:21px;letter-spacing:-.62px}#empty p{font-size:14px;margin-top:6px}
#empty button{margin-top:20px}
canvas,video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.foot{padding:12px 3px 0;font-size:13px;color:var(--fog);min-height:48px}.foot label{display:flex;align-items:center;gap:6px;white-space:nowrap}
#message{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:10px}
aside{padding:23px;display:flex;flex-direction:column;gap:20px;min-width:0}
input{accent-color:var(--leaf)}input[type=range]{display:block;width:100%;margin:13px 0;cursor:pointer}input[type=checkbox]{width:16px;height:16px;margin:0}
.conf{padding-bottom:18px;border-bottom:1px solid var(--line)}.conf label{font-weight:600}
output{font-weight:700;background:var(--mint);padding:4px 10px;border-radius:8px;color:var(--leaf);font-variant-numeric:tabular-nums}
.conf p,.hint{font-size:13px}.stat{display:flex;align-items:center;gap:10px}.stat strong{font-size:40px;font-weight:650;letter-spacing:-1.6px;line-height:1.08}
.stat p{font-size:13px}.stat h2{font-size:16px}
#results{flex:1;overflow:auto;max-height:244px;min-height:110px}
.row{display:grid;grid-template-columns:12px minmax(0,1fr) auto;gap:10px;align-items:center;padding:11px 0;border-top:1px solid #edf0ec;font-size:14px}
.row span:first-child{width:10px;height:10px;border-radius:3px}.row span:nth-child(2){overflow-wrap:anywhere}.row b{font-variant-numeric:tabular-nums;font-weight:650}
#results .hint{background:#f6f8f5;border-radius:10px;padding:15px}#save{margin-top:auto}
.notice{padding:12px 16px;background:#fff2e7;color:#753720;border-radius:9px;margin-bottom:16px}
footer{font-size:12.5px;color:var(--fog);margin:20px 0 28px}footer p{max-width:700px}footer.flex{flex-wrap:wrap}
dialog{color:var(--ink);width:min(550px,95vw);padding:24px;max-height:90vh}dialog::backdrop{background:#0c221c75}
dialog p{font-size:14px;margin:13px 0}.metrics{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0 16px}.metric{padding:14px;background:var(--mint);border-radius:10px;font-size:13px;color:var(--leaf)}.metric b{display:block;font-size:24px}
details{border-top:1px solid var(--line);padding:12px 0}summary{font-weight:600;cursor:pointer}
#classes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;margin-top:12px;font-size:13px}#classes span{padding:6px;border-radius:6px;background:var(--paper);overflow-wrap:anywhere}
@media(max-width:850px){.grid{grid-template-columns:1fr}.stage{height:clamp(270px,43vh,450px)}.head{margin:24px 0 16px}.top{height:64px}.status{font-size:12px;padding:0}.brand{font-size:21px}.top button{font-size:12px;min-height:32px;padding:8px}.act{gap:7px}.foot{gap:6px}.picture{padding:9px}aside{padding:18px;gap:15px}.flex{gap:8px}}
@media(max-width:470px){.status{font-size:11px}.brand svg{width:26px}.brand{gap:4px;font-size:19px}.top button{font-size:11px}.act button{padding:8px 10px;font-size:13px}.foot{font-size:12px}.foot button{padding:5px}#empty h2{font-size:18px}.head p{font-size:14px}#message{white-space:normal;overflow-wrap:anywhere}}
</style></head>
<body>
<header><div class="wrap top">
<div class="brand"><svg viewBox="0 0 36 40" aria-hidden="true"><path d="M17 14C9 8-1 16 4 29c2 5 6 9 14 7 8 2 12-2 14-7 5-13-5-21-13-15Z" fill="#18583d"/><path d="M18 12C18 5 24 1 32 2c-1 7-7 11-14 10" fill="#75ac48"/><path d="M16 12C16 7 12 4 7 5c1 5 4 7 9 7" fill="#18583d"/><path d="M10 24c0-3 1-5 4-6" stroke="#e1f4bb" stroke-width="2.5" fill="none"/></svg>Harvest</div>
<div class="flex"><span id="status" class="status" role="status">Loading model</span><button id="reportBtn">Model report</button></div>
</div></header>
<main class="wrap">
<div class="head">
<div><h1>Fruit &amp; vegetable detection</h1><p>Choose a photo to locate and count produce on this computer.</p></div>
<div class="act">
<button id="camera" disabled><svg viewBox="0 0 24 24"><path d="M3 7h4l2-3h6l2 3h4v13H3z"/><circle cx="12" cy="13" r="4"/></svg>Camera</button>
<button class="primary" id="open" disabled><svg viewBox="0 0 24 24"><path d="M3 16v4h18v-4M12 16V3M7 8l5-5 5 5"/></svg>Open photo</button>
</div></div>
<div id="error" class="notice" role="alert" hidden></div>
<div class="grid">
<section class="panel picture" aria-label="Image preview">
<div class="stage empty" id="stage">
<div id="empty">
<svg viewBox="0 0 120 100" aria-hidden="true">
<path fill="#dce8d8" d="M12 85q50-11 96 0c-4 9-91 10-96 0"/>
<path d="M17 31V17h14M86 17h17v14M103 66v14H88M33 80H17V66" stroke="#78a58b" stroke-width="3" fill="none"/>
<path fill="#4e9557" d="M68 48q-8-16 8-25c15-8 19 13 13 18-6 6-5 14-4 21C70 78 61 64 68 48"/>
<path d="M71 24q-9-1-12-12c7-1 14 2 12 12" fill="#316749"/>
<path d="M74 24q2-10 11-12" stroke="#235840" stroke-width="3"/>
<circle cx="43" cy="56" r="22" fill="#ed7851"/>
<path d="M31 37l11 1q-2-10 2-12l2 12 10-3-7 7 5 5-11-4-10 5 4-7Z" fill="#21543c"/>
<path d="M30 55q0-4 4-7" stroke="#ffc6a2" stroke-width="3.8"/>
<circle cx="76" cy="66" r="17" fill="#f1b64b"/><path fill="#1a573f" d="M74 51q1-13 16-13c-2 10-9 14-16 13"/>
</svg>
<h2>Drop an image here</h2><p>JPG, PNG or WebP</p>
<button id="browse" disabled>Choose a file</button>
</div>
<canvas id="canvas" hidden></canvas><video id="video" hidden muted autoplay playsinline></video>
</div>
<div class="foot"><span id="message" aria-live="polite">Waiting for a photo</span><label><input type="checkbox" id="boxes" checked>Show boxes</label><button id="clear" class="minor" disabled>Clear</button></div>
<input id="file" type="file" accept="image/png,image/jpeg,image/webp" hidden></section>
<aside class="panel">
<div class="conf"><div class="pair"><label for="threshold">Confidence threshold</label><output id="percent">25%</output></div>
<input type="range" min="5" max="95" value="25" step="1" id="threshold"><p>Raise the threshold to hide lower-scoring detections.</p></div>
<div class="stat"><strong id="count">—</strong><div><h2>Objects detected</h2><p id="timing">CPU inference</p></div></div>
<div id="results"><p class="hint">Detected classes and confidence scores will appear here.</p></div>
<button id="save" disabled><svg viewBox="0 0 24 24"><path d="M4 16v4h16v-4M12 3v12M7 10l5 5 5-5"/></svg>Save result</button>
</aside>
</div>
<footer class="flex"><p>YOLO11n &nbsp;·&nbsp; <span id="classesN"></span> classes &nbsp;·&nbsp; 640 × 640 input &nbsp;·&nbsp; Offline CPU inference</p><p>Photos stay on this device.</p></footer>
</main>
<dialog id="report">
<div class="pair"><h2>Model report</h2><button class="minor" id="close">Close</button></div>
<p>YOLO11n was trained on the fruit and vegetable dataset. This file runs the exported model locally with ONNX Runtime Web.</p>
<h3>Held-out test results</h3><div id="metrics" class="metrics"></div>
<p id="testnote">These scores come from the original test run. The slider only changes the boxes displayed on the current image.</p>
<details><summary>Class IDs and labels</summary><p>Labels follow the original training order. A numeric label identifies a class. The percentage beside a box is the model's confidence.</p><div id="classes"></div></details>
<details><summary>How detection works</summary><p>The browser resizes the photo and adds padding to fit a 640 × 640 square. The detector predicts boxes and scores. For overlapping boxes of the same class, the higher score wins when overlap exceeds 70% IoU.</p>
<p>Up to 300 boxes are displayed. A missed detection is possible even at a low threshold. Timing measures the model call on this computer.</p></details>
<details><summary>Software credits</summary><p>Ultralytics YOLO11n • ONNX Runtime Web 1.22.0, Microsoft Corporation.</p><button id="license">Save software notices</button></details>
</dialog>
<script>@@RUNTIME@@</script>
<script type="application/octet-stream" id="meta">@@METADATA@@</script>
<script type="application/octet-stream" id="glue">@@GLUE@@</script>
<script type="application/octet-stream" id="wasm">@@WASM@@</script>
<script type="application/octet-stream" id="model">@@MODEL@@</script>
<script type="application/octet-stream" id="notices">@@NOTICES@@</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
function bytes(id){
 const raw=atob(el(id).textContent.trim()), out=new Uint8Array(raw.length);
 for(let i=0;i<raw.length;i++)out[i]=raw.charCodeAt(i);
 return out;
}
const info=JSON.parse(new TextDecoder().decode(bytes('meta')));
const canvas=el('canvas'), ctx=canvas.getContext('2d'), video=el('video'), stage=el('stage');
const colors=['#0b724c','#a44c17','#215fb4','#7e378a','#b32955','#087379','#6747c7'];
const base=document.createElement('canvas'), square=document.createElement('canvas');
square.width=square.height=640;
let session, stream=null, busy=false, ready=false, candidates=null;
const add=(p,tag,str)=>{const x=document.createElement(tag);x.textContent=str;p.appendChild(x);return x};
function error(msg=''){el('error').textContent=msg;el('error').hidden=!msg}
function controls(){
 for(const id of ['open','browse','camera'])el(id).disabled=!ready||busy;
 el('clear').disabled=busy||(!stream&&!candidates);
 el('save').disabled=busy||!candidates||!!stream;
 stage.classList.toggle('busy',busy);
}
function report(){
 el('classesN').textContent=info.names.length;
 info.names.forEach((name,i)=>add(el('classes'),'span',i+'  →  '+name));
 if(!Object.keys(info.scores).length){
   el('testnote').textContent='Final test scores were unavailable when this file was created.';
 }else{
   Object.entries(info.scores).forEach(([key,v])=>{
    const box=add(el('metrics'),'div',({precision:'Precision',recall:'Recall'})[key]||key);
    box.className='metric';add(box,'b',(v*100).toFixed(1)+'%');
   });
 }
}
function saveBlob(blob,name){
 if(!blob)return;
 const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=name;
 link.click();setTimeout(()=>URL.revokeObjectURL(link.href),5000);
}
el('license').onclick=()=>saveBlob(new Blob([bytes('notices')],{type:'text/plain'}),'Software_notices.txt');
el('reportBtn').onclick=()=>el('report').showModal();el('close').onclick=()=>el('report').close();
el('save').onclick=()=>canvas.toBlob(b=>saveBlob(b,'Harvest_result.png'),'image/png');
function stopCamera(){
 if(stream)stream.getTracks().forEach(t=>t.stop());
 stream=null;video.srcObject=null;video.hidden=true;
 el('camera').innerHTML='<svg viewBox="0 0 24 24"><path d="M3 7h4l2-3h6l2 3h4v13H3z"/><circle cx="12" cy="13" r="4"/></svg>Camera';
}
window.addEventListener('pagehide',stopCamera);
function reset(){
 stopCamera();candidates=null;error();canvas.hidden=true;el('empty').hidden=false;
 stage.classList.add('empty');el('count').textContent='—';el('timing').textContent='CPU inference';
 el('message').textContent='Waiting for a photo';el('results').replaceChildren();
 add(el('results'),'p','Detected classes and confidence scores will appear here.').className='hint';controls();
}
el('clear').onclick=reset;
function overlap(a,b){
 let x=Math.max(0, Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1));
 let y=Math.max(0, Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1));
 let area=x*y;
 return area/Math.max(1e-8,a.area+b.area-area);
}
function render(){
 const cutoff=Number(el('threshold').value)/100;
 el('percent').textContent=Math.round(cutoff*100)+'%';
 if(!candidates)return;
 const keep=[];
 for(const b of candidates){
   if(b.score<cutoff||keep.length>=300)break;
   if(!keep.some(a=>a.cls===b.cls && overlap(a,b)>.7))keep.push(b);
 }
 ctx.drawImage(base,0,0);
 const W=canvas.width,H=canvas.height;
 const font=Math.min(52,Math.max(10, Math.round(Math.max(W,H)/47)));
 ctx.font='bold '+font+'px Arial';ctx.lineWidth=Math.max(2,font/7);ctx.textBaseline='top';
 const list=el('results');list.replaceChildren();el('count').textContent=String(keep.length);
 if(!keep.length)add(list,'p','No detections at this threshold. Try a lower value or a clearer photo.').className='hint';
 for(const b of keep){
   const color=colors[b.cls%colors.length], title=info.names[b.cls], score=(b.score*100).toFixed(1)+'%';
   const row=add(list,'div','');row.className='row';
   add(row,'span','').style.backgroundColor=color;add(row,'span',title);add(row,'b',score);
 }
 if(!el('boxes').checked)return;
 for(const b of [...keep].reverse()){
   const color=colors[b.cls%colors.length], label=info.names[b.cls]+' '+Math.round(100*b.score)+'%';
   ctx.strokeStyle=color;ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);
   const len=Math.min(W,ctx.measureText(label).width+font*.78),h=font*1.42;
   const x=Math.max(0,Math.min(W-len,b.x1)),y=b.y1>h?b.y1-h:Math.min(b.y1,H-h);
   ctx.fillStyle=color;ctx.fillRect(x,y,len,h);ctx.fillStyle='#fff';ctx.fillText(label,x+font*.37,y+font*.19,Math.max(1,len-font*.65));
 }
}
el('threshold').oninput=render;el('boxes').onchange=render;
async function run(image,w,h,name){
 if(!w||!h)throw Error('Image is empty.');
 candidates=null;const scale=Math.min(1,2048/Math.max(w,h));
 const W=base.width=canvas.width=Math.max(1,Math.round(w*scale));
 const H=base.height=canvas.height=Math.max(1,Math.round(h*scale));
 const c=base.getContext('2d');
 c.fillStyle='#fff';c.fillRect(0,0,W,H);c.drawImage(image,0,0,W,H);
 stopCamera();
 el('empty').hidden=true;stage.classList.remove('empty');canvas.hidden=false;
 ctx.drawImage(base,0,0);el('message').textContent='Detecting objects…';el('count').textContent='…';
 el('results').replaceChildren();el('timing').textContent='Running on CPU';
 await new Promise(f=>setTimeout(f,40));
 const ratio=Math.min(640/W,640/H),dw=Math.max(1,Math.round(W*ratio)),dh=Math.max(1,Math.round(H*ratio));
 const left=Math.floor((640-dw)/2), top=Math.floor((640-dh)/2);
 const g=square.getContext('2d',{willReadFrequently:true});
 g.fillStyle='rgb(114,114,114)';g.fillRect(0,0,640,640);g.drawImage(base,left,top,dw,dh);
 const pixels=g.getImageData(0,0,640,640).data, N=640*640, rgb=new Float32Array(N*3);
 for(let i=0;i<N;i++){
   rgb[i]=pixels[4*i]/255;rgb[N+i]=pixels[4*i+1]/255;rgb[2*N+i]=pixels[4*i+2]/255;
 }
 const tensor=new ort.Tensor('float32',rgb,[1,3,640,640]);
 const start=performance.now(),output=await session.run({[session.inputNames[0]]:tensor});
 const elapsed=performance.now()-start;
 const pred=output[session.outputNames[0]],data=pred.data,n=pred.dims[2];
 if(pred.dims[1]!==info.names.length+4)throw Error('Incompatible model output.');
 const found=[], clamp=(v,lim)=>Math.min(lim,Math.max(0,v));
 for(let i=0;i<n;i++){
   let cls=0,score=data[4*n+i];
   for(let j=1;j<info.names.length;j++){const v=data[(4+j)*n+i];if(v>score){cls=j;score=v}}
   if(!(score>=.05))continue;
   const cx=data[i],cy=data[n+i],hw=data[2*n+i]/2,hh=data[3*n+i]/2;
   const x1=clamp((cx-hw-left)*W/dw,W),x2=clamp((cx+hw-left)*W/dw,W);
   const y1=clamp((cy-hh-top)*H/dh,H),y2=clamp((cy+hh-top)*H/dh,H);
   if(x2>x1&&y2>y1)found.push({x1,x2,y1,y2,area:(x2-x1)*(y2-y1),cls,score});
 }
 pred.dispose();tensor.dispose();
 candidates=found.sort((a,b)=>b.score-a.score);render();
 el('timing').textContent='CPU · '+Math.round(elapsed)+' ms';el('message').textContent=name;
}
async function loadPhoto(file){
 if(!ready||busy||!file)return;
 busy=true;error();controls();
 const url=URL.createObjectURL(file);
 try{
   if(!/^image\/(png|jpeg|webp)$/i.test(file.type))throw Error('Choose a JPG, PNG or WebP image.');
   const image=new Image();image.src=url;await image.decode();
   await run(image,image.naturalWidth,image.naturalHeight,file.name);
 }catch(e){console.error(e.stack);reset();error('Unable to analyze this image. '+e.message)}
 finally{busy=false;controls();URL.revokeObjectURL(url)}
}
el('file').onchange=e=>{loadPhoto(e.target.files[0]);e.target.value=''};
el('open').onclick=el('browse').onclick=()=>el('file').click();
for(const t of ['dragover','drop','dragleave'])stage.addEventListener(t,e=>{
 e.preventDefault();stage.classList.toggle('drag',t==='dragover');
 if(t==='drop')loadPhoto(e.dataTransfer.files[0]);
});
el('camera').onclick=async()=>{
 if(!ready||busy)return;busy=true;error();controls();
 try{
   if(stream){await run(video,video.videoWidth,video.videoHeight,'Camera snapshot');return}
   if(!navigator.mediaDevices?.getUserMedia)throw Error('This browser does not support camera access here.');
   reset();
   stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false});
   video.srcObject=stream;video.hidden=false;el('empty').hidden=true;stage.classList.remove('empty');
   await video.play();el('camera').textContent='Take snapshot';el('message').textContent='Frame the produce, then take a snapshot.';
 }catch(e){console.error(e.stack);reset();error('Camera unavailable. Use Open photo instead. '+e.message)}
 finally{busy=false;controls()}
};
async function boot(){
 report();
 try{
   ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
   const moduleUrl=URL.createObjectURL(new Blob([bytes('glue')],{type:'text/javascript'}));
   const wasmUrl=URL.createObjectURL(new Blob([bytes('wasm')],{type:'application/wasm'}));ort.env.wasm.wasmPaths={mjs:moduleUrl,wasm:wasmUrl};
   session=await ort.InferenceSession.create(bytes('model'),{executionProviders:['wasm'],graphOptimizationLevel:'all'});
   URL.revokeObjectURL(moduleUrl);URL.revokeObjectURL(wasmUrl);
   ready=true;el('status').textContent='CPU ready';el('status').classList.add('ok');controls();
 }catch(e){
   el('status').textContent='Load failed';el('status').classList.add('bad');
   error('Save the complete HTML file, then open it in an up-to-date Chrome or Edge browser. '+e.message);
   console.error(e);
 }
}
boot();
</script>
</body></html>
'''

# Compressed upstream Microsoft license and third-party notices.
NOTICES = b'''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
DmqoBTUUgtqqQG0loDb6z/8C11YHmAUBBQA=
'''

if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Could not build the demo. {exc}")
