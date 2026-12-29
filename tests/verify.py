"""Offline verification. Run python tests/verify.py from the extracted project."""
from pathlib import Path
import hashlib, json, sys, zipfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import build

def check(ok, label):
    if not ok: raise SystemExit("FAILED: "+label)
    print("OK",label)

models=ROOT/'models'
manifest=json.loads((models/'manifest.json').read_text())
names=json.loads((models/'metadata.json').read_text())['names']
check(len(names)==manifest['class_count'],'metadata matches output class count')
for ext in ['pt','onnx']:
    if not manifest[ext+'_sha256']:continue
    file=models/('best.'+ext)
    check(hashlib.sha256(file.read_bytes()).hexdigest()==manifest[ext+'_sha256'],file.name)
    if ext=='pt':
        with zipfile.ZipFile(file) as z:check(z.testzip() is None,'checkpoint container integrity')
for html in [ROOT/'OPEN.html',ROOT/'original'/'FruitVeg_Demo.html']:
    if html.name!='OPEN.html' and not html.is_file():continue
    model,meta=build.read_legacy(html)
    check(model==(models/'best.onnx').read_bytes() and meta['names']==names,html.name+' matches ONNX and labels')
check(b'id="openVideo"' in (ROOT/'OPEN.html').read_bytes(),'video control is present')
