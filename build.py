"""Build the offline HTML and a shareable ZIP, using only Python's standard library."""
from __future__ import annotations
import argparse
import base64
import binascii
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile
import sys

HERE = Path(__file__).resolve().parent
DEFAULT = Path.home() / 'FruitVeg'
PROJECT = 'FruitVeg'
VENDOR = HERE / 'vendor'

def encode(raw):
    return base64.b64encode(raw).decode('ascii')

def read_legacy(file):
    """Read only the two binary data sections. No HTML or JavaScript is executed."""
    if file.stat().st_size > 128 * 1024**2:
        raise ValueError('The original demo should be about 30 MB.')
    raw = file.read_bytes()
    def data(name):
        pattern = rb'<script\b[^>]*\bid=["\x27]' + name + rb'["\x27][^>]*>([^<]+)</script>'
        match = re.search(pattern,raw,re.I)
        if not match:
            raise ValueError("Choose the complete original FruitVeg_Demo.html.")
        return base64.b64decode(b''.join(match.group(1).split()),validate=True)
    meta = json.loads(data(b'meta'))
    model = data(b'model')
    if len(model) < 10000:
        raise ValueError("The embedded model is incomplete.")
    return model,validate_metadata(meta)

def validate_metadata(meta):
    names=meta['names']
    if not isinstance(names,list) or not 1 <= len(names) <= 1000:
        raise ValueError("Invalid class list")
    scores={}
    for key in ('precision','recall','mAP50','mAP50-95'):
        if key in meta.get('scores',{}):
            n=float(meta['scores'][key])
            if math.isfinite(n) and 0<=n<=1:
                scores[key]=n
    return {'names':[str(x) for x in names], 'scores':scores if len(scores)==4 else {}}

def html(model, meta):
    web=HERE/'web'
    page=(web/'template.html').read_text(encoding='utf-8')
    payload={
        'STYLES':(web/'styles.css').read_text(encoding='utf-8'),
        'APPLICATION':(web/'app.js').read_text(encoding='utf-8'),
        'WORKER':encode((web/'detector.js').read_bytes()),
        'ORT':encode((VENDOR/'ort.wasm.min.js').read_bytes().split(b'//# sourceMappingURL=')[0]),
        'WASM':encode((VENDOR/'ort-wasm-simd-threaded.wasm').read_bytes()),
        'GLUE':encode((VENDOR/'ort-wasm-simd-threaded.mjs').read_bytes()),
        'NOTICES':encode((VENDOR/'runtime_license.txt').read_bytes()+b'\n'+(VENDOR/'notices.txt').read_bytes()),
        'META':encode(json.dumps(meta,ensure_ascii=False).encode()) if meta else '',
        'MODEL':encode(model) if model else ''
    }
    for key, val in payload.items():
        page=page.replace('@@'+key+'@@',val)
    if re.search(r'@@[A-Z]+@@',page):
        raise ValueError('An unresolved template placeholder remains.')
    return page.encode('utf-8')

def pick(directory,fn):
    for loc in (directory, directory/'models',directory/'original'):
        if (loc/fn).is_file():
            return loc/fn
    return None

def write_atomic(file,content):
    temp=file.with_suffix(file.suffix+'.part')
    temp.write_bytes(content)
    temp.replace(file)

def build(folder, output, *, require_both=False):
    output.mkdir(parents=True,exist_ok=True)
    legacy=pick(folder,'FruitVeg_Demo.html')
    weights=pick(folder,'best.pt')
    existing=pick(folder,'best.onnx')
    if require_both and not (weights and legacy):
        raise FileNotFoundError(f"Need both best.pt and FruitVeg_Demo.html in {folder}. "
             "If you only have the original HTML, run build.py without --both.")
    model=meta=None
    if legacy:
        model,meta=read_legacy(legacy)
    elif existing:
        model=existing.read_bytes()
        metadata=existing.with_name("metadata.json")
        meta=validate_metadata(json.loads(metadata.read_text(encoding='utf-8')))
    else:
        raise FileNotFoundError("No trained model found. Run make_demo.py on the trainer, or choose the folder containing FruitVeg_Demo.html.")
    if weights and weights.stat().st_size<100000:
        raise ValueError('The PyTorch checkpoint looks incomplete.')
    page=html(model,meta)
    print("Building offline HTML and ZIP...",flush=True)
    archive=output/'FruitVeg_Complete.zip'
    part=archive.with_suffix('.zip.part')
    with zipfile.ZipFile(part,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        def add(name,data):
            z.writestr(PROJECT+'/'+name,data)
        for file in ['START_HERE.txt','README.md','BUILD_ON_WINDOWS.cmd','build.py','train.py',
                     'make_demo.py','predict.py','requirements.txt','models/README.txt']:
            add(file,(HERE/file).read_bytes())
        for sub in ('web','vendor','tests','docs','results'):
            for f in sorted((HERE/sub).glob('*')):
                if f.is_file() and not f.name.startswith('.') and f.suffix in ('.py','.js','.mjs','.css','.html','.md','.txt','.wasm','.ipynb','.csv','.json'):
                    add(sub+'/'+f.name,f.read_bytes())
        add('OPEN.html',page)
        if model:
            add('models/best.onnx',model)
            add('models/metadata.json',json.dumps(meta,indent=2).encode())
            if weights:
                add('models/best.pt',weights.read_bytes())
            if legacy:
                add('original/FruitVeg_Demo.html',legacy.read_bytes())
            add('models/manifest.json',json.dumps({
                'source':'Original HTML' if legacy else 'ONNX',
                'onnx_sha256':hashlib.sha256(model).hexdigest(),
                'pt_sha256':hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None,
                'class_count':len(meta['names'])},indent=2).encode())
    with zipfile.ZipFile(part) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f'Failed ZIP validation for {bad}')
    part.replace(archive)
    if model:
        write_atomic(output/'FruitVeg_Video.html',page)
        print('Standalone browser app:',output/'FruitVeg_Video.html')
        print('PyTorch checkpoint included:',bool(weights))
    print('ZIP ready:',archive,flush=True)
    return archive

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from',dest='folder',type=Path,help='Directory containing the original demo and optional best.pt')
    parser.add_argument('--out',type=Path,help='Destination for the ZIP and HTML')
    parser.add_argument('--both',action='store_true',help='Require the trained best.pt and original demo HTML')
    opt=parser.parse_args()
    source=opt.folder or (HERE if pick(HERE,'FruitVeg_Demo.html') or pick(HERE,'best.onnx') else DEFAULT)
    build(source.resolve(),(opt.out or DEFAULT).resolve(),require_both=opt.both)

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError,RuntimeError,binascii.Error) as ex:
        sys.exit(f'Could not finish. {ex}')
