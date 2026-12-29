// ONNX Runtime Web is prepended by app.js. A dedicated worker keeps playback responsive.
'use strict';
let session, count;
async function start(msg) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const mjs = URL.createObjectURL(new Blob([msg.glue], {type:'text/javascript'}));
  const wasm = URL.createObjectURL(new Blob([msg.wasm], {type:'application/wasm'}));
  try {
    ort.env.wasm.wasmPaths = {mjs, wasm};
    session = await ort.InferenceSession.create(msg.model, {
      executionProviders:['wasm'], graphOptimizationLevel:'all'
    });
    count = msg.count;
    postMessage({kind:'ready'});
  } finally {
    URL.revokeObjectURL(mjs);
    URL.revokeObjectURL(wasm);
  }
}
async function infer(msg) {
  const n = 640 * 640;
  const rgb = new Float32Array(n * 3);
  for(let i=0; i<n; i++){
    rgb[i] = msg.pixels[4*i]/255;
    rgb[n+i] = msg.pixels[4*i+1]/255;
    rgb[2*n+i] = msg.pixels[4*i+2]/255;
  }
  const input = new ort.Tensor('float32',rgb,[1,3,640,640]);
  let pred;
  try {
    const start = performance.now();
    const outputs = await session.run({[session.inputNames[0]]:input});
    const ms = performance.now()-start;
    pred = outputs[session.outputNames[0]];
    const a = pred.data, len = pred.dims[2];
    if(pred.dims[1] !== 4+count) throw Error('Class list and YOLO output do not match.');
    const found=[];
    const clip = x=>Math.max(0,Math.min(1,x));
    for(let i=0; i<len; i++){
      let cls=0,score=a[4*len+i];
      for(let j=1; j<count; j++){
        const v=a[(4+j)*len+i];
        if(v>score){cls=j;score=v}
      }
      if(!(score>=0.05)) continue;
      const cx=a[i]-msg.left,cy=a[len+i]-msg.top,hw=a[2*len+i]/2,hh=a[3*len+i]/2;
      const x1=clip((cx-hw)/msg.dw),y1=clip((cy-hh)/msg.dh);
      const x2=clip((cx+hw)/msg.dw),y2=clip((cy+hh)/msg.dh);
      if(x2>x1 && y2>y1) found.push({x1,y1,x2,y2,area:(x2-x1)*(y2-y1),cls,score});
    }
    found.sort((a,b)=>b.score-a.score);
    const boxes=[];
    for(const b of found){
      const duplicate = boxes.some(a=>{
        if(a.cls!==b.cls) return false;
        const w=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1));
        const h=Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1));
        return w*h/(a.area+b.area-w*h) > 0.7;
      });
      if(!duplicate) boxes.push(b);
      if(boxes.length>=300) break;
    }
    postMessage({kind:'result',id:msg.id,stamp:msg.stamp,boxes,ms});
  } finally {
    input.dispose();
    if(pred) pred.dispose();
  }
}
self.onmessage = async event=>{
  try {
    if(event.data.kind==='init') await start(event.data);
    else await infer(event.data);
  } catch(err) {
    postMessage({kind:'error',text:String(err.message||err),id:event.data.id});
  }
};
