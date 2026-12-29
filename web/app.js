'use strict';
const $ = id=>document.getElementById(id);
const stage=$('stage'), canvas=$('canvas'), ctx=canvas.getContext('2d'), video=$('video');
const base=document.createElement('canvas'), still=base.getContext('2d');
const input=document.createElement('canvas');
input.width=input.height=640;
const raster=input.getContext('2d',{willReadFrequently:true});
const colors=['#11654c','#a44c17','#215fb4','#7e378a','#b32955','#087379','#6747c7'];
const cameraIcon=$('camera').innerHTML;
let worker, info, ready=false, mode='none', sourceURL=null, stream=null;
let id=0, busy=false, requested=false, nextSample=0, raf=0, firstPlay=false;
let candidates=null, visible=[], samples=[], lastTime=0;
let recorder=null, recording=false, preparing=false;
const videoMode=()=>mode==='video', live=()=>mode==='camera';
const cutoff=()=>Number($('threshold').value)/100;
function bytes(name){
  const b=atob($(name).textContent.trim()),out=new Uint8Array(b.length);
  for(let i=0;i<b.length;i++)out[i]=b.charCodeAt(i);
  $(name).remove();
  return out;
}
function add(p,tag,str){const x=document.createElement(tag);x.textContent=str;p.append(x);return x}
function error(msg=''){$('error').textContent=msg;$('error').hidden=!msg}
function download(blob,name){
  if(!blob)return;
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
function clock(s){
  s=Math.max(0,Math.floor(s||0));
  return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');
}
function report(){
  $('classesN').textContent=info.names.length;
  info.names.forEach((name,i)=>add($('classes'),'span',i+' → '+name));
  if(!Object.keys(info.scores).length){
    $('testnote').textContent='The training run did not include final scores.';
  }else{
    Object.entries(info.scores).forEach(([key,v])=>{
      const box=add($('metrics'),'div',({precision:'Precision',recall:'Recall'})[key]||key);
      box.className='metric';add(box,'b',(100*v).toFixed(1)+'%');
    });
  }
}
function controls(){
  const lock=recording||preparing;
  for(const key of ['open','openVideo','browse','camera'])$(key).disabled=!ready||lock;
  $('clear').disabled=mode==='none'||lock;
  $('camera').innerHTML=live()?'Stop camera':cameraIcon;
  $('camera').classList.toggle('active',live());
  $('transport').hidden=!videoMode();
  $('save').disabled=!candidates||lock;
  $('save').lastChild.textContent=(videoMode()||live())?'Save frame':'Save result';
  $('play').disabled=!videoMode()||video.readyState<2||lock;
  $('play').textContent=video.ended?'Replay':video.paused?'Play':'Pause';
  $('seek').disabled=lock;
  $('rate').disabled=lock;
  $('record').disabled=preparing||!videoMode()||!candidates||!window.MediaRecorder||!canvas.captureStream;
  $('record').textContent=preparing?'Preparing…':recording?'Stop & save':'Save video';
  $('record').classList.toggle('active',recording);
  $('csv').disabled=!samples.length||lock;
  $('threshold').disabled=lock;
  $('boxes').disabled=lock; $('labels').disabled=lock;
  $('what').textContent=(live()||videoMode())?'Objects in frame':'Objects detected';
}
function stopTracks(){
  if(stream)stream.getTracks().forEach(t=>t.stop());
  stream=null;video.srcObject=null;
}
function reset(){
  if(recording||preparing)return;
  ++id;mode='none';cancelAnimationFrame(raf);
  video.pause();stopTracks();video.removeAttribute('src');video.load();
  if(sourceURL)URL.revokeObjectURL(sourceURL);
  sourceURL=null;requested=firstPlay=false;nextSample=lastTime=0;
  candidates=null;visible=[];samples=[];
  $('results').replaceChildren();$('timing').textContent='CPU inference';
  add($('results'),'p','Detected classes and confidence scores will appear here.').className='hint';
  canvas.hidden=true;$('empty').hidden=false;stage.classList.add('empty');
  $('message').textContent='Waiting for a file';$('count').textContent='—';
  $('seek').value=0;$('clock').textContent='0:00';$('clipstatus').textContent='Loading clip…';
  error();controls();
}
function size(w,h,limit){
  const k=Math.min(1,limit/Math.max(w,h));
  canvas.width=base.width=Math.max(2,Math.round(w*k/2)*2);
  canvas.height=base.height=Math.max(2,Math.round(h*k/2)*2);
  $('empty').hidden=true;stage.classList.remove('empty');canvas.hidden=false;
}
function paint(){
  if(mode==='none'||mode==='loading')return;
  const W=canvas.width,H=canvas.height;
  if(mode==='photo')ctx.drawImage(base,0,0,W,H);
  else if(video.readyState>=2)ctx.drawImage(video,0,0,W,H);
  else return;
  if(!$('boxes').checked||!visible.length)return;
  const font=Math.max(10,Math.min(52,Math.round(Math.max(W,H)/44)));
  ctx.font='bold '+font+'px Arial';ctx.lineWidth=Math.max(2,font/7);ctx.textBaseline='top';
  for(let i=visible.length-1;i>=0;i--){
    const b=visible[i],color=colors[b.cls%colors.length];
    const label=info.names[b.cls]+' '+Math.round(b.score*100)+'%';
    const x=b.x1*W,y=b.y1*H;
    ctx.strokeStyle=color;ctx.strokeRect(x,y,(b.x2-b.x1)*W,(b.y2-b.y1)*H);
    if(!$('labels').checked)continue;
    const len=Math.min(W,ctx.measureText(label).width+font*.78),h=font*1.42;
    const tx=Math.max(0,Math.min(W-len,x)),ty=y>h?y-h:Math.min(y,H-h);
    ctx.fillStyle=color;ctx.fillRect(tx,ty,len,h);
    ctx.fillStyle='#fff';ctx.fillText(label,tx+font*.37,ty+font*.19,Math.max(1,len-font*.65));
  }
}
function render(){
  $('percent').textContent=$('threshold').value+'%';
  if(!candidates)return;
  visible=candidates.filter(x=>x.score>=cutoff());
  $('count').textContent=visible.length;
  const list=$('results');list.replaceChildren();
  if(!visible.length)add(list,'p','No detections at this threshold. Try a lower value or a clearer view.').className='hint';
  for(const b of visible){
    const row=add(list,'div','');row.className='row';
    add(row,'span','').style.backgroundColor=colors[b.cls%colors.length];
    add(row,'span',info.names[b.cls]);add(row,'b',(100*b.score).toFixed(1)+'%');
  }
  paint();
}
function sample(){
  if(!ready||mode==='none'||mode==='loading')return;
  if(busy){requested=true;return}
  if(mode!=='photo'&&(video.seeking||video.readyState<2)){requested=true; return}
  requested=false;busy=true;
  const r=Math.min(640/canvas.width,640/canvas.height);
  const dw=Math.max(1,Math.round(canvas.width*r)),dh=Math.max(1,Math.round(canvas.height*r));
  const left=Math.floor((640-dw)/2),top=Math.floor((640-dh)/2);
  raster.fillStyle='#727272';raster.fillRect(0,0,640,640);
  raster.drawImage(mode==='photo'?base:video,left,top,dw,dh);
  const pixels=raster.getImageData(0,0,640,640).data;
  nextSample=performance.now()+200;
  worker.postMessage({kind:'frame',id,pixels,dw,dh,left,top,stamp:videoMode()?video.currentTime:0},[pixels.buffer]);
}
function animate(now){
  if(!(live()||videoMode()))return;
  if(!video.paused&&!video.seeking&&video.readyState>=2){
    paint();
    if(!busy&&now>=nextSample)sample();
    if(videoMode()){
      $('clock').textContent=clock(video.currentTime);
      $('seek').value=video.currentTime;
    }
  }
  raf=requestAnimationFrame(animate);
}
async function resume(){
  try{await video.play()}
  catch(e){if(e.name!=='AbortError')error('Playback was blocked. Press Play to continue.')}
  controls();
}
function invalidate(){
  id++;candidates=null;visible=[];requested=false;
  $('count').textContent='…';$('timing').textContent='Analyzing frame…';
  $('results').replaceChildren();controls();
}
function detectResult(msg){
  busy=false;
  if(msg.id!==id){if(requested)sample();return}
  if(msg.kind==='error'){
    preparing=false;if(recording)finishRecording();
    video.pause();error('Inference failed. '+msg.text);controls();return;
  }
  candidates=msg.boxes;lastTime=msg.stamp;
  $('timing').textContent='CPU · '+Math.round(msg.ms)+' ms';
  render();
  if(videoMode()){
    if(samples.length>=25000)samples.shift();
    samples.push({time:lastTime,threshold:cutoff(),boxes:visible});
    $('clipstatus').textContent=(recording?'Recording · ':'')+samples.length+' frames analyzed';
    if(preparing){beginRecording()}
    else if(firstPlay){firstPlay=false;resume()}
  }
  controls();
  if(requested)sample();
}
async function openMedia(file){
  if(!file||!ready||recording||preparing)return;
  reset();const token=id;
  mode='loading';$('message').textContent='Opening '+file.name;controls();
  sourceURL=URL.createObjectURL(file);
  try{
    if(/^image\/(jpeg|png|webp)$/i.test(file.type)||/\.(jpe?g|webp|png)$/i.test(file.name)){
      const img=new Image();img.src=sourceURL;await img.decode();
      if(id!==token)return;
      size(img.naturalWidth,img.naturalHeight,2048);
      still.fillStyle='#fff';still.fillRect(0,0,base.width,base.height);still.drawImage(img,0,0,base.width,base.height);
      mode='photo';$('message').textContent=file.name;paint();sample();controls();
    }else if(file.type.startsWith('video/')||/\.(mp4|webm|mov|m4v|avi|mkv)$/i.test(file.name)){
      video.src=sourceURL;video.muted=true;
      await loaded();
      if(id!==token)return;
      // Some locally recorded WebM clips omit duration. Scan the end once and rewind.
      if(!Number.isFinite(video.duration)){
        await probeSeek(1e9);
        if(id!==token)return;
        await probeSeek(0);
        if(id!==token)return;
      }
      if(!Number.isFinite(video.duration)||video.duration<=0)throw Error('Cannot read the duration. Use the Python tool for this clip.');
      size(video.videoWidth,video.videoHeight,1280);mode='video';samples=[];
      $('message').textContent=file.name;$('seek').max=video.duration;$('duration').textContent=clock(video.duration);
      video.playbackRate=Number($('rate').value);
      $('tip').textContent=(window.MediaRecorder&&canvas.captureStream)?
        'Save video replays the clip from the start and records a silent WebM. Keep this tab open.':
        'Recording is unavailable here. Use the included Python script for an annotated MP4.';
      firstPlay=true;paint();sample();raf=requestAnimationFrame(animate);controls();
    }else throw Error('Use a JPG, PNG, WebP, MP4 or WebM file.');
  }catch(e){if(token===id){reset();error(e.message)}}
}
function probeSeek(to){
  return new Promise((resolve,reject)=>{
    const t=setTimeout(()=>{video.removeEventListener('seeked',ok);reject(Error('Unable to read clip length.'))},10000);
    function ok(){clearTimeout(t);resolve()}
    video.addEventListener('seeked',ok,{once:true});
    video.currentTime=to;
  });
}
function loaded(){
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(fail,20000);
    function done(){clearTimeout(timer);video.removeEventListener('loadeddata',ok);video.removeEventListener('error',fail)}
    function ok(){done();resolve()}
    function fail(){done();reject(Error('This browser cannot decode the video. Try H.264 MP4, VP8 WebM or the included Python tool.'))}
    video.addEventListener('loadeddata',ok);
    video.addEventListener('error',fail);
    if(video.readyState>=2)ok();
  });
}
async function camera(){
  if(live()){reset();return}
  reset();const token=id;mode='loading';controls();$('message').textContent='Waiting for camera access…';
  try{
    const cam=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false});
    if(id!==token){cam.getTracks().forEach(t=>t.stop());return}
    stream=cam;video.muted=true;video.srcObject=cam;
    await video.play();
    if(id!==token)return;
    size(video.videoWidth,video.videoHeight,1280);mode='camera';$('message').textContent='Live camera';
    controls();sample();raf=requestAnimationFrame(animate);
  }catch(e){if(id===token){reset();error('Allow camera access in your browser or open a saved file. '+e.message)}}
}
function seekTo(t){
  if(!videoMode())return;
  firstPlay=false;invalidate();
  $('clock').textContent=clock(t);
  if(Math.abs(video.currentTime-t)<0.0001&&!video.seeking){paint();sample();return}
  video.currentTime=t;
}
video.addEventListener('seeked',()=>{if(videoMode()){paint();sample();controls()}});
video.addEventListener('play',controls);
video.addEventListener('pause',()=>{
  if(videoMode()&&!video.ended&&!preparing&&!video.seeking){paint();sample()}
  controls();
});
video.addEventListener('ended',()=>{
  if(!videoMode())return;
  $('seek').value=video.duration;$('clock').textContent=clock(video.duration);
  if(recording)finishRecording();
  sample();controls();
});
$('seek').oninput=()=>seekTo(Number($('seek').value));
$('play').onclick=()=>{
  if(!video.paused){video.pause();return}
  if(video.ended){seekTo(0);firstPlay=true}else resume();
};
$('rate').onchange=()=>{video.playbackRate=Number($('rate').value)};
function finishRecording(){
  if(recorder&&recorder.state!=='inactive')recorder.stop();
  recording=false;preparing=false;controls();
}
async function beginRecording(){
  preparing=false;const chunks=[];
  const mime=['video/webm;codecs=vp8','video/webm;codecs=vp9','video/webm'].find(s=>MediaRecorder.isTypeSupported(s));
  let capture;
  try{
    if(!mime)throw Error('No WebM encoder is available in this browser.');
    capture=canvas.captureStream(24);recorder=new MediaRecorder(capture,{mimeType:mime,videoBitsPerSecond:3400000});
    const rec=recorder;
    rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
    rec.onstop=()=>{
      capture.getTracks().forEach(t=>t.stop());
      if(chunks.length)download(new Blob(chunks,{type:'video/webm'}),'Harvest_video.webm');
      else error('Video was empty. Try the included Python video tool.');
      if(recorder===rec){recorder=null;recording=false;controls()}
    };
    rec.onerror=()=>{finishRecording();error('Could not record. Use the Python video tool.')};
    rec.start(1000);recording=true;controls();paint();
    await video.play();
  }catch(e){
    if(capture)capture.getTracks().forEach(t=>t.stop());
    finishRecording();error('Recording failed. '+e.message);
  }
}
$('record').onclick=()=>{
  if(recording){finishRecording();video.pause();return}
  if(!videoMode()||preparing)return;
  preparing=true;video.pause();video.playbackRate=1;$('rate').value='1';$('boxes').checked=true;
  samples=[];seekTo(0);controls();
};
function saveCSV(){
  const rows=['sample,time_s,threshold,objects,class_id,export_label,confidence,x1,y1,x2,y2'];
  samples.forEach((s,i)=>{
    const lead=[i+1,s.time.toFixed(3),s.threshold,s.boxes.length];
    if(!s.boxes.length)rows.push(lead.join(',')+',,,,,,,');
    for(const b of s.boxes){
      const name=String(info.names[b.cls]).replace(/^[=+@-]/,"'").replace(/"/g,'""');
      rows.push([...lead,b.cls,'"'+name+'"',...[b.score,b.x1,b.y1,b.x2,b.y2].map(x=>x.toFixed(5))].join(','));
    }
  });
  download(new Blob([rows.join('\r\n')],{type:'text/csv'}),'Harvest_frames.csv');
}
$('csv').onclick=saveCSV;
$('threshold').oninput=render;$('boxes').onchange=paint;$('labels').onchange=paint;
$('save').onclick=()=>canvas.toBlob(b=>download(b,'Harvest_frame.png'),'image/png');
$('clear').onclick=reset;$('camera').onclick=camera;
$('file').onchange=e=>{const file=e.target.files[0];e.target.value='';openMedia(file)};
function choose(types){$('file').accept=types;$('file').click()}
$('open').onclick=()=>choose('image/png,image/jpeg,image/webp');
$('openVideo').onclick=()=>choose('video/*,.mp4,.webm,.mov,.m4v');
$('browse').onclick=()=>choose('image/png,image/jpeg,image/webp,video/*');
for(const type of ['dragover','drop','dragleave'])stage.addEventListener(type,e=>{
  e.preventDefault();stage.classList.toggle('drag',type==='dragover');
  if(type==='drop')openMedia(e.dataTransfer.files[0]);
});
$('reportBtn').onclick=()=>$('report').showModal();$('close').onclick=()=>$('report').close();
$('license').onclick=()=>{
  const raw=atob($('notices').textContent.trim());
  download(new Blob([Uint8Array.from(raw,c=>c.charCodeAt(0))],{type:'text/plain'}),'Software_notices.txt');
};
window.addEventListener('pagehide',()=>{stopTracks();if(worker)worker.terminate()});
function failed(msg){
  ready=false;$('status').textContent='Load failed';$('status').classList.add('bad');
  error('Could not start the detector. Extract the whole ZIP and open OPEN.html in Chrome or Edge. '+msg);controls();
}
function boot(){
  try{
    info=JSON.parse(new TextDecoder().decode(bytes('meta')));report();
    const code=new Blob([bytes('runtime'),'\n',bytes('worker')],{type:'text/javascript'});
    const url=URL.createObjectURL(code);
    worker=new Worker(url);
    worker.onerror=e=>failed(e.message||'Worker could not start.');
    worker.onmessage=e=>{
      const msg=e.data;
      if(msg.kind==='ready'){
        URL.revokeObjectURL(url);ready=true;$('status').textContent='CPU ready';$('status').classList.add('ok');controls();
      }else if(!ready){failed(msg.text)}else detectResult(msg);
    };
    const model=bytes('model'),glue=bytes('glue'),wasm=bytes('wasm');
    worker.postMessage({kind:'init',model,glue,wasm,count:info.names.length},[model.buffer,glue.buffer,wasm.buffer]);
  }catch(e){failed(e.message)}
}
boot();
