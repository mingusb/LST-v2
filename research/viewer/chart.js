"use strict";
const $=id=>document.getElementById(id), clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const C={gold:"#ffca87",cyan:"#78dcd6",blue:"#a7b8ff",ink:"#e5eef7",line:"#263343",muted:"#a5b5c7",bad:"#ff9a84"};
const decimals=(x,n=2)=>Number(x).toFixed(n);
const stepLabel=i=>Number(i).toLocaleString("en-US");
function onResize(f){
 let frame=0; window.addEventListener("resize",()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(f)});
}
function fillSelect(id,options,pick){
 const el=$(id);el.replaceChildren();
 for(const [k,v] of options)el.add(new Option(v,k));
 if(pick!=null&&options.some(x=>String(x[0])===String(pick)))el.value=pick;
}
function setupCanvas(canvas){
 const box=canvas.getBoundingClientRect(), ratio=Math.min(2,devicePixelRatio||1);
 const w=Math.max(64,Math.round(box.width)), h=Math.max(48,Math.round(box.height));
 if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
  canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
 }
 const ctx=canvas.getContext("2d");ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);
 return {ctx,w,h};
}
function axisText(y){
 const v=Math.abs(y);return v===0?"0":v>=100?String(Math.round(y)):v<.001?y.toExponential(0):String(Number(y.toFixed(v<1?3:2)));
}
function plot(canvas,{series,start=0,end,low,high,log=false,threshold=null,tick=null,marks=[],yTicks=null,xLabel=stepLabel,band=null}){
 const {ctx:c,w,h}=setupCanvas(canvas);
 const ticks=yTicks||Array.from({length:5},(_,i)=>log?
     low*Math.pow(high/low,i/4):low+(high-low)*i/4);
 let labels=ticks.map(axisText);
 if(new Set(labels).size<new Set(ticks).size){
  // A controller can stay within a few float32 increments of its reference.
  // Add only as many digits as are needed to distinguish adjacent marks.
  for(let precision=3;precision<=15;precision++){
   labels=ticks.map(v=>String(+v.toPrecision(precision)));
   if(new Set(labels).size===new Set(ticks).size)break;
  }
 }
 c.font="12px 'Segoe UI',sans-serif";
 const labelWidth=Math.max(...labels.map(v=>Math.ceil(c.measureText(v).width)));
 const L=Math.max(w<420?41:56,labelWidth+12),R=12,T=13,B=26,W=w-L-R,H=h-T-B;
 const X=i=>L+W*(i-start)/(end-start||1),map=v=>log?Math.log10(Math.max(low,v)):v;
 const Y=v=>T+H*(1-(map(v)-map(low))/(map(high)-map(low)||1));
 c.font="12px 'Segoe UI',sans-serif";c.fillStyle=C.muted;c.textBaseline="middle";c.textAlign="right";
 for(const [i,v] of ticks.entries()){
  const y=Y(v);c.strokeStyle=C.line;c.beginPath();c.moveTo(L,y);c.lineTo(w-R,y);c.stroke();
  c.fillText(labels[i],L-8,y);
 }
 const n=Math.min(Math.max(2,Math.floor(W/120)),8,Math.max(1,end-start));
 c.textBaseline="bottom";
 for(let i=0;i<=n;i++){
  const index=Math.round(start+(end-start)*i/n);
  c.textAlign=i===0?"left":i===n?"right":"center";
  c.fillText(xLabel(index+1),X(index),h-1);
 }
 c.save();c.beginPath();c.rect(L,T-1,W,H+2);c.clip();
 if(band){
  const lo=Y(band[0]),hi=Y(band[1]);
  if(Math.abs(lo-hi)>1.5){
   c.fillStyle="#6dcfcf16";c.fillRect(L,hi,W,lo-hi);
   c.strokeStyle="#78dcd680";c.lineWidth=1;
   for(const y of [lo,hi]){c.beginPath();c.moveTo(L,y);c.lineTo(w-R,y);c.stroke()}
  }
 }
 if(threshold!=null){
  c.setLineDash([5,4]);c.strokeStyle=C.bad;c.beginPath();c.moveTo(L,Y(threshold));c.lineTo(L+W,Y(threshold));c.stroke();c.setLineDash([]);
 }
 for(const m of marks){
  if(m.t<start||m.t>end)continue;
  c.strokeStyle=m.color||C.muted;c.lineWidth=1;c.setLineDash([4,4]);c.beginPath();c.moveTo(X(m.t),T);c.lineTo(X(m.t),T+H);c.stroke();c.setLineDash([]);
 }
 for(const s of series){
  c.lineWidth=s.width||1.7;c.strokeStyle=s.color;c.globalAlpha=s.opacity??1;c.lineJoin="round";c.setLineDash(s.dash||[]);
  c.beginPath();let visible=false;
  for(let i=start;i<=end;i++){
   const v=s.data[i]; if(v==null||!Number.isFinite(v)){visible=false;continue}
   if(visible)c.lineTo(X(i),Y(v));else c.moveTo(X(i),Y(v));visible=true;
  }
  c.stroke();
 }
 c.globalAlpha=1;c.setLineDash([]);
 if(tick!=null&&tick>=start&&tick<=end){
  const x=X(tick);
  c.strokeStyle="#e5edf6a8";c.lineWidth=1;c.beginPath();c.moveTo(x,T);c.lineTo(x,T+H);c.stroke();
  for(const s of series){
   const v=s.data[tick];if(v==null||!Number.isFinite(v))continue;
   c.fillStyle=s.color;c.beginPath();c.arc(x,Y(v),3.5,0,2*Math.PI);c.fill();
  }
 }
 c.restore();
 canvas.pick=x=>Math.round(start+(end-start)*clamp((x-canvas.getBoundingClientRect().left-L)/W,0,1));
}
function track(canvas,cb){
 const select=e=>{if(canvas.pick)cb(canvas.pick(e.clientX),e)};
 canvas.addEventListener("pointerdown",e=>{canvas.setPointerCapture(e.pointerId);select(e)});
 canvas.addEventListener("pointermove",e=>{if(e.buttons===1||e.pointerType==="mouse"&&canvas.dataset.hover)select(e)});
}
function from64(text){
 return Uint8Array.fromBase64?Uint8Array.fromBase64(text):Uint8Array.from(atob(text),c=>c.charCodeAt(0));
}
async function inflateData(text){
 if(!window.DecompressionStream)throw Error("Open in a browser with support for compressed streams.");
 const source=new Blob([from64(text)]).stream().pipeThrough(new DecompressionStream("deflate"));
 return new Uint8Array(await new Response(source).arrayBuffer());
}
function packedData(table,id,encoded){
 // Parsing a data file must never require eval or a third-party library.
 if(!["probes","flightData","filmAudit","sensorData"].includes(table)||!/^[-a-z0-9_]+$/i.test(id))
    throw Error("Unexpected measurement key");
 document.currentScript.decoded=inflateData(encoded).then(data=>{
   window[table][id]=JSON.parse(new TextDecoder().decode(data));
 });
}
function scriptData(url){
 return new Promise((res,rej)=>{
  const s=document.createElement("script");s.src=url;
  s.onload=()=>{s.remove();res(s.decoded)};s.onerror=()=>{s.remove();rej(new Error("Could not open "+url))};
  document.body.append(s);
 });
}
