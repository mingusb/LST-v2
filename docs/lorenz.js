"use strict";
const cache=new Map(), pending=new Map(), SIZE=lorenz.sites, N=lorenz.t;
const maps=["truth","a","b","difference"];
const modelSet=()=>lorenz.models[$("seed").value];
const picked=k=>modelSet()[$("model"+k).value];
const measured=k=>picked(k).values[+$("sample").value];
const site=()=>+$("site").value;
let arrays=null,stamp=0,span=600,step=207,playing=false,last=0;
const raster={},paths={};
window.rawFlight=(id,encoded)=>{
 const data=Uint8Array.fromBase64?Uint8Array.fromBase64(encoded):
  Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
 if(data.byteLength!==SIZE*N*4)throw Error("Incomplete path");
 cache.set(id,new Float32Array(data.buffer,data.byteOffset,N*SIZE));
};
function unpackFlight(bytes,order,power){
 const length=N*SIZE;
 if(bytes.length!==8*length)throw Error("Incomplete trajectory");
 const value=new Float32Array(length);
 const bits=new Int32Array(value.buffer),x=new Int32Array(length);
 const scale=2**power;
 const read=i=>{
   const a=bytes[i]|bytes[i+length]<<8|bytes[i+2*length]<<16|bytes[i+3*length]<<24;
   return (a>>>1)^-(a&1);
 };
 for(let i=0;i<length;i++)x[i]=read(i);
 // Integer prefix sums undo the time differences, modulo 2^32.
 for(let k=0;k<order;k++)for(let i=SIZE;i<length;i++)x[i]+=x[i-SIZE];
 for(let i=0;i<length;i++){
   value[i]=x[i]/scale;
   // Restore the low bits, including the sign of zero, exactly.
   bits[i]+=read(i+4*length);
 }
 return value;
}
function packedFlight(id,order,power,encoded){
 document.currentScript.decoded=inflateData(encoded).then(data=>{
   cache.set(id,unpackFlight(data,order,power));
 });
}
async function get(key){
 if(cache.has(key))return cache.get(key);
 if(!pending.has(key)){
   const url="data/lorenz/"+key;
   const open=async()=>{
     if(!lorenz.binary)return scriptData(url+".js");
     if(location.protocol==="file:")throw Error("Open the Pages version via HTTP, or run the original viewer locally.");
     const reply=await fetch(url+".bin");
     if(!reply.ok)throw Error("Could not open "+key);
     const bytes=new Uint8Array(await reply.arrayBuffer());
     const stream=new Blob([bytes.subarray(2)]).stream().pipeThrough(new DecompressionStream("deflate"));
     const unpacked=new Uint8Array(await new Response(stream).arrayBuffer());
     cache.set(key,unpackFlight(unpacked,bytes[0],(bytes[1]<<24)>>24));
   };
   pending.set(key,open().finally(()=>pending.delete(key)));
 }
 await pending.get(key);
 if(!cache.has(key))throw Error("Could not read "+key);
 return cache.get(key);
}
function resetOptions(){
 const opts=Object.entries(modelSet()).map(([k,row])=>[k,row.name]);
 fillSelect("modelA",opts,$("modelA").value||"lrt");
 fillSelect("modelB",opts,$("modelB").value||"no_feedback");
 if($("modelA").value===$("modelB").value)$("modelB").value=$("modelA").value==="no_feedback"?"lrt":"no_feedback";
 disableSame();
}
function disableSame(){
 for(const [k,j] of [["A","B"],["B","A"]]){
  for(const el of $("model"+k).options)el.disabled=el.value===$("model"+j).value;
 }
}
function calc(truth,a,b){
 const difference=new Float32Array(N*SIZE),errorA=new Float32Array(N*SIZE),errorB=new Float32Array(N*SIZE);
 const d=lorenz.std[+$("sample").value];paths.a=[];paths.b=[];paths.gap=[];
 for(let t=0;t<N;t++){
  let ua=0,ub=0,z=0;
  for(let s=0;s<SIZE;s++){
   const j=t*SIZE+s;
   errorA[j]=a[j]-truth[j];errorB[j]=b[j]-truth[j];difference[j]=a[j]-b[j];
   ua+=errorA[j]*errorA[j];ub+=errorB[j]*errorB[j];z+=difference[j]*difference[j];
  }
  paths.a.push(Math.sqrt(ua/SIZE)/d);paths.b.push(Math.sqrt(ub/SIZE)/d);paths.gap.push(Math.sqrt(z/SIZE));
 }
 return {truth,a,b,difference,errorA,errorB};
}
async function reload(){
 const n=++stamp;pause();disableSame();$("load").textContent="Opening the forecast arrays…";
 const ids=["truth_"+$("sample").value,measured("A").key,measured("B").key];
 try{
  const values=await Promise.all(ids.map(get));
  if(n!==stamp)return;
  arrays=calc(...values);
  for(const k of cache.keys())if(!ids.includes(k))cache.delete(k);
  $("rows").replaceChildren();
  for(const k of ["A","B"]){
   const r=measured(k),a=picked(k).name;
   $("name"+k).textContent=k+"   /   "+a;$("valid"+k).textContent=r.valid+" valid steps";
   const row=$("rows").insertRow();
   [a,stepLabel(r.valid),decimals(r.energy,4),decimals(r.late,4),decimals(r.spectral,4)].forEach((v,i)=>{
    const td=row.insertCell();td.textContent=v;if(!i)td.className=k==="A"?"water":"amber";
   });
  }
  $("load").textContent="";rebuild();
 }catch(e){$("load").textContent=e.message}
}

const stops=[[25,87,146],[68,165,201],[72,119,160],[21,29,40],[161,94,55],[236,151,81],[255,232,157]];
function palette(points){
 const out=[];
 for(let i=0;i<=255;i++){
  const pos=(points.length-1)*i/255,k=Math.min(points.length-2,Math.floor(pos)),s=pos-k;
  out.push(points[k].map((v,j)=>Math.round((1-s)*v+s*points[k+1][j])));
 }
 return out;
}
const positive=palette([[24,53,97],[51,105,154],[75,145,175],[78,158,163],[152,186,151],[230,177,100],[255,223,161],[255,245,208]]);
const signed=palette(stops);
function buildRaster(key,source,center,range,lut){
 const cols=Math.min(span,2400), off=document.createElement("canvas");
 off.width=cols;off.height=SIZE;
 const g=off.getContext("2d"),img=g.createImageData(cols,SIZE);
 for(let x=0;x<cols;x++){
  const t=Math.round(x*(span-1)/(cols-1));
  for(let row=0;row<SIZE;row++){
   const val=source[t*SIZE+row],idx=(row*cols+x)*4;
   const rgb=lut[clamp(Math.round(127.5+127.5*(val-center)/range),0,255)];
   img.data[idx]=rgb[0];img.data[idx+1]=rgb[1];img.data[idx+2]=rgb[2];img.data[idx+3]=255;
  }
 }
 g.putImageData(img,0,0);raster[key]=off;
}
function rebuild(){
 if(!arrays)return;
 const err=$("showErr").checked;
 const s=span<=200?2.5:span<=600?7:10;
 $("scale").textContent="±"+s+" state units";
 for(const k of ["A","B"])$("name"+k).textContent=k+"   /   "+picked(k).name+(err?"   −   reference":"");
 for(const key of maps){
  if(key==="difference")buildRaster(key,arrays[key],0,s,signed);
  else if(err&&key!=="truth")buildRaster(key,arrays[key==="a"?"errorA":"errorB"],0,s,signed);
  else buildRaster(key,arrays[key],2,10,positive);
 }
 trace();
}
function trace(){
 if(!arrays)return;
 const s=site();
 for(const v of ["a","b","truth"])paths["trace"+v]=Array.from({length:span},(_,t)=>arrays[v][t*SIZE+s]);
 paint();
}
function paint(){
 if(!arrays)return;
 const s=site(); step=clamp(Math.round(step),0,span-1);
 const index=step*SIZE+s;
 $("time").value=step+1;$("step").textContent="Step "+stepLabel(step+1);
 $("selected").textContent="Site "+(s+1)+"   /   Simulator";
 for(const [el,k] of [["vT","truth"],["vA","a"],["vB","b"],["vDiff","difference"]])$(el).textContent=decimals(arrays[k][index],5);
 $("gap").textContent=decimals(paths.gap[step],5);
 for(const key of maps){
  const el=$(key),{ctx:c,w,h}=setupCanvas(el);
  c.imageSmoothingEnabled=false;c.drawImage(raster[key],0,0,w,h);
  const x=(step+.5)*w/span,y=(s+.5)*h/SIZE;
  c.strokeStyle="#07112288";c.lineWidth=3;c.beginPath();c.moveTo(x,0);c.lineTo(x,h);c.stroke();
  c.strokeStyle="#fff";c.lineWidth=1;c.stroke();
  c.strokeStyle="#ffffff99";c.setLineDash([3,3]);c.beginPath();c.moveTo(0,y);c.lineTo(w,y);c.stroke();c.setLineDash([]);
  el.pick=mx=>Math.floor(clamp((mx-el.getBoundingClientRect().left)/w,0,.99999)*span);
 }
 plot($("sitePlot"),{series:[{data:paths.tracetruth,color:C.ink,width:2.1},{data:paths.tracea,color:C.cyan},{data:paths.traceb,color:C.gold,dash:span<601?[5,3]:[]}],low:-12,high:16,end:span-1,tick:step});
 plot($("lossPlot"),{series:[{data:paths.a,color:C.cyan},{data:paths.b,color:C.gold}],low:1e-6,high:3,end:span-1,threshold:.5,log:true,yTicks:[1e-6,.0001,.01,.5,3],tick:step});
}
function zoom(n){
 span=n;step=Math.min(step,span-1);$("time").max=span;
 document.querySelectorAll("[data-end]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.end)===span));
 rebuild();
}
function pause(){playing=false;$("play").textContent="Play"}
function animate(now){
 if(!playing)return;
 if(now-last>=33){
  step+=Math.max(1,Math.round(span/600));if(step>=span)step=0;paint();last=now;
 }
 requestAnimationFrame(animate);
}
fillSelect("seed",Object.keys(lorenz.models).map(x=>[x,x]));
fillSelect("sample",Array.from({length:lorenz.n},(_,i)=>[i,"Start "+(i+1)]));
fillSelect("site",Array.from({length:SIZE},(_,s)=>[s,"Site "+(s+1)]));
resetOptions();zoom(600);reload();
$("time").oninput=e=>{pause();step=Number(e.target.value)-1;paint()};
$("seed").onchange=()=>{resetOptions();reload()};
for(const id of ["sample","modelA","modelB"])$(id).onchange=reload;
$("site").onchange=trace;$("showErr").onchange=rebuild;
document.querySelectorAll("[data-end]").forEach(b=>b.onclick=()=>zoom(Number(b.dataset.end)));
$("play").onclick=()=>{if(playing)pause();else{playing=true;$("play").textContent="Pause";requestAnimationFrame(animate)}};
for(const id of maps)track($(id),(i,e)=>{
 pause();step=i;const r=$(id).getBoundingClientRect();
 $("site").value=clamp(Math.floor((e.clientY-r.top)/r.height*SIZE),0,SIZE-1);trace();
});
for(const id of ["sitePlot","lossPlot"])track($(id),i=>{pause();step=i;paint()});
onResize(paint);
