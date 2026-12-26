"use strict";
const {movieRoot,flights}=window.filmIndex;
const film=$("movie"), screenEl=$("screen"), ctx=screenEl.getContext("2d",{alpha:false});
window.flightData={};window.sensorData={};
const labels=[["native","Native forecast · t + 1"],["actual","Kerr simulator · t + 1"],["input","Probe camera · t"],["pose","Projected camera · t + 1"]];
const tile={input:[0,0],native:[1,0],actual:[0,1],pose:[1,1]};
const choice=id=>$(id).value, put=(id,v)=>$(id).textContent=v;
const fmt=(v,n=3)=>Number(v).toFixed(n);
let run=null,token=0,callback=null,which=-1,expected=null,pixels=null,tileSize=0;
const tIndex=()=>Math.max(0,which);
const get=(k,i=tIndex())=>run.series[k][i];
const tab=[
 ["Radius · M","Radius",3],["Horizon · M","Horizon",3],["Latitude","Lat",1,"°"],
 ["Azimuth","Lon",1,"°"],["Spin","Spin",3]
];
const panel=tab.map(([name,key,n,unit])=>{
 const tr=$("telemetry").insertRow();
 tr.insertCell().textContent=name;
 const real=tr.insertCell(),estimate=tr.insertCell();
 return ()=>{real.textContent=fmt(get("actual"+key),n)+(unit||"");estimate.textContent=fmt(get("model"+key),n)+(unit||"")};
});
function file(group,name){return movieRoot+group+"/"+name+".mp4"}
function setVisible(id,show){$(id).hidden=!show}
function resetLayout(){
 flightAddress.close();previewStrip.hide();
 const mode=choice("layout"),wipe=mode==="wipe";
 for(const id of ["blade","wipe"])setVisible(id,wipe);
 setVisible("leftTag",mode!=="error");setVisible("rightTag",mode==="pair"||wipe);
 setVisible("errTag",mode==="error");
 $("right").disabled=mode==="solo";
 const label=v=>labels.find(x=>x[0]===v)[1];
 put("leftTag",label(choice("left")));put("rightTag",label(choice("right")));
 $("blade").style.left=(+choice("wipe")/10)+"%";
 $("lens").style.aspectRatio=mode==="pair"?"4":"2";
 paint();
}
function paint(){
 if(!run||!film.videoWidth||film.readyState<2)return;
 const w=film.videoWidth>>1,h=film.videoHeight>>1;
 const mode=choice("layout");
 const width=mode==="pair"?2*w:w;
 if(screenEl.width!==width||screenEl.height!==h){
  screenEl.width=width;
  screenEl.height=h;
 }
 paintSources(ctx,film,0,0,w,h);
}
function paintSources(ctx,source,x,y,w,h){
 const a=choice("left"),b=choice("right"),mode=choice("layout");
 function show(id,dx=0){
   const [cx,cy]=tile[id];ctx.drawImage(source,x+cx*w,y+cy*h,w,h,dx,0,w,h);
 }
 ctx.globalCompositeOperation="source-over";
 if(mode==="wipe"){
   const at=Math.round(w*Number(choice("wipe"))/1000);
   show(b);ctx.save();ctx.beginPath();ctx.rect(0,0,at,h);ctx.clip();show(a);ctx.restore();
 }else if(mode==="pair"){
   show(a);show(b,w);ctx.fillStyle="#6c737e";ctx.fillRect(w-1,0,1.5,h);
 }else if(mode==="error"){
   show(a);ctx.globalCompositeOperation="difference";show(b);
   ctx.globalCompositeOperation="source-over";
 }else{show(a)}
}
function drawSensors(){
 if(!pixels||which<0)return;
 for(const [id,key] of [["inputCam","sensor"],["modelCam","direct"],["futureCam","actual"]]){
  const dc=$(id).getContext("2d"),v=dc.createImageData(64,32);
  const rgb=pixels[key],offset=which*tileSize;
  if(!rgb||offset+tileSize>rgb.length)continue;
  for(let i=0,j=0;i<tileSize;i+=3,j+=4){
   v.data[j]=rgb.charCodeAt(offset+i);
   v.data[j+1]=rgb.charCodeAt(offset+i+1);
   v.data[j+2]=rgb.charCodeAt(offset+i+2);
   v.data[j+3]=255;
  }
  dc.putImageData(v,0,0);
 }
}
let pilotRGB=null;
function pilotReadout(){
 const g=run?.geometry,nav=g?.navigation;
 if(!nav||!pilotRGB)return;
 const n=nav.trace.length,j=clamp(Math.floor(tIndex()*n/g.impulse_frame),0,n-1);
 const q=nav.trace[j];
 $("packet").value=j;
 const c=$("pilotCam").getContext("2d"),image=c.createImageData(64,32);
 for(let p=0;p<64*32;p++){
    for(let k=0;k<3;k++)image.data[p*4+k]=pilotRGB.charCodeAt(j*6144+p*3+k);
    image.data[p*4+3]=255;
 }
 c.putImageData(image,0,0);
 put("packetTime","Input "+q.frame+"  →  Target "+q.target+" of "+n);
 put("packetState",(q.visible?"Camera on":"Camera dropout")+" · "+(q.tracker?"Tracker fix":"Gyro only"));
 put("callout","Estimate "+fmt(q.prediction_deg,2)+"°  ·  Realized "+fmt(q.actual_deg,2)+"°  ·  "+
   (q.triggered?(tIndex()+1>=g.impulse_frame?"Impulse applied":"Command sent"):q.armed?"Armed":"Waiting"));
 // Unwrap forward motion at the ±180° coordinate seam for both series.
 const unwrap=(v,ref)=>v+360*Math.round((ref-v)/360);
 let truth=nav.trace.map(t=>t.actual_deg);
 for(let i=n-2;i>=0;i--)truth[i]=unwrap(truth[i],truth[i+1]);
 const predicted=nav.trace.map((t,i)=>unwrap(t.prediction_deg,truth[i]));
 plot($("triggerPlot"),{series:[{data:truth,color:C.cyan,width:2},{data:predicted,color:C.gold,width:1.8}],
   tick:j,end:n-1,low:Math.min(...truth,...predicted,-30)-10,high:Math.max(35,...truth,...predicted)+10,
   threshold:0,marks:[{t:4,color:C.blue}]});
}
function pilotPanel(){
 const g=run.geometry,nav=g.navigation;
 setVisible("command",!!nav);
 pilotRGB=null;
 if(!nav)return;
 pilotRGB=atob(nav.images);
 if(pilotRGB.length!==nav.trace.length*6144)throw new Error("Invalid navigation playback");
 $("packet").max=nav.trace.length-1;
 put("commandRule","At target 5 the pilot arms. It fires at the first forecast from −8.02° through just below 18.33°. The chart unwraps bearing around the last approach.");
 put("decision","Target "+g.sparse_trigger+" triggered the impulse at "+fmt(nav.actual_deg,2)+
     "°. The model predicted "+fmt(nav.expected_deg,2)+"°. That event appears at film frame "+g.impulse_frame+".");
}
function packetSeek(i){
 const g=run.geometry;
 seek(Math.round(i*g.impulse_frame/g.sparse_trigger));
}
$("toBurn").onclick=()=>seek(run.geometry.impulse_frame-1);
$("packet").oninput=()=>packetSeek(+$("packet").value);
track($("triggerPlot"),packetSeek);
function charts(){
 if(!run||which<0)return;
 const s=run.series,marks=[];
 if(run.crossing)marks.push({t:run.crossing-1,color:C.cyan});
 if(run.estimated)marks.push({t:run.estimated-1,color:C.gold});
 const margin=k=>s[k+"Radius"].map((r,i)=>r-s[k+"Horizon"][i]);
 const model=margin("model"),actual=margin("actual");
 const options={start:0,end:run.count-1,marks,tick:which};
 plot($("margin"),{...options,series:[{data:actual,color:C.cyan,width:2.15},{data:model,color:C.gold,width:1.55}],
    low:Math.min(-.5,...model,...actual)*1.25,high:Math.max(...model,...actual)*1.035,threshold:0});
 plot($("accuracy"),{...options,series:[{data:s.holdMAE,color:C.blue,opacity:.85,width:1.35},{data:s.nativeMAE,color:C.gold,width:1.8}],
     low:0,high:1.045*Math.max(...s.holdMAE,...s.nativeMAE)});
}
function present(i,force=false){
 if(!run||film.readyState<2)return;
 i=clamp(i,0,run.count-1);
 if(which===i&&!force)return;
 if(which!==i)flightAddress.close();
 which=i;
 paint();drawSensors();pilotReadout();filmMonitor.draw();
 $("time").value=i+1;
 $("head").style.width=(i/(run.count-1)*100)+"%";
 put("frame",String(i+1).padStart(3,"0")+" / "+run.count);
 put("zone",get("actualRadius")<get("actualHorizon")?"Inside":"Outside");
 put("clock","τ = "+fmt(get("tau"))+" M   ·   t + 1 = "+(i+1));
 panel.forEach(row=>row());
 put("past","t = "+i);put("nextCam","t + 1 = "+(i+1));put("truthCam","t + 1 = "+(i+1));
 put("localError",fmt(get("nativeMAE"),4));
 $("previous").disabled=i===0;$("next").disabled=i===run.count-1;
 $("lens").dataset.frame=i+1;
 charts();
}
function onFrame(id){
 if(id!==token||!run||!film.requestVideoFrameCallback)return;
 callback=film.requestVideoFrameCallback((now,meta)=>{
   if(!run||id!==token)return;
   const k=Math.round(meta.mediaTime*run.fps);
   if(expected===null||expected===k){present(k);expected=null}
   onFrame(id);
 });
}
function seek(k,pause=true){
 if(!run)return;
 if(pause)film.pause();
 k=clamp(Math.round(k),0,run.count-1);
 expected=k;
 film.currentTime=(k+.1)/run.fps;
 $("time").value=k+1;
}
function toggle(){
 if(!run)return;
 if(film.paused||film.ended){
   if(which>=run.count-1||film.ended)seek(0,false);
   film.play().catch(e=>{if(e.name!=="AbortError")put("loading","Playback unavailable. Open the source video below.")});
 }else film.pause();
}
function loadBytes(id,ticket){
 return scriptData("data/films/"+id+".detector.js").then(()=>{
  const bytes=window.sensorData[id];
  if(ticket!==token)return;
  tileSize=bytes.shape.slice(1).reduce((x,y)=>x*y,1);
  pixels={};
  for(const k of ["sensor","direct","actual"]){
    pixels[k]=atob(bytes[k]);
    if(pixels[k].length!==tileSize*run.count)throw new Error("Detector length mismatch");
  }
  delete window.sensorData[id];
  drawSensors();$("inputCam").dataset.loaded=id;
 });
}
function goToEvent(k){if(k)seek(k-1)}
function config(){
 const group=run.id;
 galleryPanel.select(group);
 put("title",run.title);
 put("mae",fmt(run.actualMAE,4));put("hold",fmt(run.hold,4));
 put("scale","64 × 32     /     "+run.width+" × "+run.height);
 $("time").max=run.count;
 $("event").disabled=!run.crossing;
 for(const [m,k,btn,title] of [["truthMark",run.crossing,"realCross","Actual"],["predictMark",run.estimated,"estCross","LST"]]){
  $(m).hidden=k==null;
  $(m).style.left=((k-1)/(run.count-1)*100)+"%";
  $(btn).disabled=k==null;
  put(btn,title+(k==null?" · none":" · "+k));
  $(btn).onclick=()=>goToEvent(k);
 }
 const lag=run.estimated-run.crossing;
 put("timing",run.estimated&&run.crossing?(lag===0?"The crossing estimate matched the simulation.":"The LST first crossed the estimated horizon "+Math.abs(lag)+" frames "+(lag>0?"late":"early")+"."):"No paired horizon crossing was detected.");
 let story=run.sweep?"The probe winds through "+fmt(run.sweep,2)+" azimuthal turns and crosses at latitude "+fmt(run.lat,1)+"°. Its speed at crossing is "+fmt(run.speed,3)+" c relative to observers normal to Kerr–Schild time slices.":"The camera follows a freely falling probe. The lens model traces light in the same rotating spacetime on both sides of the outer horizon.";
 if(group==="burn")story="A learned bearing estimate triggers a single deorbit impulse. The simulator propagates the new orbit under gravity. This film reconstructs the maneuver. The camera forecasts here are a separate replay.";
 if(group==="round")story="The probe drops radially from rest at 29 M toward a nonrotating black hole. The optical axis points inward through the first part of the approach. The camera then pans to keep the sky in view across the horizon.";
 if(run.controller)story+=" A feedback controller acts from forecast 8 onward. The pose estimate and image decoder use the same controlled state.";
 put("story",story);
 pilotPanel();
 put("provenance","Model "+run.model.replaceAll("_"," ")+" · seed "+run.seed+" · "+run.fps+" fps · spin "+fmt(run.geometry.spin,2)+" · weights "+run.weights.slice(0,9)+" · decoder "+run.decoder.slice(0,9)+(run.controller?" · controller "+run.controller.sha256.slice(0,9):""));
 const links={original:movieRoot+run.source,neural:file(group,run.version||"native"),unconstrained:file(group,"raw"),projected:file(group,"estimated_camera"),review:file(group,"screening")};
 put("alignment",run.sky==="phase"?"Two past exposures provide an additional estimate of sky motion. Fine sky detail is sampled from the camera where that estimate is reliable.":"");
 for(const [id,url] of Object.entries(links)){
    const allowed=!filmIndex.links||filmIndex.links[group]?.includes(id);
    setVisible(id,allowed);if(allowed)$(id).href=url;else $(id).removeAttribute("href");
 }
}
async function loadFlight(){
 const id=choice("flight"),ticket=++token;
 put("loading","Loading the flight…");
 film.pause();
 if(callback!=null&&film.cancelVideoFrameCallback)film.cancelVideoFrameCallback(callback);
 filmMonitor.reset();previewStrip.hide();flightAddress.close();
 which=-1;run=null;pixels=null;expected=null;
 document.body.removeAttribute("data-ready");
 $("inputCam").removeAttribute("data-loaded");
 film.removeAttribute("src");film.load();
 ctx.clearRect(0,0,screenEl.width,screenEl.height);
 for(const k of ["inputCam","modelCam","futureCam"])$(k).getContext("2d").clearRect(0,0,64,32);
 try{
   if(!window.flightData[id])await scriptData("data/films/"+id+".log.js");
   if(ticket!==token)return;
   run=window.flightData[id];config();resetLayout();
   film.onloadeddata=()=>{
     if(ticket!==token||!run)return;
     if(Math.abs(film.duration*run.fps-run.count)>.5)throw new Error("Incompatible playback timing");
     if(film.videoWidth!==2*film.videoHeight)throw new Error("Unexpected aspect ratio");
     film.playbackRate=Number(choice("rate"));
     put("loading","");
     document.body.dataset.ready=id;
     present(0,true);onFrame(ticket);flightAddress.first(id);
   };
   film.src=file(id,"sync");film.load();
   await Promise.all([loadBytes(id,ticket),filmMonitor.init(id,ticket)]);
 }catch(e){if(ticket===token)put("loading","Flight data unavailable. Check the local bundle.");console.error(e)}
}
film.onplay=()=>put("play","Pause");
film.onpause=()=>put("play","Play");
film.onended=()=>{put("play","Replay");if(run)present(run.count-1,true)};
film.onseeked=()=>{
 if(!run||film.seeking)return;
 const i=clamp(Math.floor(film.currentTime*run.fps+1e-4),0,run.count-1);
 if(expected===null||i===expected){expected=null;present(i,true)}
};
film.ontimeupdate=()=>{if(run&&!film.requestVideoFrameCallback&&!film.seeking)present(Math.floor(film.currentTime*run.fps))};
film.onerror=()=>{if(film.getAttribute("src"))put("loading","Video unavailable. Open the source movie below.")};
$("flight").onchange=loadFlight;
$("play").onclick=toggle;
$("previous").onclick=()=>seek(tIndex()-1);$("next").onclick=()=>seek(tIndex()+1);
$("time").oninput=e=>seek(Number(e.target.value)-1);
$("rate").onchange=()=>film.playbackRate=Number(choice("rate"));
$("event").onclick=()=>goToEvent(run?.crossing);
$("swap").onclick=()=>{const x=choice("right");$("right").value=choice("left");$("left").value=x; resetLayout()};
$("wipe").oninput=()=>{flightAddress.close();$("blade").style.left=(+choice("wipe")/10)+"%";paint()};
for(const id of ["left","right","layout"])$(id).onchange=resetLayout;
$("wide").onclick=()=>{
 const wide=document.querySelector(".flightGrid").classList.toggle("wide");
 $("wide").setAttribute("aria-pressed",String(wide));
 put("wide",wide?"Exit cinema":"Cinema");
 $("console").scrollIntoView({block:"start"});
 requestAnimationFrame(()=>{paint();charts()});
};
$("expand").onclick=async()=>{
 if(document.fullscreenElement){await document.exitFullscreen();return}
 if($("console").requestFullscreen)await $("console").requestFullscreen();
};
if(!document.fullscreenEnabled)$("expand").hidden=true;
document.addEventListener("fullscreenchange",()=>put("expand",document.fullscreenElement===$("console")?"Exit":"Full screen"));
window.addEventListener("keydown",e=>{
 if($("theater").open||/INPUT|SELECT|BUTTON|A|SUMMARY/.test(e.target.tagName)||!run||e.ctrlKey||e.metaKey||e.altKey)return;
 if(document.fullscreenElement===$("shadowConsole")||e.target.closest("#shadow"))return;
 if(e.key===" "){e.preventDefault();toggle()}
 if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();seek(tIndex()+(e.key==="ArrowLeft"?-1:1))}
});
track($("margin"),i=>seek(i));track($("accuracy"),i=>seek(i));onResize(()=>{charts();pilotReadout()});
const requestedFlight=new URLSearchParams(location.search).get("flight");
fillSelect("flight",flights.map(f=>[f.id,f.title]),flights.some(x=>x.id===requestedFlight)?requestedFlight:flights[0].id);
fillSelect("left",labels,"native");fillSelect("right",labels,"actual");
flightAddress.prepare();
galleryPanel.create();
loadFlight();
