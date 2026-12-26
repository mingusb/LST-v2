"use strict";
(() => {
 const info=window.shadowPair,section=$("shadow");
 if(!info){
  section.hidden=true;
  document.querySelector('a[href="#shadow"]').hidden=true;
  return;
 }
 const video=$("paired"),canvas=$("skyScreen"),ctx=canvas.getContext("2d",{alpha:false});
 const {frames,fps,samples,first_frame_inside:crossing}=info;
 const time=$("skyTime"),slider=$("shade"),outline=$("outline");
 const message=(id,value)=>$(id).textContent=value;
 let index=Math.floor(frames*.695),ready=false,scheduled=false,started=false,target=index;
 let paintFrame=-1;
 time.max=frames-1;
 time.value=index;
 message("crossAngle","At the horizon the angular radius is "+decimals(info.cross_half_angle,2)+
        "°. The shadow still fits inside the camera’s "+info.fov+"° horizontal field of view.");
 message("rayCount","We checked "+stepLabel(info.classified)+" rays on a "+info.grid+" × "+(info.grid/2)+
         " grid over "+frames+" frames. The numerical and analytic capture tests disagreed on "+
         stepLabel(info.errors)+" rays."+(info.errors?" The farthest discrepancy was "+
         info.maxError.toPrecision(3)+" pixels from the predicted edge.":""));
 function trace(){
  plot($("skyPlot"),{end:frames-1,tick:index,low:0,high:Math.ceil(Math.max(...samples.degrees)/5)*5,
      marks:[{t:crossing,color:C.gold}],xLabel:i=>i-1,series:[{data:samples.degrees,color:C.cyan,width:2.1}]});
 }
 function wipe(){
  const cut=+slider.value;
  $("shadowLine").style.left=cut/10+"%";
  $("skyLabel").hidden=cut<260;
  $("diskLabel").hidden=cut>740;
  $("shadowLine").hidden=cut===0||cut===1000;
  for(const [id,value] of [["voidOnly",1000],["halfGas",500],["gasOnly",0]]){
   $(id).setAttribute("aria-pressed",String(cut===value));
  }
  slider.setAttribute("aria-valuetext",Math.round(cut/10)+"% sky and "+Math.round((1000-cut)/10)+"% disk");
  if(!ready||video.readyState<2||video.seeking||paintFrame!==index)return;
  const w=video.videoWidth,h=video.videoHeight/2;
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  const x=Math.round(cut*w/1000);
  if(x>0)ctx.drawImage(video,0,0,x,h,0,0,x,h);
  if(x<w)ctx.drawImage(video,x,h,w-x,h,x,0,w-x,h);
  if(outline.getAttribute("aria-pressed")==="true"){
   ctx.save();
   ctx.beginPath();
   ctx.arc(w/2,h/2,samples.normalized[index]*w,0,2*Math.PI);
   ctx.lineWidth=2.1;
   ctx.strokeStyle=C.cyan;ctx.shadowColor="#000";ctx.shadowBlur=3;ctx.setLineDash([9,6]);ctx.stroke();
   ctx.restore();
  }
 }
 function read(i){
  index=clamp(i,0,frames-1);
  time.value=index;
  message("skyZone",index>=crossing?"Inside":"Outside");
  message("skyFrame",String(index).padStart(3,"0")+" / "+(frames-1));
  message("skyDegrees",decimals(samples.degrees[index],2)+"°");
  message("skyRadius",decimals(samples.r[index],3)+" M");
  message("skyCovered",decimals(samples.covered[index]*100,1)+"%");
  $("stepSkyBack").disabled=index===0;
  $("stepSkyNext").disabled=index===frames-1;
  trace();
 }
 function show(i){
  if(!ready||video.seeking)return;
  paintFrame=clamp(i,0,frames-1);
  read(paintFrame);
  wipe();
  $("shadowLens").dataset.frame=index;
  message("skyLoad","");
 }
 function seek(i){
  video.pause();
  target=clamp(i,0,frames-1);
  read(target);
  if(!started)load();
  if(ready)video.currentTime=(target+.3)/fps;
 }
 function present(){
  if(scheduled||!video.requestVideoFrameCallback)return;
  scheduled=true;
  video.requestVideoFrameCallback((_,data)=>{
   scheduled=false;
   if(video.paused||video.ended)return;
   if(target===null)show(Math.round(data.mediaTime*fps));
   present();
  });
 }
 function load(){
  if(started)return;
  started=true;
  video.src="data/geometry/comparison.mp4";
  video.load();
 }
 function button(cut){slider.value=cut;wipe()}
 $("voidOnly").onclick=()=>button(1000);
 $("gasOnly").onclick=()=>button(0);
 $("halfGas").onclick=()=>button(500);
 slider.oninput=wipe;
 outline.onclick=()=>{
  const on=outline.getAttribute("aria-pressed")!=="true";
  outline.setAttribute("aria-pressed",String(on));
  outline.textContent=on?"Hide circle":"Trace the circle";
  wipe();
 };
 time.oninput=()=>seek(+time.value);
 $("stepSkyBack").onclick=()=>seek(index-1);
 $("stepSkyNext").onclick=()=>seek(index+1);
 $("crossShadow").onclick=()=>seek(crossing);
 $("playShadow").onclick=async()=>{
  if(!started)load();
  if(!video.paused){video.pause();return}
  if(index===frames-1)seek(0);
  try{await video.play()}catch(e){if(e.name!=="AbortError")message("skyLoad","Playback unavailable. Try opening the films in the archive.")}
 };
 video.onloadeddata=()=>{
  if(ready)return;
  if(video.videoWidth!==video.videoHeight||Math.abs(video.duration*fps-frames)>.6){
   message("skyLoad","The movie does not match the trajectory.");video.pause();return;
  }
  ready=true;
  video.currentTime=((target??index)+.3)/fps;
 };
 video.onseeked=()=>{
  if(!ready||video.seeking)return;
  const i=clamp(Math.floor(video.currentTime*fps+.00001),0,frames-1);
  if(target!==null&&i!==target&&video.paused)return;
  target=null;
  show(i);
 };
 video.onplay=()=>{$("movie").pause();message("playShadow","Pause both");present()};
 video.onpause=()=>message("playShadow","Play both");
 video.onended=()=>{show(frames-1);message("playShadow","Replay both")};
 video.ontimeupdate=()=>{if(!video.requestVideoFrameCallback&&target===null)show(Math.floor(video.currentTime*fps))};
 video.onerror=()=>message("skyLoad","Both films are also available separately in the archive.");
 for(const id of ["movie","reel"])$(id).addEventListener("play",()=>video.pause());
 $("skyExpand").hidden=!document.fullscreenEnabled;
 $("skyExpand").onclick=async()=>{
  if(document.fullscreenElement)await document.exitFullscreen();
  else await $("shadowConsole").requestFullscreen();
 };
 if("IntersectionObserver" in window){
  const check=new IntersectionObserver(entries=>{
   if(entries.some(entry=>entry.isIntersecting)){load();check.disconnect()}
  },{rootMargin:"480px"});
  check.observe(section);
 }else load();
 track($("skyPlot"),seek);
 onResize(trace);
 read(index);
 wipe();
})();
