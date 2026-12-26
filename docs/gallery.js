"use strict";
const galleryPanel=(()=>{
 const section=$("gallery"),dialog=$("theater"),primary=$("reel");
 const reduce=matchMedia("(prefers-reduced-motion:reduce)"),entries=new Map();
 const label={
  original:"Simulated exposure",neural:"Native LST forecast",
  projected:"Ray trace of the LST camera",unconstrained:"LST forecast before alignment",
  review:"Four synchronized views"
 };
 const caption={
  original:"Simulated light from a textured disk and a fixed star map.",
  neural:"Predicted from the recurrent state and the two latest native exposures.",
  projected:"The network predicts a camera. The physical renderer supplies the light.",
  unconstrained:"The native decoder operating without the rim and sky motion corrections.",
  review:"Top row shows the observation and forecast. Below are the withheld image and the estimated camera."
 };
 const playlist=[];
 // Release decoders in background tabs. Playback resumes only on user request.
 document.addEventListener("visibilitychange",()=>{
   if(!document.hidden)return;
   primary.pause();
   for(const element of entries.values())element.stop();
   for(const id of ["movie","paired"])$(id)?.pause();
 });
 let track=-1;
 function durationText(total){
   const s=Math.round(total);
   return Math.floor(s/60)+":"+String(s%60).padStart(2,"0");
 }
 function playStandalone(entry,kind,url,index=-1){
   track=index;
   $("queue").hidden=index<0;
   dialog.classList.toggle("collection",index>=0);
   for(const c of entries.values())c.stop();
   $("movie").pause();
   put("theaterName",entry.title+"   /   "+label[kind]);
   put("theaterCaption",(index>=0?(index+1)+" of "+playlist.length+"   /   ":"")+
       (kind==="original"?(entry.caption||caption.original):caption[kind]));
   $("standalone").href=url;
   primary.src=url;
   if(!dialog.open)dialog.showModal();
   primary.play().catch(()=>{});
 }
 dialog.addEventListener("close",()=>{
   track=-1;primary.pause();primary.removeAttribute("src");primary.load();
 });
 function queueTrack(i){
   if(i<0||i>=playlist.length)return;
   const chapter=playlist[i];
   playStandalone(chapter,"original",movieRoot+chapter.source,i);
   $("priorFilm").disabled=i===0;
   $("nextFilm").disabled=i===playlist.length-1;
   Array.from($("reelTrack").children).forEach((b,k)=>{
      b.setAttribute("aria-current",k===i?"true":"false");
      b.style.setProperty("--through",k<i?"100%":"0%");
   });
 }
 function installPlaylist(){
    if(playlist.length<2)return;
    $("watchAll").hidden=false;
    const total=playlist.reduce((n,v)=>n+v.count/v.fps,0);
    put("playLength"," · "+durationText(total));
    $("watchAll").onclick=()=>queueTrack(0);
    for(const [index,clip] of playlist.entries()){
       const mark=item("button","trackMark");
       mark.setAttribute("aria-label","Play "+clip.title+" in playlist");
       mark.style.flexGrow=String(clip.count/clip.fps);
       mark.title=clip.title+" · "+durationText(clip.count/clip.fps);
       mark.onclick=()=>queueTrack(index);
       $("reelTrack").append(mark);
    }
    $("priorFilm").onclick=()=>queueTrack(track-1);
    $("nextFilm").onclick=()=>queueTrack(track+1);
    primary.addEventListener("ended",()=>{
       if(track>=0&&track+1<playlist.length)queueTrack(track+1);
    });
    primary.addEventListener("timeupdate",()=>{
       if(track<0||!(primary.duration>0))return;
       $("reelTrack").children[track].style.setProperty("--through",
               Math.min(100,100*primary.currentTime/primary.duration)+"%");
    });
 }
 $("dismiss").onclick=()=>dialog.close();
 dialog.addEventListener("click",e=>{if(e.target===dialog){
  const b=dialog.getBoundingClientRect();
  if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)dialog.close();
 }});
 function item(tag,cls,t){
   const e=document.createElement(tag);
   if(cls)e.className=cls;
   if(t!=null)e.textContent=t;
   return e;
 }
 function select(key){
  for(const [id,e] of entries){
    e.card.classList.toggle("current",id===key);
    e.btn.setAttribute("aria-current",id===key?"true":"false");
    if(e.selectable)e.marker.textContent=id===key?"Selected":"Compare";
  }
 }
 function create(){
  if(!Array.isArray(window.filmGallery)){$("archive").hidden=true;return}
  for(const shot of window.filmGallery){
    const {id,title,caption:subtitle}=shot;
    const mediaFile="data/films/"+id;
    const selectable=flights.some(f=>f.id===id);
    const link=movieRoot+shot.source;
    const enabled=!filmIndex.links||filmIndex.links[id]?.includes("original");
    if(!selectable&&!enabled)continue;
    const card=item("article","filmCard");
    const btn=item("button","posterButton");
    const area=item("span","posterImage"),poster=item("img","");
    poster.src=mediaFile+".jpg";poster.alt="";poster.loading="lazy";poster.width=880;poster.height=440;
    const clip=item("video","");
    clip.muted=true;clip.playsInline=true;clip.loop=true;clip.preload="none";clip.setAttribute("aria-hidden","true");
    const duration=item("span","duration",durationText(shot.count/shot.fps));
    const marker=item("span","selectFilm",selectable?"Compare":"Source film");
    const hover=()=>{
      if(reduce.matches||dialog.open||!$("movie").paused)return;
      if(!clip.hasAttribute("src"))clip.src=mediaFile+".preview.mp4";
      clip.play().catch(()=>{});
    };
    const stop=()=>{clip.pause();clip.classList.remove("start")};
    clip.addEventListener("playing",()=>{if(!clip.paused)clip.classList.add("start")});
    btn.addEventListener("pointerenter",e=>{if(e.pointerType==="mouse")hover()});
    btn.addEventListener("focus",()=>{if(btn.matches(":focus-visible"))hover()});
    for(const e of ["pointerleave","blur"])btn.addEventListener(e,stop);
    btn.onclick=()=>{
      stop();
      if(!selectable){playStandalone(shot,"original",link);return}
      if(id!==choice("flight")){$("flight").value=id;loadFlight()}
      $("title").scrollIntoView({block:"start",behavior:reduce.matches?"auto":"smooth"});
    };
    area.append(poster,clip,duration,marker);
    btn.append(area,item("span","filmName",title),item("span","synopsis",subtitle));
    btn.setAttribute("aria-label",(selectable?"Compare ":"Watch ")+title);
    const tools=item("div","clipTools");
    tools.append(item("span","filmSize",shot.width+" × "+shot.height));
    if(enabled){
      playlist.push(shot);
      const source=item("button","watch","▷  Watch film");
      source.setAttribute("aria-label","Watch "+title+" simulation");
      source.onclick=()=>{stop();playStandalone(shot,"original",link)};
      tools.append(source);
    }
    card.append(btn,tools);section.append(card);
    entries.set(id,{card,btn,marker,selectable,stop});
  }
  section.style.setProperty("--cards",[5,6,9].includes(entries.size)?3:Math.min(4,entries.size));
  installPlaylist();
  for(const kind of Object.keys(label))$(kind).addEventListener("click",e=>{
     if(e.ctrlKey||e.metaKey||e.altKey||e.shiftKey)return;
     if(run){e.preventDefault();playStandalone(run,kind,$(kind).href)}
  });
 }
 return {create,select};
})();
