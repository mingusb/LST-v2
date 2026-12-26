"use strict";
const previewStrip=(()=>{
 const control=$("time"),box=$("seekCard"),surface=$("seekImage");
 const c=surface.getContext("2d",{alpha:false});
 const images=new Map();
 let nonce=0,timer,down=false;
 function hide(){
   ++nonce;clearTimeout(timer);box.hidden=true;box.removeAttribute("data-preview");
 }
 function resolve(url){
   if(images.has(url)){
     const current=images.get(url);images.delete(url);images.set(url,current);
     return current;
   }
   const promise=new Promise((ok,fail)=>{
     const img=new Image();
     img.onload=()=>ok(img);
     img.onerror=()=>{images.delete(url);fail(new Error("Preview unavailable"))};
     img.src=url;
   });
   images.set(url,promise);
   if(images.size>4)images.delete(images.keys().next().value);
   return promise;
 }
 async function display(id,index,number,x){
   const map=window.seekIndex?.[id];
   if(!map||map.count!==run?.count||number!==nonce)return;
   const batch=map.columns*map.rows;
   const sheet=Math.floor(index/batch)+1;
   const row=Math.floor((index%batch)/map.columns),col=index%map.columns;
   const path="data/films/timeline/"+id+"."+String(sheet).padStart(3,"0")+".webp";
   let source;
   try{source=await resolve(path)}catch{if(number===nonce)hide();return}
   if(number!==nonce||run?.id!==id)return;
   if(source.naturalWidth!==map.width*map.columns||source.naturalHeight!==map.width*map.rows/2){hide();return}
   const w=map.width/2,h=w/2;
   const ratio=choice("layout")==="pair"?2:1;
   if(surface.width!==w*ratio||surface.height!==h){surface.width=w*ratio;surface.height=h}
   paintSources(c,source,col*2*w,row*2*h,w,h);
   box.hidden=false;
   const half=box.offsetWidth/2;
   box.style.left=clamp(x,half,control.clientWidth-half)+"px";
   box.dataset.preview=index+1;
   put("seekTarget","Frame "+(index+1));
   put("seekLocation",run.series.actualRadius[index]<run.series.actualHorizon[index]?"Inside":"Outside");
 }
 function point(e){
   if(!run||e.pointerType==="touch"&&!down)return;
   const bounds=control.getBoundingClientRect();
   const x=e.clientX-bounds.left;
   const f=clamp((x-6.5)/Math.max(1,bounds.width-13),0,1),i=Math.round(f*(run.count-1));
   const tag=++nonce,key=run.id;
   clearTimeout(timer);
   timer=setTimeout(()=>display(key,i,tag,x),down?0:36);
 }
 control.addEventListener("pointermove",point);
 control.addEventListener("pointerdown",e=>{down=true;point(e)});
 control.addEventListener("pointerleave",()=>{if(!down)hide()});
 control.addEventListener("pointercancel",()=>{down=false;hide()});
 window.addEventListener("pointerup",e=>{if(down){down=false;if(e.pointerType!=="mouse"||!control.matches(":hover"))hide()}});
 control.addEventListener("blur",hide);
 return {hide};
})();
const flightAddress=(()=>{
 const bar=$("permalink"),input=$("frameAddress"),button=$("frameLink");
 let start=null;
 function prepare(){
   const q=new URLSearchParams(location.search);
   function select(id,k){
     const value=q.get(k);
     if(value!==null&&Array.from($(id).options).some(e=>e.value===value))$(id).value=value;
   }
   if(!flights.some(f=>f.id===q.get("flight")))return;
   select("layout","view");select("left","a");select("right","b");
   const raw=q.get("split");
   if(raw!==null&&/^\d{1,4}$/.test(raw))$("wipe").value=clamp(+raw,0,1000);
   if(/^\d{1,6}$/.test(q.get("frame")))start={id:q.get("flight"),frame:+q.get("frame")};
 }
 function first(id){
   const k=start?.id===id?start.frame-1:0;
   start=null;
   if(k>0)seek(k);
 }
 function close(){
   bar.hidden=true;
   button.setAttribute("aria-expanded","false");
 }
 function current(){
   if(!run||which<0)return "";
   const q=new URLSearchParams({flight:run.id,frame:String(which+1),view:choice("layout"),
       a:choice("left"),b:choice("right"),split:choice("wipe")});
   const url=new URL(location.href);
   url.search=q.toString();url.hash="";
   return url.href;
 }
 button.onclick=()=>{
   if(!bar.hidden){close();return}
   const url=current();if(!url)return;
   film.pause();bar.hidden=false;
   button.setAttribute("aria-expanded","true");
   input.value=url;$("copyFrame").textContent="Copy";
   input.focus({preventScroll:true});input.select();
 };
 $("copyFrame").onclick=async()=>{
   const url=input.value;
   try{
     await navigator.clipboard.writeText(url);
     if(input.value===url)$("copyFrame").textContent="Copied";
   }catch{
     input.focus({preventScroll:true});input.select();
     $("copyFrame").textContent="Select all";
   }
 };
 $("closeLink").onclick=()=>{close();button.focus({preventScroll:true})};
 bar.addEventListener("keydown",e=>{
   if(e.key==="Escape"){close();button.focus({preventScroll:true})}
 });
 return {close,prepare,first};
})();
