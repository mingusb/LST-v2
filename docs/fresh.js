"use strict";
(()=>{
 const data=window.freshCamera;
 if(!data?.results.length)return;
 const {results}=data,table=$("reserveTable"),frame=$("reserveTick"),flight=$("reserveFlight");
 const images=new Map(),buttons=[];
 const ctx=$("cameraTile").getContext("2d");
 const fmt=(a,b,digits=2,suffix="")=>a===b?a.toFixed(digits)+suffix:
   a.toFixed(digits)+suffix+" → "+b.toFixed(digits)+suffix;
 const title=r=>(r.name==="path_shape"?"Shape":"Moments")+" · "+r.seed;
 const signed=x=>x===0?"0":(x>0?"+":"−")+Number(Math.abs(x).toPrecision(3)).toString();
 const ci=s=>signed(s.delta)+" ["+signed(s.low)+", "+signed(s.high)+"]";
 let run,runId=0,ticket=0;
 function show(){
  const i=+flight.value-1,t=+frame.value,idx=t-8,token=++ticket;
  const a=run.original,b=run.reserve;
  const pos=a.trajectory[i][idx],value=b.trajectory[i][idx];
  text("reserveFlightNum","Flight "+(i+1));
  text("reserveTickNum","Target "+t);
  text("tileId","t + 1 = "+t);
  const imageKey=Math.floor(i/16);
  const low=Math.max(8, Math.min(t-7,38));
  text("reserveSpan","Targets "+low+"–"+(low+9));
  const frames=$("reserveFrames");
  if(frames.dataset.start!==(i+"-"+low)){
   frames.replaceChildren();
   frames.dataset.start=i+"-"+low;
   for(let j=low;j<low+10;j++){
    const btn=document.createElement("button"),img=document.createElement("canvas");
    img.width=64;img.height=32;img.setAttribute("aria-hidden","true");
    btn.append(img,String(j));
    btn.setAttribute("aria-label","Go to target "+j);
    btn.onclick=()=>{frame.value=j;show();frame.focus({preventScroll:true})};
    frames.append(btn);
   }
  }
  [...frames.children].forEach((button,j)=>button.setAttribute("aria-pressed",String(low+j===t)));
  const camera=data.camera;
  if(camera){
   const side=camera.inside[i][idx]?"Inside":"Outside";
   const pos=camera.radius[i][idx].toFixed(3),edge=camera.horizon[i].toFixed(3);
   text("reserveRadius",side+" · r = "+pos+" M · horizon = "+edge+" M");
   const bad=camera.bad[i][idx];
   const note=camera.dark[i][idx]?"All pixels are black in the simulator output. ":"";
   text("reserveExposure",note+(bad?bad+" unresolved ray samples. ":"All ray samples resolved. ")+
       "These are target images. The forecast for "+t+" used exposures through "+(t-1)+".");
  }
  if(!images.has(imageKey)){
   const src=new Image();
   src.src="data/controllers/fresh_"+imageKey+".png";
   images.set(imageKey,src.decode().then(()=>src));
  }
  delete ctx.canvas.dataset.displayed;
  ctx.clearRect(0,0,64,32);
  images.get(imageKey).then(src=>{
   if(token!==ticket)return;
   ctx.drawImage(src,idx*64,(i%16)*32,64,32,0,0,64,32);
   [...frames.querySelectorAll("canvas")].forEach((tile,j)=>{
    tile.getContext("2d").drawImage(src,(low+j-8)*64,(i%16)*32,64,32,0,0,64,32);
   });
   ctx.canvas.dataset.displayed=(i+1)+"-"+t;
  }).catch(()=>{if(token===ticket)text("tileId","Frame unavailable")});
  const strip=$("reserveStrip");
  strip.replaceChildren();
  const high=Math.max(...a.trajectory[i],...b.trajectory[i]);
  for(const method of [a,b]){
   for(const [j,v] of method.trajectory[i].entries()){
    const bar=document.createElement("i");
    if(j===idx)bar.classList.add("focus");
    if(v<high)bar.classList.add("low");
    bar.title="Target "+(j+8)+" · "+v+" within tolerance";
    strip.append(bar);
   }
  }
  const event=run.events.find(e=>e.row===i&&e.frame===t);
  const action=event?"A retry moved the largest internal residual from "+number(event.old)+
     " to "+number(event.new)+" scales.":"The solver did not request a retry on this frame.";
  text("reserveReading","At target "+t+", "+fmt(pos,value,0)+" of 50 readings were within tolerance. "+action);
  const angle=fmt(a.per_flight.angle_deg[i],b.per_flight.angle_deg[i],3,"°");
  const rgb=fmt(a.per_flight.rgb_mae[i],b.per_flight.rgb_mae[i],6);
  text("reserveFlightScores","Across this flight, "+fmt(a.by_flight[i],b.by_flight[i],0)+
   " measurements stayed within tolerance on every frame. Mean bearing error "+angle+". Mean RGB error "+rgb+".");
 }
 function jump(reset=false){
  const code=e=>e.row*48+e.frame;
  const current=(+flight.value-1)*48+Number(frame.value);
  const event=(!reset&&run.events.find(e=>code(e)>current))||run.events[0];
  if(event){
   flight.value=event.row+1;frame.value=event.frame;
  }
  show();
 }
 function open(id){
  runId=id;run=results[id];
  buttons.forEach((node,j)=>{
    node.setAttribute("aria-pressed",String(j===runId));
    node.closest("tr").classList.toggle("chosen",j===runId);
  });
  text("reserveTitle",title(run));
  const count=run.events.length;
  $("reserveJump").disabled=!count;
  text("reserveJump",count>1?"Next retry":count===1?"Show retry":"No retries");
  const lead=data.complete?"":"Completed "+results.length+" of "+data.total+" comparisons. ";
  text("reserveSummary",lead+"Each arrow gives the original result followed by the result with a retry available. "+
    "A single number means the values agree. "+title(run)+" changed "+run.changes.toLocaleString("en-US")+
    " of 3,840 measurement vectors. Red marks targets with fewer readings in tolerance than the best target on this flight.");
  text("reservePrecision","Mean change with 95% paired intervals for "+title(run)+". Bearing in degrees "+
    ci(run.differences.angle_deg)+". RGB error "+ci(run.differences.rgb_mae)+
    ". We resample whole flights 20,000 times within a seed. A positive change means a larger error.");
  jump(true);
 }
 for(const [i,r] of results.entries()){
  const a=r.original,b=r.reserve,row=table.tBodies[0].insertRow(),button=document.createElement("button");
  button.textContent=title(r);button.onclick=()=>open(i);buttons.push(button);
  const values=[button,fmt(a.steady,b.steady,0),r.events.length,r.retried_flights+" / "+a.n,
                  fmt(a.angle_deg,b.angle_deg,3,"°"),fmt(a.rgb_mae,b.rgb_mae,6)];
  for(const [j,v] of values.entries()){
   const cell=row.insertCell();
   if(j)cell.textContent=v;else cell.append(v);
   cell.dataset.label=table.tHead.rows[0].cells[j].textContent;
  }
 }
 $("reserve").hidden=false;
 $("reserveJump").onclick=()=>jump();
 frame.oninput=flight.oninput=show;
 text("reserveLock","Design · SHA-256 "+data.certificate.lock+" · Camera bank · SHA-256 "+data.certificate.data);
 open(Math.max(0,results.findIndex(r=>r.events.length)));
})();
