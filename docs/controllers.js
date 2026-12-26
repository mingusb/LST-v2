"use strict";
const {groups,labels,scenes,tolerance}=window.controllerBoard;
const titles=["Calibration","Camera only","Instruments and dropout","Self-fed"];
const text=(id,v)=>{$(id).textContent=v};
const number=v=>v===0?"0":Math.abs(v)<.0001?v.toExponential(3):Number(v.toPrecision(9)).toString();
const pct=v=>decimals(v*100,1)+"%";
const status=v=>v===0?"exact":v<=tolerance?"tight":v<=.1?"near":"miss";
window.controllerTrace={};
let group,trial,curves=null,loading=0,metric=15,scene=1,flight=0,tick=0;
function rank(passing,recover=false){
 return group.trials.filter(t=>(!passing||t.passes)&&(!recover||t.recovery.pass))
   .sort((a,b)=>b.tight-a.tight||a.error-b.error||a.largest_ratio-b.largest_ratio)[0];
}
function list(){
 group=groups[+$("base").value];
 fillSelect("metric",group.names.map((s,i)=>[i,s]),metric);
 fillSelect("trial",group.trials.map(t=>[t.key,t.name+" · "+labels[t.kind]]));
 describeJerk();
 const steady=rank(true,true);
 $("resilient").disabled=!steady;
 $("resilient").title=steady?"Passed both checks":"No completed trial has passed both checks";
 openTrial(steady||rank(true));
}
function table(){
 const index=+$("task").value,body=$("costs").tBodies[0];
 body.replaceChildren();
 for(const item of group.trials){
  const s=item.stats[index],y=s.forecast,row=body.insertRow();
  const btn=document.createElement("button");
  btn.textContent=item.name;
  btn.setAttribute("aria-label","Inspect "+item.name+", "+labels[item.kind]);
  btn.onclick=()=>{openTrial(item);$("board").scrollIntoView({block:"start"})};
  row.classList.toggle("current",item.key===trial.key);
  row.insertCell().append(btn);
  for(const value of [labels[item.kind],item.tight+" / 50",decimals(y.angle_deg)+"°",
        decimals(y.radius_pct,1)+"%",decimals(y.rgb_mae,5),pct(s.action),item.passes?"Pass":"Miss"]){
    row.insertCell().textContent=value;
  }
  row.cells[7].className=item.passes?"water":"over";
  for(const cell of row.cells)cell.dataset.label=$("costs").tHead.rows[0].cells[cell.cellIndex].textContent;
 }
}
function showFinding(){
 text("total",trial.tight+" / 50");
 text("exact",trial.exact+" / 50");
 text("equal",group.paired.toLocaleString("en-US")+" / "+group.paired.toLocaleString("en-US"));
 text("qualifiedState",trial.passes?"Passed":"Missed");
 $("qualifiedState").className=trial.passes?"water":"over";
 $("csv").href="data/controllers/"+trial.key+".csv";
 let worst={v:-1};
 for(let j=1;j<4;j++){
   for(const field of ["angle_deg","rgb_mae"]){
      const now=trial.stats[j].forecast[field],baseline=group.trials[0].stats[j].forecast[field];
      if(now/baseline>worst.v)worst={v:now/baseline,j,field,now,baseline};
   }
 }
 const degree=worst.field==="angle_deg",label=degree?"bearing error":"RGB error";
 const format=x=>degree?decimals(x)+"°":decimals(x,5);
 let detail="The reference model sets the accuracy limits for this group.";
 if(trial!==group.trials[0]){
   const condition=["","with the camera alone","with instruments and camera dropout","during self-fed prediction"][worst.j];
   detail="The largest error ratio came from "+label+" "+condition+". It was "+format(worst.now)+
         " against a limit of "+format(1.10*worst.baseline)+".";
 }
 text("finding","Across "+group.points.toLocaleString("en-US")+" forecast points, "+trial.tight+
      " measurements stayed within tolerance on every frame. "+detail);
 const r=trial.recovery,link=$("durability").querySelector("a");
 link.hidden=r.worst===null;
 const warning=r.worst>1;
 let advice="The two perturbation checks are incomplete.";
 if(warning){
  advice="A single changed exposure left a memory difference "+decimals(r.worst,3)+
         " times its initial size after 30 steps.";
 }else if(r.completed){
  const n=trial.test.dev[0].n+trial.test.whirl_dev[0].n;
  advice="Both perturbations shrank on all "+n+" flights. The largest remaining difference was "+
    pct(r.worst)+" of its initial size after 30 steps.";
 }
 text("limit",advice);
 $("durability").dataset.result=warning?"warning":r.pass?"passed":"pending";
 for(const [id,t] of [["most",rank(false)],["qualified",rank(true)],["resilient",rank(true,true)]]){
   $(id).setAttribute("aria-pressed",String(t===trial));
 }
 const grid=$("grid");grid.replaceChildren();
 for(const [i,title] of group.names.entries()){
   const b=document.createElement("button");
   b.textContent=String(i+1).padStart(2,"0");
   b.dataset.state=status(trial.maximum[i]);
   b.title=title+" · Maximum departure "+number(trial.maximum[i])+" scales";
   b.setAttribute("aria-label",b.title);b.setAttribute("aria-pressed",String(i===metric));
   b.onclick=()=>{metric=i;worstPoint()};
   grid.append(b);
 }
}
async function openTrial(item){
 const version=++loading;
 trial=item;curves=null;delete document.body.dataset.controller;
 $("trial").value=trial.key;
 showFinding();table();stress();
 text("record","Opening both replays…");
 try{
   if(!window.controllerTrace[item.key])await scriptData("data/controllers/"+item.key+".js");
   if(version!==loading)return;
   const incoming=window.controllerTrace[item.key];
   curves=scenes.map((name,i)=>{
     const b=from64(incoming[name]),s=item.stats[i];
     if(b.byteLength!==s.n*s.length*50*4)throw Error("Incomplete trajectory");
     return new Float32Array(b.buffer,b.byteOffset,b.length/4);
   });
   delete window.controllerTrace[item.key];
   if(version===1)metric=trial.maximum.findIndex((v,i)=>v<=tolerance&&group.trials[0].maximum[i]>tolerance);
   if(metric<0)metric=15;
   worstPoint();document.body.dataset.controller=item.key;
 }catch(e){
   if(version===loading)text("record",e.message);
 }
}
function selectFlight(){
 const s=trial.stats[scene];
 $("metric").value=String(metric);$("condition").value=String(scene);
 fillSelect("flight",Array.from({length:s.n},(_,i)=>[i,"Flight "+(i+1)]),flight);
 $("traceTime").max=s.length-1;
 for(const [i,b] of Array.from($("grid").children).entries())b.setAttribute("aria-pressed",String(i===metric));
 render();
}
function worstPoint(){
 if(!curves)return;
 let max=-1;
 for(const [i,array] of curves.entries()){
   const n=trial.stats[i].length;
   for(let j=metric;j<array.length;j+=50){
     const gap=Math.abs((array[j]-group.reference[metric])/group.scale[metric]);
     if(gap>max){
       max=gap;scene=i;
       const p=Math.floor(j/50);
       flight=Math.floor(p/n);tick=p%n;
     }
   }
 }
 if(Math.abs(max-trial.maximum[metric])>1.e-10)throw Error("Peak differs from the archive");
 selectFlight();
}
function render(){
 if(!curves)return;
 const s=trial.stats[scene],ref=group.reference[metric],scale=group.scale[metric];
 const y=Array.from({length:s.length},(_,i)=>curves[scene][(flight*s.length+i)*50+metric]);
 const signed=$("unit").value==="scale";
 const a=signed?y.map(v=>(v-ref)/scale):y;
 const base=signed?0:ref;
 const width=tolerance*(signed?1:scale),band=[base-width,base+width];
 const lo=Math.min(...a,...band),hi=Math.max(...a,...band),pad=(hi-lo)*.12;
 plot($("chart"),{end:y.length-1,low:lo-pad,high:hi+pad,tick,band,xLabel:i=>i+s.start-1,
      series:[{data:a,color:C.gold,width:2.7},{data:a.map(()=>base),color:C.cyan,width:1.9,dash:[7,6]}]});
 text("name",group.names[metric]);text("traceFrame",s.start+tick);
 text("before",number(ref));text("reading",number(y[tick]));text("error",number(Math.abs(y[tick]-ref)/scale));
 text("detail","Maximum distance across all conditions for this measurement is "+number(trial.maximum[metric])+
      " scales. One scale is "+number(scale)+" raw units. The shaded region spans ±10⁻⁵ scales when visible. Replays use single precision on CPU.");
 text("record",titles[scene]+"  /  Flight "+(flight+1)+" of "+s.n);
 $("traceTime").value=tick;
}
function stress(){
 const options=Object.keys(trial.test);
 $("stress").hidden=!options.length;
 if(!options.length)return;
 fillSelect("test",options.map(k=>[k,k==="dev"?"Ordinary approach":"Long orbit"]),$("test").value);
 response();
}
function response(){
 if(!trial||$("stress").hidden)return;
 const r=trial.test[$("test").value][+$("switch").value];
 const low=Math.min(.001,...r.median.map(x=>Math.max(x/1.5,.000001)));
 const high=Math.max(2,1.3*r.peak);
 const yTicks=[];
 for(let i=Math.ceil(Math.log10(low));i<=Math.floor(Math.log10(high));i++)yTicks.push(10**i);
 plot($("response"),{end:30,log:true,threshold:1,low,high,yTicks,
      xLabel:i=>i-1,series:[{data:r.median,color:C.cyan},{data:r.worst,color:C.gold}]});
 text("recovery","At step 30, "+(r.n-r.survivors)+" of "+r.n+
      " flights had a memory difference no larger than the initial change. The largest remaining ratio was "+
      decimals(r.worst[30],4)+". The peak over all 30 steps was "+decimals(r.peak,3)+".");
}
// The exploration cohort is seed 101. Later independent replications
// stay available in the selector and do not choose the opening example.
const example=groups.flatMap((g,index)=>g.seed==="101"?
 g.trials.filter(t=>t.passes&&t.recovery.pass).map(t=>({index,t})):[])
 .sort((a,b)=>b.t.tight-a.t.tight||a.t.error-b.t.error||a.t.largest_ratio-b.t.largest_ratio)[0];
fillSelect("base",groups.map((g,i)=>[i,g.variant.replaceAll("_"," ")+" · "+g.seed]),example?.index??0);
fillSelect("condition",titles.map((s,i)=>[i,s]));
fillSelect("task",titles.map((s,i)=>[i,s]),1);
$("base").onchange=list;
$("trial").onchange=()=>openTrial(group.trials.find(t=>t.key===$("trial").value));
$("most").onclick=()=>openTrial(rank(false));
$("qualified").onclick=()=>openTrial(rank(true));
$("resilient").onclick=()=>openTrial(rank(true,true));
$("task").onchange=table;
$("condition").onchange=()=>{scene=+$("condition").value;flight=0;tick=0;selectFlight()};
$("flight").onchange=()=>{flight=+$("flight").value;render()};
$("unit").onchange=render;
$("test").onchange=$("switch").onchange=response;
$("traceTime").oninput=()=>{tick=+$("traceTime").value;render()};
$("metric").onchange=()=>{metric=+$("metric").value;worstPoint()};
$("peak").onclick=worstPoint;
track($("chart"),i=>{tick=i;render()});
function describeJerk(){
 const data=window.repeatability;
 const example=data?.models.find(v=>v.variant===group.variant&&String(v.seed)===String(group.seed));
 $("feasibility").hidden=!example?.implied_jerks;
 if($("feasibility").hidden)return;
 const j=example.target_jerk,choices=example.implied_jerks;
 if(j!==group.reference[29])throw Error("Mismatched calibration vector");
 const best=choices.slice().sort((a,b)=>Math.abs(a-j)-Math.abs(b-j))[0];
 text("measuredJerk",decimals(j,7));text("impliedJerk",decimals(best,7));
 text("jerkGap",decimals(example.gap_in_scales,5));
 const verdict=example.excluded?"The four values cannot all repeat within 0.00001 scales on two successive frames.":
     "The tolerance test is inconclusive for this target.";
 text("excluded",verdict+" Across "+data.total+" audited training runs, "+data.excluded+
      " targets failed this test. A new target would need to be fixed before the next trial.");
 const {ctx:c,w,h}=setupCanvas($("allowedJerk"));
 const bounds=[...choices,j];
 const labelSize=w<440?11:12;
 const left=w<440?68:90,pad=17;
 c.font=labelSize+"px Segoe UI, sans-serif";
 function ruler(y,title,dots){
  const lo=Math.min(...dots,j),hi=Math.max(...dots,j),span=Math.max(hi-lo,1e-7);
  const X=x=>left+(w-left-pad)*(x-lo)/span;
  c.fillStyle=C.muted;c.textBaseline="middle";c.textAlign="left";
  c.fillText(title,0,y);c.strokeStyle="#40546b";c.lineWidth=1;
  c.beginPath();c.moveTo(left-2,y);c.lineTo(w-pad+2,y);c.stroke();
  for(const x of dots){
   c.beginPath();c.arc(X(x),y,5,0,2*Math.PI);c.fillStyle=C.gold;c.fill();
  }
  c.strokeStyle=C.cyan;c.lineWidth=2;
  c.beginPath();c.moveTo(X(j),y-12);c.lineTo(X(j),y+10);c.stroke();
  c.fillStyle=C.muted;c.fillText(decimals(lo,5),left-4,y+20);
  c.textAlign="right";c.fillText(decimals(hi,5),w-pad+4,y+20);
 }
 ruler(17,"All pairs",bounds.slice(0,-1));
 ruler(72,"Closest",[best]);
}
for(const btn of document.querySelectorAll("#feasibility button[data-m]")){
 btn.onclick=()=>{metric=Number(btn.dataset.m)-1;worstPoint();$("inspect").scrollIntoView({block:"start"})};
}
onResize(()=>{render();response();describeJerk()});
list();
