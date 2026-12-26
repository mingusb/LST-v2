"use strict";
const {profile:P,available}=window.ledger;
window.probes={};
let run=null,serial=0,burnIndex=0,activeKey=null;
const val=id=>$(id).value, put=(id,v)=>{$(id).textContent=v};
const pct=x=>(100*x).toFixed(1)+"%";
const num=(x,n=6)=>x===0?"0":Math.abs(x)<1e-4?x.toExponential(3):Number(x.toPrecision(n)).toString();
const ratio=(k,n)=>stepLabel(k)+" / "+stepLabel(n);
const pick=()=>Number(val("metric"));
const chosen=()=>run.modes[val("mode")][Number(val("flight"))];
const selected=()=>available.filter(r=>r.stage===val("stage")&&r.seed===val("seed"));
const setRef=()=>val("ref")==="pilot"?P.center[pick()]:run[val("ref")][pick()];
const unique=xs=>Array.from(new Set(xs));
const col=(a,i=pick())=>a.map(r=>r[i]);
function changeBank(){
 const list=available.filter(r=>r.stage===val("stage"));
 fillSelect("seed",unique(list.map(r=>r.seed)).map(s=>[s,s]),val("seed"));
 changeSeed();
}
function changeSeed(){
 const rows=selected(), old=val("variant");
 const ordered=window.ledger.selection?.self_fed||[];
 const preferred=[...ordered,"closed_lagged","closed_regulated","closed_tangent","closed_marginal","closed_path","fixed_marginal","fixed_lagged","fixed_regulated","fixed_balanced","fixed_warm","fixed_center","fixed_core","full"].find(a=>rows.some(r=>r.variant===a));
 fillSelect("variant",rows.map(r=>[r.variant,r.label]),rows.some(r=>r.variant===old)?old:preferred);
 openData();
}
async function openData(){
 const row=selected().find(r=>r.variant===val("variant"));
 const ticket=++serial;
 try{
  put("load","Opening run…");
  if(!window.probes[row.key])await scriptData("data/retention/"+row.key+".js");
  if(ticket!==serial)return;
  run=window.probes[row.key];activeKey=row.key;
  $("export").href="data/retention/"+activeKey+".csv";
  $("export").download=activeKey+".csv";
  put("export","Download clean-flight audit ↓");
  burnIndex=Math.max(0,run.burn.length-1);
  $("burnPanel").hidden=run.burn.length===0;
  put("burnLabel","  /  "+run.burn.length+" updates");
  $("continuity").hidden=!run.continuity;
  if(run.continuity){
   const evals=run.continuity.map(c=>[c.device,c.device==="cpu"?"CPU":"GPU"]);
   fillSelect("evalDevice",evals,val("evalDevice")||evals.at(-1)[0]);
  }
  populate();
  document.body.dataset.run=activeKey;
  put("load","");
 }catch(e){put("load","The measurement file could not be opened.");console.error(e)}
}
function populate(){
 if(!run)return;
 const mode=val("mode"), m=run.stats[mode], pair=run.paired[mode], flights=run.modes[mode];
 const n=flights.length;
 fillSelect("flight",flights.map((f,i)=>[i,f.name]),Number(val("flight")));
 put("paired",ratio(pair.equal_metrics,50));
 put("constant",ratio(m.all_exact,50));
 put("near",pct(m.within["0.1"])); put("band",pct(m.pilot_band_fraction));
 const label=mode==="free"?"After ten observations, the two networks generate their own inputs.":mode==="nav"?
  "Each checkpoint receives the same simulated instruments and optical dropout.":"Both checkpoints see the same RGB history, one exposure at a time.";
 put("verdict","Across "+n+" flights, "+m.all_constant+" diagnostics stayed constant and "+m.all_exact+" always equaled the burn point. On paired replay, "+ratio(pair.equal_values,pair.values)+" individual readings matched. "+label);
 put("scope",m.samples+" measured forecasts over "+n+" "+(run.stage==="dev"?"development":"test")+" flights. Each row shows the selected network and input mode.");
 const s=run.signature, w=run.weights;
 const warm=run.pretrain?"This model first completed the whole flight training run. ":"";
 const lock=run.sealed?"The entire RGB feedback loop is fixed after burn-in. Only the independent pose readout can learn. ":run.locked?"After burn-in, only pose, RGB and motion readouts can change. ":"After burn-in, supervised training can change the whole network. ";
 const pre=run.extra_steps?"An additional "+stepLabel(run.extra_steps)+" supervised updates ran during the final burn. ":"";
 const why=run.burn.length?"":"This control skips burn-in. Its reference uses the initial weights. ";
 put("design",why+warm+pre+lock+ratio(w.core.changed,w.core.tensors)+" core tensors changed and "+ratio(w.readouts.changed,w.readouts.tensors)+" readout tensors changed. "+(s.reconstructed_core?"A separate run recovered the original checkpoint. All logged initial and post-burn measurements and update losses matched.":"Separate saved checkpoints were loaded for the two replays."));
 put("checkpoint","Seed "+run.seed+" · "+stepLabel(run.steps)+" supervised + "+stepLabel(run.student)+" self-fed updates · "+s.device.toUpperCase()+" replay · Weight hashes "+s.after_burn.slice(0,9)+" → "+s.final.slice(0,9));
 compareMethods();
 $("impulse").hidden=!run.impulse;
 changeFlight();table();
}
function compareMethods(){
 const mode=val("mode"), choices=selected();
 const labels={clean:"Camera only",nav:"Instruments with dropout",free:"Self-fed images"};
 put("modeTitle",labels[mode]+" · seed "+run.seed+" · "+(run.stage==="test"?"held-out":"development")+" flights");
 const body=$("compare");body.replaceChildren();
 const trials=choices.filter(r=>r.modes).sort((a,b)=>a.modes[mode].mae-b.modes[mode].mae);
 for(const item of trials){
  const m=item.modes[mode],tr=body.insertRow(),button=document.createElement("button");
  tr.className=item.key===activeKey?"picked":"";
  button.className="metricBtn";button.textContent=item.label;
  button.setAttribute("aria-pressed",String(item.key===activeKey));
  tr.insertCell().appendChild(button);
  tr.onclick=()=>{ $("variant").value=item.variant; openData() };
  [m.replicate,m.exact,m.tight,m.stable,m.mae,m.pilot,item.task].forEach((v,i)=>{
   const cell=tr.insertCell();
   cell.textContent=v==null?"—":i<4?String(v):num(v,4);
   cell.title=v==null?"Awaiting evaluation":String(v);
   if(i===0)cell.className=v===50?"water":"amber";
  });
 }
}
function drawMemory(){
 if(!run?.impulse||$("impulse").hidden)return;
 const m=run.impulse,kind=val("disturbance"),d=m[kind],t=+val("lag");
 const low=1.e-6,hi=Math.max(1.1,...d.max_ratio)*1.12;
 const ticks=[.000001,.0001,.01,1,10,100,1000].filter(x=>x<=hi);
 plot($("decay"),{series:[{data:d.max_ratio,color:C.blue,width:1.7},{data:d.median_ratio,color:C.cyan,width:2.3}],
  end:m.horizon,low,high:hi,log:true,threshold:1,tick:t,yTicks:ticks,xLabel:i=>String(i-1)});
 put("residual","Step +"+t+"   ·   Median "+num(d.median_ratio[t],5)+"   ·   Maximum "+num(d.max_ratio[t],5));
 put("noiseLabel",(kind==="one_level"?"Each color channel changes randomly by ±1/255, clipped at the sensor limits.":"The eighth image is replaced with the same exposure from another flight.")+
     " All later images are unchanged. Values below 10⁻⁶ appear at the chart floor.");
 const spike=m.peak_metric_6;
 const s=spike?.modes[kind].ratio;
 put("spike",s?"At the largest observed metric 6 reading ("+num(spike.value,6)+"), the remaining memory difference after "+spike.horizon+" steps was "+num(s.at(-1),5)+" times the initial change.":"");
}
function changeFlight(){
 if(!run)return;
 const f=chosen();
 $("sample").max=f.frame.length-1;
 $("sample").value=Math.min(+val("sample"),f.frame.length-1);
 draw();
}
function limits(values){
 const lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.09,1.e-7,Math.abs(hi)*1.e-7);
 return {low:lo-pad,high:hi+pad};
}
function draw(){
 if(!run)return;
 drawContinuity();
 drawMemory();
 const i=pick(),f=chosen(),k=+val("sample"),p=+val("clip"),goal=setRef();
 const a=col(f.a),b=col(f.b),ms=run.phases;
 const context=val("mode")==="free"?"After target 10, later forecasts consume the model’s own images.":val("mode")==="nav"?"The optical dropout covers input exposures 16–27.":"The horizontal axis is the target exposure, sampled throughout this flight.";
 put("at","Target "+f.frame[k]+" / "+(f.length-1));
 put("refKey","Reference "+num(goal,8));
 put("scene",context+" Pilot goal "+num(P.center[i],8)+" · scale "+num(P.scale[i],7)+".");
 plot($("curve"),{series:[{data:a,color:C.blue,width:4.4,opacity:.76},{data:b,color:C.cyan,width:1.9},
    {data:a.map(()=>goal),color:C.gold,width:1.4,dash:[5,5]}], tick:k,end:a.length-1,
    ...limits([...a,...b,goal]),xLabel:j=>f.frame[j-1]});
 put("endVal","Final "+num(b[k],9));put("burnVal","Burn "+num(a[k],9));put("delta","Δ "+num(b[k]-a[k],8));
 const old=col(ms.after_burn),teach=col(ms.after_teacher),end=col(ms.after_student);
 const exact=old.filter((v,j)=>v===end[j]&&v===teach[j]).length;
 put("control",ratio(exact,old.length)+" exact");
 plot($("phase"),{series:[{data:old,color:C.blue,width:5,opacity:.7},{data:teach,color:C.gold,width:3.4,dash:[4,4]},
    {data:end,color:C.cyan,width:1.6}],tick:p,end:old.length-1,...limits([...old,...teach,...end])});
 put("initialVal","Burn "+num(old[p],9)); put("teacherVal","Supervised "+num(teach[p],9));put("finalVal","Final "+num(end[p],9));
 if($("burnPanel").open && run.burn.length){
  const y=col(run.burn);
  plot($("burnCurve"),{series:[{data:y,color:C.cyan,width:1.45},{data:y.map(()=>P.center[i]),color:C.gold,width:1.5,dash:[5,4]}],
        tick:burnIndex,end:y.length-1,...limits([...y,P.center[i]])});
  put("burnStep","Step "+(burnIndex+1)+" · "+num(y[burnIndex],9));put("goalVal","Pilot "+num(P.center[i],9));
 }
}
function table(){
 if(!run)return;
 const mode=val("mode"), m=run.stats[mode], n=+val("tolerance");
 const all=run.modes[mode].flatMap(f=>f.b);
 const rows=P.names.map((name,i)=>{
   const rate=col(all,i).filter(x=>Math.abs(x-run.point[i])/P.scale[i]<=n).length/all.length;
   return {i,name,rate,gap:run.paired[mode].per_metric_max[i],exc:m.per_metric_worst[i],span:(m.maximum[i]-m.minimum[i])/P.scale[i]};
 });
 const key=val("sort");
 if(key!=="id")rows.sort((a,b)=>b[key]-a[key]||a.i-b.i);
 const body=$("metricRows");body.replaceChildren();
 for(const {name,i,gap,rate,exc} of rows){
  const tr=body.insertRow();
  tr.className=i===pick()?"picked":"";
  const btn=document.createElement("button");
  btn.className="metricBtn"; btn.textContent=name;
  btn.setAttribute("aria-pressed",String(i===pick()));
  tr.insertCell().appendChild(btn);
  tr.onclick=()=>{ $("metric").value=i;replot();
    $("metric").focus({preventScroll:true});$("metric").scrollIntoView({block:"start"}); };
  [run.point[i],m.mean[i],m.minimum[i],m.maximum[i],gap,rate,exc].forEach((v,j)=>{
    const cell=tr.insertCell();cell.title=String(v);cell.textContent=j===5?pct(v):num(v,7);
    if(j===4)cell.className=v===0?"water":"amber";
    if(j===5)cell.style.setProperty("--coverage",rate*100+"%");
  });
 }
}
let previousMap="";
function drawContinuity(){
 if(!run?.continuity)return;
 const scope=val("allStages"),device=val("evalDevice");
 const cacheKey=[activeKey,device,scope,pick()].join("-");
 if(cacheKey===previousMap)return;
 const evidence=run.continuity.find(v=>v.device===device),stats=evidence[scope];
 const subset=scope==="on_device",cpu=device==="cpu";
 const label={calibration:"Calibration",after_burn:"After burn",after_teacher:"Supervised",after_student:"Self-fed fit",clean:"Camera",nav:"Instruments",free:"Self-fed flight"};
 const metrics=Object.keys(label).filter(s=>!subset||!s.startsWith("after_"));
 const category=v=>v===0?0:v<=1e-5?1:v<=.1?2:3;
 const count=[0,0,0,0],heat=$("heat"),legend=$("heatLegend"),phase=$("heatStage");
 put("crossCaption",stepLabel(stats.observations)+" observations per diagnostic · "+stats.exact+" always exact · "+stats.tight+" always within 10⁻⁵ pilot scales");
 if(!heat.childElementCount){
  P.names.forEach((name,i)=>{
   const button=document.createElement("button");
   button.textContent=String(i+1).padStart(2,"0");
   button.onclick=()=>{$("metric").value=i;replot()};
   heat.append(button);
  });
 }
 stats.worst.forEach((v,i)=>{
  const group=category(v),b=heat.children[i];count[group]++;
  b.className="bin"+group;
  b.setAttribute("aria-pressed",i===pick()?"true":"false");
  b.title=P.names[i]+" · maximum error "+num(v,6)+" scales";
  b.setAttribute("aria-label",b.title);
 });
 legend.replaceChildren();
 ["Exact","Above 0 to 10⁻⁵","Above 10⁻⁵ to 0.1","Above 0.1"].forEach((name,i)=>{
  const item=document.createElement("span"),pin=document.createElement("i");
  pin.className="bin"+i;item.append(pin,name+" ("+count[i]+")");legend.append(item);
 });
 put("heatMetric",P.names[pick()]);
 put("heatWorst","Largest error · "+num(stats.worst[pick()],7)+" pilot scales");
 phase.replaceChildren();
 for(const k of metrics){
  const stage=evidence.stages[k],v=stage.worst[pick()];
  const stat=document.createElement("div"),key=document.createElement("small"),value=document.createElement("strong");
  stat.className="bin"+category(v);key.textContent=label[k];value.textContent=v===0?"Exact":num(v,5);
  stat.title=stage.observations+" observations · largest error "+v;
  stat.append(key,value);phase.append(stat);
 }
 const mode=subset?"Only calibration and deployed flights are included.":cpu?"The 36 original measurements of training clips ran on GPU. Calibration and flight measurements ran on CPU.":"The original training clips, calibration and flight measurements all ran on GPU.";
 put("crossNote",mode+" Each tile shows the largest deviation from a single post-burn calibration observation on this evaluator. The three flight modes are pooled here. Each mode above uses the "+run.signature.device.toUpperCase()+" evaluator. Choose a tile to see the raw values below.");
 previousMap=cacheKey;
}
function replot(){draw();table()}
const completed=available.some(x=>x.stage==="test"&&x.variant==="closed_lagged");
fillSelect("stage",unique(available.map(r=>r.stage)).map(s=>[s,s==="test"?"Held out":"Development"]),completed?"test":"dev");
fillSelect("metric",P.names.map((name,i)=>[i,name]),39);
$("stage").onchange=changeBank;$("seed").onchange=changeSeed;$("variant").onchange=openData;
$("evalDevice").onchange=drawContinuity;$("allStages").onchange=drawContinuity;
$("mode").onchange=populate;$("metric").onchange=replot;$("flight").onchange=changeFlight;
$("ref").onchange=draw; $("sample").oninput=draw;$("clip").oninput=draw;
$("sort").onchange=table;$("tolerance").onchange=table;
$("burnPanel").ontoggle=draw;
track($("curve"),i=>{$("sample").value=i;draw()});
track($("phase"),i=>{$("clip").value=i;draw()});
track($("burnCurve"),i=>{burnIndex=i;draw()});
track($("decay"),i=>{$("lag").value=i;drawMemory()});
$("lag").oninput=drawMemory;$("disturbance").onchange=drawMemory;
onResize(draw);changeBank();
