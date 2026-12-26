"use strict";
const D=window.ablationStudy;
const {models,description:desc,fields,summary:report}=D;
const names=Object.keys(report);
const unique=a=>[...new Set(a)];
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const put=(id,v)=>$(id).textContent=v, value=id=>$(id).value;
const metric=()=>value("metric");
const seeds=unique(models.map(m=>m.seed)).sort((a,b)=>a-b);
let pair;
const label=x=>desc[x][0];
function formatted(v,k=metric(),delta=false){
 if(v==null||!Number.isFinite(v))return "—";
 const [,unit,digits]=fields[k],s=(delta&&v>0?"+":"")+v.toFixed(digits);
 return s+(unit==="MAE"?"":unit==="%"&&delta?" pp":unit);
}
function available(k=metric()){
 return names.filter(name=>get(name,k).length);
}
function get(name,k=metric()){
 return models.filter(m=>m.variant===name&&(value("seed")==="all"||String(m.seed)===value("seed"))&&m.trials[k]);
}
function aggregate(name,k=metric(),allowed=null){
 const group=get(name,k).filter(m=>!allowed||allowed.includes(m.seed));
 if(!group.length)return null;
 const a=group[0].trials[k].map((_,i)=>mean(group.map(m=>m.trials[k][i])));
 return {name,group,a,avg:mean(a)};
}
function dropdowns(){
 let valid=available();
 if(valid.length<2){
  fillSelect("metric",fieldOptions(),"twin");valid=available();
 }
 const pairs=valid.map(n=>[n,label(n)]);
 for(const [id,prefer] of [["netA","full"],["netB","no_feedback"]]){
  const old=value(id);
  fillSelect(id,pairs,valid.includes(old)?old:prefer);
 }
 if(value("netA")===value("netB"))$("netB").value=valid.find(x=>x!==value("netA"));
 change();
}
function change(who){
 const a=value("netA"),b=value("netB");
 if(a===b){
  const replacement=who==="netA"?pair?.a.name:pair?.b.name;
  $(who==="netA"?"netB":"netA").value=replacement&&replacement!==a?replacement:available().find(n=>n!==a);
 }
 const k=metric(),seedA=get(value("netA")).map(m=>m.seed);
 const ids=get(value("netB")).map(m=>m.seed).filter(seed=>seedA.includes(seed));
 if(!ids.length){
  $("netB").value="full";change("netB");return;
 }
 const A=aggregate(value("netA"),k,ids),B=aggregate(value("netB"),k,ids);
 const reference=D.reference[D.baselines[k]];
 if(!A||!B||A.a.length!==B.a.length)throw new Error("Trial alignment failed");
 pair={a:A,b:B,key:k,reference};
 const [title,unit,digits,higher,group,scope]=fields[k];
 put("comparison",title);put("units",A.a.length+" "+scope);
 put("gap",formatted(A.avg-B.avg,k,true));
 put("scope",(higher?"Higher":"Lower")+" is better. Deltas use each row’s matching full-model seeds. A dash indicates an unmeasured result.");
 put("headline",title);
 const info=m=>stepLabel(m.parameters)+" parameters · "+stepLabel(m.trainable)+" trainable after burn";
 for(const [suffix,g] of [["A",A],["B",B]]){
   const fit=g.group[0];
   put("label"+suffix,label(g.name));put(suffix.toLowerCase()+"Mean",formatted(g.avg));
   put("name"+suffix,suffix+"  /  "+label(g.name));put("note"+suffix,desc[g.name][2]);
   put("size"+suffix,info(fit)+" · "+fit.burn+" burn steps · "+stepLabel(fit.steps)+" supervised · "+stepLabel(fit.student)+" self-fed"+(fit.extra?" · "+fit.extra+" during calibration":"")+(fit.pretrained?" · pretrained on the flight task":""));
 }
 const extended=[A,B].some(r=>r.group[0].pretrained);
 put("equity",extended?"At least one model had a full pretraining run before its final burn. These training budgets differ.":"The two models saw the same test flights. Parameter count and optimization costs can differ.");
 put("method","Matched training "+(ids.length===1?"seed ":"seeds ")+ids.join(", ")+". The plot uses test order. Neighboring positions are separate trials."+(k==="twin"||k==="after"?" Each observation averages an opposing pair.":""));
 $("trialNo").max=A.a.length;
 $("trialNo").value=1;
 const keys=$("keys");keys.replaceChildren();
 for(const [s,style] of [[label(A.name),"amber"],[label(B.name),"water"]]){
   const part=document.createElement("span");part.className=style;part.textContent="●  "+s;keys.append(part);
 }
 if(reference){
   const z=document.createElement("span");z.className="indigo";
   const type=D.baselines[k];
   z.textContent="– –  "+(type==="chance"?"Eight-frame limit":type.startsWith("inertial")?"Tracker and gyro":"Hold")+" · "+formatted(mean(reference));
   keys.append(z);
 }
 chart();table();
}
function chart(){
 if(!pair)return;
 const {a,b,reference,key:k}=pair;
 const j=Number(value("trialNo"))-1;
 const values=[...a.a,...b.a];
 const series=[{data:a.a,color:C.gold,width:1.7},{data:b.a,color:C.cyan,width:1.55}];
 if(reference){
  const line=mean(reference);
  values.push(line);series.unshift({data:a.a.map(()=>line),color:C.blue,width:1.4,dash:[5,5]});
 }
 const hi=Math.max(...values);
 plot($("pairs"),{series,end:a.a.length-1,low:0,high:hi===0?1:hi*1.06,tick:j});
 const cohort=fields[k][5],ids=cohort==="plunges"?D.units.plunge_ids:cohort==="eligible orbits"||cohort==="stable orbits"?D.units.orbital_ids:null;
 const trial=ids?"Original flight "+(ids[j]+1):cohort==="opposing flight pairs"?"Pair "+(j+1):"Flight "+(j+1);
 put("trial",trial+"     ·     A "+formatted(a.a[j])+"     /     B "+formatted(b.a[j])+"     /     Δ "+formatted(a.a[j]-b.a[j],k,true));
}
function table(){
 const k=metric(),all=value("seed")==="all",mode=value("order");
 const ids=available().filter(n=>value("family")==="all"||desc[n][1]===value("family"));
 const result=ids.map(name=>aggregate(name));
 if(mode==="score")result.sort((a,b)=>(a.avg-b.avg)*(fields[k][3]?-1:1));
 if(mode==="size")result.sort((a,b)=>a.group[0].parameters-b.group[0].parameters);
 const tbody=$("variants");tbody.replaceChildren();
 for(const r of result){
  const name=r.name,stats=report[name].metrics[k],row=tbody.insertRow();
  if(name===value("netA"))row.className="picked";
  const btn=document.createElement("button");btn.className="metricBtn";
  btn.textContent=label(name);btn.title=desc[name][2];btn.setAttribute("aria-pressed",String(name===value("netA")));
  row.insertCell().append(btn);
  row.onclick=()=>{$("netA").value=name;change("netA");$("metric").scrollIntoView({block:"start"})};
  const cell=v=>{const t=row.insertCell();t.textContent=v;return t};
  cell(r.group.length);cell(formatted(r.avg));
  const baseline=aggregate("full",k,r.group.map(m=>m.seed));
  const delta=baseline?r.avg-baseline.avg:null;
  const c=cell(formatted(delta,k,true));
  if(delta&&Number(delta.toFixed(fields[k][2]))!==0)c.className=((delta>0)===fields[k][3])?"water":"amber";
  const canShow=stats&&stats.seeds.length===r.group.length&&(all||String(stats.seeds[0])===value("seed"));
  cell(canShow&&name!=="full"?"["+stats.delta.low.toFixed(fields[k][2])+", "+stats.delta.high.toFixed(fields[k][2])+"]":"—");
  for(const field of ["image","blind","twin","on_time","success"])cell(formatted(aggregate(name,field)?.avg,field));
 }
}
function fieldOptions(){
 return Object.entries(fields).filter(([key])=>available(key).length>=2).map(([key,f])=>[key,f[4]+"  /  "+f[0]]);
}
fillSelect("seed",[["all","Matched fits"],...seeds.filter(s=>models.filter(m=>m.seed===s).length>=2).map(s=>[s,s])],"all");
fillSelect("metric",fieldOptions(),"twin");
fillSelect("family",[["all","All families"],...unique(names.map(n=>desc[n][1])).map(x=>[x,x])],"all");
put("count",names.length+" configurations   /   "+models.length+" trained checkpoints");
const base=report.full.metrics;
put("counts",base.image.delta.flights+" ordinary camera flights include "+base.on_time.delta.flights+" plunges. Separate tests cover "+base.inclined.delta.flights+" inclined flights and "+base.twin.delta.flights+" pairs of opposing orbits.");
const ctrl=D.maneuver;
put("controls",ctrl?"Within 15° of the commanded longitude, the immediate trigger succeeded "+ctrl.fixed.within_15+" times, the tracker and gyro "+ctrl.inertial.within_15+" times, and the oracle "+ctrl.oracle.within_15+" times in "+ctrl.oracle.captured+" trials.":"The timing score measures angular error at ignition.");
$("seed").onchange=()=>{fillSelect("metric",fieldOptions(),metric());dropdowns()};
$("metric").onchange=dropdowns;
$("netA").onchange=()=>change("netA");$("netB").onchange=()=>change("netB");
$("switch").onclick=()=>{const a=value("netA");$("netA").value=value("netB");$("netB").value=a;change()};
$("family").onchange=table;$("order").onchange=table;$("trialNo").oninput=chart;
track($("pairs"),j=>{$("trialNo").value=j+1;chart()});onResize(chart);dropdowns();
