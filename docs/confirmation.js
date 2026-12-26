"use strict";
(()=>{
 const designs=[window.confirmation,...(window.replications||[])].filter(Boolean);
 if(!designs.length)return;
 const conditionNames=["Camera only","Instruments and dropout","Self-fed","Whirl","Dense approach","Polar orbit"];
 const labels={controlled:"With control",history:"History only",original:"Original"};
 const human={fast_heads_moments:"Moments",sheltered_narrow_shape:"Shape · narrow",soft_short_shape:"Shape · soft",
   fill_energy_shape_roll:"Window spread",margin_log4x24t32_energy_shape_roll:"Window spread · reserve"};
 const name=d=>human[d.controller]||d.controller.replaceAll("_"," ");
 const quantity=x=>x.toLocaleString("en-US");
 const accuracy=v=>v===null?"Pending":v<=1.10?"Passed":"Missed";
 const recovery=v=>!v?"Pending":v.maximum<1?"Passed":"Missed";
 const color=value=>({Passed:"water",Missed:"over",Pending:"dim"})[value];
 const result=(id,value)=>{text(id,value);$(id).className=color(value)};
 const precision=v=>v===0?"0":v<.001?v.toExponential(2):Number(v.toPrecision(4)).toString();
 let design,seed,scene=0,ix=42;
 function metricView(){
  const c=seed.controlled;
  for(const [j,el] of Array.from($("holdGrid").children).entries()){
   el.setAttribute("aria-pressed",String(j===ix));
  }
  text("holdName",c.names[ix]);
  text("holdRef","Burn reference "+number(seed.target[ix])+" · One scale "+number(design.units[ix])+
    ". Bars show the largest departure in scales on a logarithmic axis. The line marks 10⁻⁵.");
  const cohort=c.cohorts[scene];
  if(cohort.misses){
    const misses=cohort.misses[ix];
    const summary=misses?"Exceeded tolerance at "+quantity(misses)+" of "+quantity(cohort.vectors)+
      " targets. Largest departure on flight "+(cohort.flight[ix]+1)+", target "+cohort.target[ix]+".":
      "All "+quantity(cohort.vectors)+" readings stayed within tolerance.";
    $("holdRef").textContent+=" "+summary;
  }
  const block=$("holdComparisons");
  block.replaceChildren();
  for(const [key,name] of Object.entries(labels)){
   if(!seed[key])continue;
   const phase=seed[key].cohorts[scene],v=phase.worst[ix],item=document.createElement("div");
   const label=document.createElement("span"),ruler=document.createElement("i");
   const bar=document.createElement("b"),display=document.createElement("strong");
   display.textContent=precision(v);label.textContent=name;
   const style={exact:"water",tight:"indigo",near:"amber",miss:"over"}[status(v)];
   display.className=bar.className=style;
   ruler.setAttribute("aria-hidden","true");
   bar.style.width=(v===0?0:Math.max(.6,Math.min(100,(Math.log10(v)+12)*100/14)))+"%";
   ruler.append(bar);item.append(label,ruler,display);
   item.title="Median "+precision(phase.median[ix])+" · Worst "+precision(v);
   block.append(item);
  }
 }
 function compare(){
  scene=+$("holdScene").value;
  const t=seed.controlled.cohorts[scene],table=$("holdTable"),body=table.tBodies[0];
  body.replaceChildren();
  for(const [key,title] of Object.entries(labels)){
   if(!seed[key])continue;
   const stats=seed[key].cohorts[scene],row=body.insertRow();
   for(const value of [title,stats.tight+" / 50",decimals(stats.angle_deg)+"°",
      decimals(stats.radius_pct,1)+"%",decimals(stats.rgb_mae,5),decimals(stats.hold_mae,5),pct(stats.action)]){
     const c=row.insertCell();c.textContent=value;c.dataset.label=table.tHead.rows[0].cells[c.cellIndex].textContent;
   }
  }
  text("holdCaption",conditionNames[scene]+" · "+t.flights+" flights × "+quantity(t.frames)+" targets each. "+
     (t.misses?"At the median target "+t.typical_held+" metrics were within tolerance. "+
       "At the worst target "+t.worst_held+" were. ":"")+
     "Select a metric for its maximum departure and the number of misses."+
     (seed.original&&seed.history?"":" Completed comparisons appear as they are verified."));
  const grid=$("holdGrid");
  grid.replaceChildren();
  for(const [j,v] of t.worst.entries()){
    const btn=document.createElement("button");
    btn.textContent=String(j+1).padStart(2,"0");btn.dataset.state=status(v);
    btn.title=seed.controlled.names[j]+" · "+precision(v)+" scales";
    btn.setAttribute("aria-label",btn.title);
    btn.onclick=()=>{ix=j;metricView()};
    grid.append(btn);
  }
  metricView();
 }
 function selectSeed(){
  seed=design.records[+$("holdSeed").value];
  const p=seed.controlled;
  text("holdScore",p.tight+" / 50");
  text("holdPairs",quantity(p.paired)+" equal");
  result("holdAccuracy",accuracy(seed.accuracy));
  result("holdImpulse",recovery(seed.impulse));
  const acc=seed.accuracy===null?"The accuracy comparison is pending.":
      "The largest ordinary error ratio is "+decimals(seed.accuracy,4)+"× against a 1.10× limit.";
  const impulse=!seed.impulse?"Disturbance testing is pending.":
     "The largest remaining disturbance at step 30 is "+decimals(seed.impulse.maximum,4)+"× the initial difference.";
  text("holdRule",quantity(p.vectors)+" forecasts · "+p.exact+" readings match the fixed reference exactly throughout. "+acc+" "+impulse);
  compare();
 }
 function selectDesign(){
  design=designs[+$("holdDesign").value];
  for(const [j,button] of Array.from($("designCards").children).entries()){
   button.setAttribute("aria-pressed",String(designs[j]===design));
  }
  const n=design.records.length;
  const key=design.variant.replaceAll("_"," ");
  text("holdSummary","The "+key+" model held "+design.intersection+" of 50 measurements within tolerance across every tested condition and "+
     (n===1?"the first completed training seed.":"all "+n+" completed training seeds.")+
     " We have verified "+n+" of "+design.seeds.length+" controlled runs. The development selectors above have no effect on these results.");
  text("holdLock","Frozen design · SHA-256 "+design.stamp);
  $("holdCsv").href="data/controllers/"+(design.file||"confirmation")+".csv";
  fillSelect("holdSeed",design.records.map((item,j)=>[j,"Seed "+item.seed]),0);
  fillSelect("holdScene",design.cohorts.map((item,j)=>[j,conditionNames[j]+" · "+item.split(":")[1]+" flights"]),scene);
  selectSeed();
 }
 $("confirmation").hidden=false;
 for(const [i,d] of designs.entries()){
  const button=document.createElement("button"),title=document.createElement("b");
  title.textContent=name(d);
  button.append(title);
  const line=document.createElement("span");
  for(const seed of d.seeds){
   const r=d.records.find(r=>String(seed)===r.seed),item=document.createElement("span");
   const summary=document.createElement("strong");
   if(!r){
    summary.textContent="–";
    item.title="Verification pending";
   }else{
    const a=accuracy(r.accuracy),m=recovery(r.impulse);
    const fail=a==="Missed"||m==="Missed";
    summary.textContent=r.controlled.tight+(fail?" •":"");
    summary.className=fail?"over":a==="Passed"&&m==="Passed"?"water":"dim";
    item.title="Accuracy "+a.toLowerCase()+". Recovery "+m.toLowerCase()+".";
   }
   item.append("Seed "+seed,summary);
   line.append(item);
  }
  button.append(line);
  button.onclick=()=>{$("holdDesign").value=String(i);selectDesign()};
  $("designCards").append(button);
 }
 const q=new URLSearchParams(location.search);
 fillSelect("holdDesign",designs.map((d,j)=>[j,name(d)]),Math.max(0,designs.findIndex(d=>d.trial===q.get("trial"))));
 $("holdDesign").onchange=selectDesign;
 $("holdScene").onchange=compare;
 $("holdSeed").onchange=selectSeed;
 selectDesign();
 const requested=design.records.findIndex(r=>r.seed===q.get("seed"));
 if(requested>=0){$("holdSeed").value=String(requested);selectSeed()}
})();
