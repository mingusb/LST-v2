"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const panel=$("zones"), data=window.operatingZones;
  if (!panel || !data) return;
  const z=data.measurements, summaries=data.report.groups;
  const group=$("zoneGroup"), fit=$("zoneFit"), show=$("zoneWhich"), search=$("zoneFind");
  const filters=Array.from(panel.querySelectorAll("button[data-set]"));
  const num=x=>x.toLocaleString("en-US");
  const precision=x=>x===0?"0":(Math.abs(x)<1e-4||Math.abs(x)>=1e4?x.toExponential(3):Number(x.toPrecision(5)).toString());
  const exact=x=>Number(x.toPrecision(10)).toString();
  function tag(parent,kind,caption="",cls="") {
    const e=document.createElement(kind);
    e.textContent=caption;
    e.className=cls;
    parent.append(e);
    return e;
  }
  const count=(input,test)=>input.filter(row=>row[test]).length;
  let chosen=42, rows=[], selection=[], displayed=[];
  const time=window.lifetimeAudit;
  const labels={test_32_clean:"Camera",whirl_test_8_clean:"Fast orbit",dense_test_4_clean:"Dense",polar_test_2_clean:"Polar"};
  const retries=time.posthoc;
  const total=k=>retries.reduce((v,r)=>v+r[k],0);
  const change=(before,after)=>before+" → "+after;
  $("spikeTotal").textContent=num(total("missesBefore"))+" of "+num(time.groups.mixed.all.positions)+" forecasts";
  for(const r of retries){
    const tr=tag($("retryRows"),"tr");
    tag(tr,"th",labels[r.cohort]).scope="row";
    [r.seed,num(r.events),change(r.missesBefore,r.missesAfter),change(r.before.length,r.after.length),
     r.beforeAngle.toFixed(3)+"°",r.afterAngle.toFixed(3)+"°"].forEach(v=>tag(tr,"td",v));
  }
  $("retryInterpret").textContent="Over "+num(total("positions"))+" forecasts in these groups the retry left "+
    num(total("missesAfter"))+" misses on the seven direct targets. Bearing error increased in "+
    retries.filter(r=>r.afterAngle>r.beforeAngle).length+" of "+retries.length+" groups.";
  function row(j) {
    const all=selection.map(([g,s])=>z[g][s]);
    const subs=summaries[group.value].fits;
    const fits=Array.from(new Set(selection.map(q=>q[1]))).map(s=>subs[s]);
    const bad=all.reduce((v,r)=>v+r.misses[j],0);
    const out=all.reduce((v,r)=>v+r.outside[j],0);
    const held=bad===0, within=out===0;
    const possible=fits.every(f=>f.possible.includes(j+1));
    const best=Math.max(...fits.map(f=>f.optimum[j]));
    const worst=Math.max(...all.map(r=>r.worst[j]));
    return {j,all:true,held,within,possible,best,worst,bad,out,
      both:held&&within,neither:!held&&!within,heldOnly:held&&!within,rangeOnly:!held&&within};
  }
  function details(c) {
    const el=$("zoneDetail");
    el.hidden=!c;
    if (!c) return;
    chosen=c.j;
    displayed.forEach(([j,tr,b])=>{
      tr.classList.toggle("picked",j===chosen);
      b.setAttribute("aria-pressed",String(j===chosen));
    });
    $("zoneName").textContent=z.names[chosen];
    $("zoneStatus").textContent=(c.held?"Steady":"Varying")+" · "+(c.within?"Inside pilot range":"Outside at least once");
    const target=$("zoneEnvelope");
    target.replaceChildren();
    const table=tag(target,"table"), line=tag(tag(table,"thead"),"tr");
    ["Test","Seed","Burn-in","Minimum","Maximum","Below","Above"].forEach(txt=>tag(line,"th",txt).scope="col");
    const body=tag(table,"tbody");
    selection.forEach(([g,s])=>{
      const f=z[g][s], tr=tag(body,"tr");
      tag(tr,"th",g==="mixed"?"Mixed":"Camera").scope="row";
      [s,exact(f.point[chosen]),exact(f.minimum[chosen]),exact(f.maximum[chosen]),
       num(f.below[chosen]),num(f.above[chosen])].forEach(v=>tag(tr,"td",v));
    });
    const parts=selection.map(([g,s])=>time.groups[g].fits[s]);
    const sum=(key,metric=false)=>parts.reduce((v,a)=>v+(metric?a[key][chosen]:a[key]),0);
    const n=sum("streams"),pairs=sum("transitions");
    const sequences=sum("noCentre",true);
    for(const [name,key] of [["seqAffected","affected"],["seqImpossible","noCentre"],["seqLate","lateNoCentre"],["seqPairs","adjacent"]]){
      $(name).textContent=num(sum(key,true))+" / "+num(name==="seqPairs"?pairs:n);
    }
    $("seqExplain").textContent=sequences===0?
      "Within each run a constant could fit these readings. A shared point across runs is a stricter test.":
      "For "+num(sequences)+" of "+num(n)+" runs, even a separate target chosen after seeing that run cannot work. Consecutive readings more than two tolerances apart cannot share a target.";
    $("zoneText").textContent="Pilot range "+exact(z.lower[chosen])+" to "+exact(z.upper[chosen])+
      ". The point tolerance is ±"+precision(z.tolerance*z.scale[chosen])+" in the original units. "+
      (c.held?"The burn-in point covers every selected observation.":
       c.possible?"The recorded range permits another fixed reference.":
       "Even a centre chosen after seeing the full range would exceed the tolerance in at least one fit.");
  }
  function filter() {
    const q=search.value.toLowerCase().trim(), value=show.value;
    const subset=rows.filter(r=>r[value] && (q===""||
      (/^\d+$/.test(q)?r.j+1===Number(q):z.names[r.j].toLowerCase().includes(q))));
    filters.forEach(b=>b.setAttribute("aria-pressed",String(value===b.dataset.set)));
    $("zoneCount").textContent=subset.length+" of 50 metrics";
    const body=$("zoneRows");
    body.replaceChildren();
    displayed=subset.map(c=>{
      const tr=tag(body,"tr"), th=tag(tr,"th");
      th.scope="row";
      const b=tag(th,"button",z.names[c.j]);
      b.type="button";
      b.addEventListener("click",()=>details(c));
      [c.held,c.within].forEach(v=>tag(tr,"td",v?"Yes":"No",v?"pass":"fail"));
      [num(c.bad),num(c.out),precision(c.worst),precision(c.best)].forEach(v=>tag(tr,"td",v));
      return [c.j,tr,b];
    });
    if (!subset.length) tag(tag(body,"tr"),"td","No matching rows. Clear the search or select another filter.").colSpan=7;
    details(subset.find(c=>c.j===chosen)||subset[0]);
    body.parentElement.parentElement.scrollTop=0;
  }
  function refresh() {
    const sources=group.value==="pooled"?["camera","mixed"]:[group.value];
    const seeds=fit.value==="all"?Object.keys(z.camera):[fit.value];
    selection=sources.flatMap(g=>seeds.map(s=>[g,s]));
    rows=z.names.map((_,j)=>row(j));
    filters.forEach(b=>b.querySelector("b").textContent=String(count(rows,b.dataset.set)));
    const n=selection.reduce((v,[g,s])=>v+z[g][s].n,0);
    const held=count(rows,"held"),possible=count(rows,"possible");
    $("zoneBest").textContent=possible+" / 50";
    $("zoneVerdict").textContent=(held===possible?
      "The saved burn-in point already holds all "+held+" metrics that any fixed centre could cover on these traces.":
      "The burn-in point holds "+held+" metrics. A different centre could cover up to "+possible+".")+
      " "+count(rows,"heldOnly")+" stay steady outside the pilot range. "+count(rows,"rangeOnly")+" stay in range while varying.";
    $("zoneSize").textContent=num(n)+" evaluated positions across "+seeds.length+
      (seeds.length===1?" fit. ":" fits. ")+"Off point and outside are counts of positions. Drift is measured in pilot scales. Select a metric to see original values.";
    filter();
  }
  [group,fit].forEach(el=>el.addEventListener("change",refresh));
  show.addEventListener("change",filter);
  search.addEventListener("input",filter);
  filters.forEach(b=>b.addEventListener("click",()=>{
    show.value=b.dataset.set;
    search.value="";
    filter();
  }));
  refresh();
  panel.hidden=false;
  if (location.hash==="#zones") panel.scrollIntoView();
})();
