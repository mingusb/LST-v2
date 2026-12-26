"use strict";
(() => {
  const by=id=>document.getElementById(id);
  const all=selector=>Array.from(document.querySelectorAll(selector));
  function item(parent, tag, text, value) {
    const el=document.createElement(tag);
    el.textContent=text;
    if (value!==undefined) el.value=value;
    parent.append(el);
    return el;
  }
  const pretty=v=>v===0?"0":v<.001?v.toExponential(3):Number(v.toPrecision(5)).toLocaleString("en",{maximumSignificantDigits:5});
  const set=(e,attr,v)=>e.setAttribute(attr,String(v));
  const hint=by("delayText"), range=by("recallDelay");
  const axisButtons=all("[data-axis]"), gains=all("[data-gain]");
  let axis=0, gain=1;
  function update(){
    const n=Number(range.value), correct=axis===0, g=gain**n;
    const x=64+346*n/24, y=111-93*n*Math.log2(gain)/24;
    hint.textContent=n+(n===1?" step":" steps");
    gains.forEach(b=>set(b,"aria-pressed",Number(b.dataset.gain)===gain));
    axisButtons.forEach(b=>set(b,"aria-pressed",Number(b.dataset.axis)===axis));
    const curve="M64 111L410 "+(111-93*Math.log2(gain));
    set(by("dynFull"),"d",curve);
    set(by("dynSignal"),"d",correct?curve:"");
    set(by("dynGuide"),"d","M"+x+" 18V204");
    set(by("dynDot"),"cx",x);set(by("dynDot"),"cy",y);
    set(by("dynDot"),"fill",correct?"#78dcd6":"#ffca87");
    by("largestGain").textContent=pretty(g);
    by("taskGain").textContent=correct?pretty(g):"0";
    by("dynText").textContent="After "+n+" steps the largest gain is "+pretty(g)+". The response to the first bit is "+(correct?pretty(g):"zero")+".";
    const table=by("recallBody");
    table.replaceChildren();
    for (const [u,v] of [[0,0],[1,1],[0,1],[1,0]]) {
      const z=(axis===0?u:v)*g;
      const h=Number(z>0);
      const row=item(table,"tr","");
      const pair=item(row,"th","("+u+", "+v+")");
      pair.scope="row";
      item(pair,"small",u===v?"Training":"Unseen");
      item(row,"td",pretty(z)).title=String(z);
      item(row,"td",u);
      const out=item(row,"td",h+(u===h?" ✓":" ✕"));
      out.className=u===h?"right":"wrong";
      set(out,"aria-label",h+(u===h?", correct":", incorrect"));
    }
    const regime=gain===1?"Unit gain":gain<1?"Contraction":"Expansion";
    by("caseTitle").textContent=regime+" · "+(correct?"2 of 2":"0 of 2")+" unseen answers correct";
    by("caseText").textContent=correct?(
      gain===1?"The first bit survives at constant amplitude. Its separation stays finite and nonzero at every delay.":
      gain<1?"Both answers remain correct in exact arithmetic, even as the separation halves with every step. A fixed amount of noise can eventually hide it.":
      "The decision is correct, but the stored magnitude doubles at every step. No fixed upper bound works at all delays."):
      "Both training pairs are correct. The model discarded the first bit, so a test pair and a training pair with opposite answers now have identical states. Every fitting head fails on that pair.";
  }
  gains.forEach(b=>b.addEventListener("click",()=>{gain=Number(b.dataset.gain);update();}));
  axisButtons.forEach(b=>b.addEventListener("click",()=>{axis=Number(b.dataset.axis);update();}));
  range.addEventListener("input",update);
  update();
  let bit=1;
  const packets=all("[data-packet]");
  const signed=v=>String(v).replace("-","−");
  function registers(){
    const x=bit?2:-2;
    packets.forEach(b=>set(b,"aria-pressed",Number(b.dataset.packet)===bit));
    const rows=by("registers");
    rows.replaceChildren();
    for(const k of [-3,3]){
      // Initial orientation is the opposite of the one used to fit each label.
      const b=k<0?2:-2, h=k+b, c=k-b, a=(h-c)/2+x;
      const row=item(rows,"tr","");
      item(row,"th","("+signed(h)+", "+signed(c)+")").scope="row";
      item(row,"td",signed(a));
      item(row,"td","("+signed(c+a)+", "+signed(h-a)+")");
      item(row,"td",signed(h+c)).className=k<0?"negative":"right";
    }
    by("registerText").textContent="Output minus cache is "+signed(2*x)+" in both cases. The action never exceeds four in magnitude.";
    const r=Number(by("noiseRadius").value);
    by("noiseText").textContent="±"+r;
    for(const [v,id] of [[-6,"minus"],[6,"plus"]]){
      const bar=by(id+"Band");
      set(bar,"x",210+14*(v-r));
      set(bar,"width",28*r);
      by(id+"Text").textContent="["+signed(v-r)+", "+signed(v+r)+"]";
    }
    const verdict=by("marginVerdict");
    verdict.textContent=r<6?"Both answers guaranteed":r===6?"First ambiguity at zero":"Overlapping readings";
    verdict.className=r<6?"right":"wrong";
    by("marginAdvice").textContent=r<6?
      "Even with this error, every possible reading has the correct sign. The guarantee holds at any delay.":
      "Both memories can produce zero. No decision at zero can be right for both.";
    by("marginDesc").textContent="Answer 0 allows "+by("minusText").textContent+". Answer 1 allows "+by("plusText").textContent+". "+verdict.textContent+".";
  }
  packets.forEach(b=>b.addEventListener("click",()=>{bit=Number(b.dataset.packet);registers();}));
  by("noiseRadius").addEventListener("input",registers);
  registers();
  const audit=window.recallMargins;
  if(audit){
    const limit=by("bearingMargin"), labels=["early","fitted"], scale=audit.grid;
    const sample=audit.example, at=audit.evaluated.map(t=>audit.offsets.indexOf(t));
    const x=v=>36+340*v/90, y=n=>196-176*n/64;
    const passes=(scores,r)=>scores.filter(v=>v>r*scale).length;
    for(const [j,list] of audit.jointMargins.entries()){
      let n=passes(list,0);
      let path="M36 "+y(n);
      for(const v of list.filter(d=>d>0).sort((a,b)=>a-b)){
        path+="H"+x(v/scale).toFixed(3)+"V"+y(--n);
      }
      set(by(labels[j]+"Curve"),"d",path+"H376");
    }
    by("exampleTitle").textContent="Pair "+sample.pair+" · seed "+sample.seed+" · step +"+sample.offset;
    function examine(){
      const radius=Number(limit.value);
      by("bearingRadius").textContent="±"+radius+"°";
      set(by("bearingGuide"),"d","M"+x(radius)+" 15V200");
      const alt=[];
      for(const [j,list] of audit.jointMargins.entries()){
        const n=passes(list,radius),name=labels[j],dot=by(name+"Dot");
        by(name+"Pairs").textContent=n+" / "+list.length;
        alt.push((j?"History":"Post-burn")+" passes "+n+" of "+list.length);
        set(dot,"cx",x(radius));set(dot,"cy",y(n));
      }
      set(by("pairedCurve"),"aria-label","At ±"+radius+"°. "+alt.join(". ")+".");
      const counts=[0,0,0,0];
      for(const row of audit.records){
        const [a,b]=audit.heads.map(k=>row.heads[k].margins);
        for(const i of at)for(let p=0;p<a.length;p++)
          counts[Number(a[p][i]>radius*scale)+2*Number(b[p][i]>radius*scale)]++;
      }
      counts.forEach((n,i)=>by("cell"+i).textContent=String(n));
      by("mistakes").textContent="A rule that sees only the shared measurements must get at least "+
         (counts[1]+counts[2])+" of 768 individual verdicts wrong.";
      by("exampleResult").textContent=sample.held+" steady metrics. Larger error in the pair fell from "+
        (sample.errors[0]/scale).toFixed(3)+"° to "+(sample.errors[1]/scale).toFixed(3)+"°. "+
        (sample.errors[1]+radius*scale<90*scale?"Both history answers still pass at this setting.":"The allowed error can now erase that advantage.");
    }
    limit.addEventListener("input",examine);examine();
  }
  const records=window.leanResults;
  if (!records?.length) return;
  const group=by("sourceGroup"), select=by("sourceTheorem");
  const sum=records.reduce((n,r)=>n+r.theorems.length,0);
  by("proofCount").textContent=records[0].version.replace(/^Lean \(version /,"Lean ")+" · "+sum+
    " checked theorems in "+records.length+" source files. Choose a result to see its statement, proof and dependencies.";
  records.forEach(r=>item(group,"option",r.title+" ("+r.theorems.length+")",r.file));
  function current(){return records.find(r=>r.file===group.value);}
  function show(){
    const r=current(), t=r.theorems.find(e=>e.name===select.value);
    by("sourceFile").textContent=r.file+".lean";
    by("sourceLine").textContent="Line "+t.number+" · "+t.code.split("\n").length+" lines";
    by("sourceBody").textContent=t.code;
    by("sourceBody").scrollTop=0;by("sourceBody").scrollLeft=0;
    by("sourceDeps").textContent=t.deps.length?
       "Foundational axioms reported by Lean · "+t.deps.join(", "):
       "Lean reports no axiom dependencies. The statement may still have explicit hypotheses.";
    by("sourceDownload").href=by("sourceDownload").dataset.base+r.file+".lean";
    by("checkDownload").href=by("sourceDownload").dataset.base+r.file+".checks.json";
  }
  function topic(fullName) {
    const r=current();
    by("sourceAbout").textContent=r.about;
    select.replaceChildren();
    for (const t of r.theorems) item(select,"option",t.name.slice(r.file.length+1),t.name);
    select.value=fullName||r.focus;
    show();
  }
  group.addEventListener("change",()=>topic());
  select.addEventListener("change",show);
  all("[data-theorem]").forEach(a=>a.addEventListener("click",()=>{
    const name=a.dataset.theorem;
    group.value=name.split(".")[0];
    topic(name);
  }));
  topic();
})();
