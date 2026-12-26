"use strict";
(() => {
  const el=id=>document.getElementById(id);
  const spec=window.codedExample, zone=window.operatingZones?.measurements;
  if (!spec || !zone || !el("clocked")) return;
  if (spec.pilot!==zone.profile || spec.reference.length!==50 || spec.slots!==32 ||
      spec.windows!==2*spec.slots*2**spec.length) throw Error("The memory example and calibration differ");
  const put=(id,s)=>el(id).textContent=String(s);
  const mark=v=>v>0?"+":"−";
  const fmt=v=>mark(v)+Math.abs(v).toFixed(4);
  const grid=el("clockedGrid"),cells=[];
  const create=(tag,parent,s="")=>{
    const n=document.createElement(tag);
    n.textContent=s;parent.append(n);return n;
  };
  for (const bank of ["A","B","C"]) {
    create("span",grid,bank);
    cells.push(Array.from({length:spec.slots},()=>create("i",grid)));
  }
  function colour(x){
    const mid=[29,48,62], end=x<0?[77,121,187]:[238,175,98];
    const t=Math.min(Math.abs(x)/5.25,1);
    return "rgb("+mid.map((v,i)=>Math.round(v+(end[i]-v)*t)).join(",")+")";
  }
  let cue,step,letters,turns=false,changedFirst,odd;
  function paint(){
    const n=spec.slots, k=step%n;
    const b=turns?(odd?-cue:cue):letters[letters.length-1];
    const totals=[0,0,0];
    for(let slot=0;slot<n;slot++) {
      const j=(slot-k+n)%n;
      const pulse=j===0?b*spec.amplitude:0;
      const signal=[spec.a[j],spec.b[j]+pulse,spec.b[j]-pulse];
      for(let bank=0;bank<3;bank++){
        const node=cells[bank][slot];
        const value=(cue*spec.cue+signal[bank])/spec.unit;
        totals[bank]+=value;
        node.style.backgroundColor=colour(value);
        node.className=j===0 && bank!==0?"pulse":(bank===0&&spec.a[j]===spec.shallow.marker?"peak":"");
        node.title="Channel "+spec.sites[slot][bank]+" · "+fmt(value);
      }
    }
    const mean=totals.reduce((x,y)=>x+y,0)/spec.width;
    const contrast=totals[1]-totals[2];
    put("wordLabel",turns?"Last eight turns":"Last eight bits");
    put("clockedWord",letters.map(x=>turns?(x>0?"↻":"·"):mark(x)).join(""));
    put("writeMinus",turns?"Hold":"Write −");
    put("writePlus",turns?"Turn 180°":"Write +");
    put("freshLabel",turns?"B − C · direction":"B − C · new bit");
    el("modeCopy").setAttribute("aria-pressed",!turns);
    el("modeTurn").setAttribute("aria-pressed",turns);
    el("turnDemo").hidden=!turns;
    if (turns) {
      put("turnTitle","Step 1 · "+(changedFirst?"half turn":"hold direction"));
      put("turnExplain","All later inputs stay the same. Flip this one observation from "+
        step+" steps ago to reverse the final direction. A dot indicates a hold and ↻ a half turn.");
    }
    put("clockedOld",fmt(mean));
    put("clockedFresh",fmt(contrast));
    put("clockedPair",mean*contrast>0?"Seen pair":"Unseen pair");
    put("clockedSite","Step "+(step+1)+" · site "+(k+1)+" of "+n);
    el("cuePlus").setAttribute("aria-pressed",cue>0);
    el("cueMinus").setAttribute("aria-pressed",cue<0);
    grid.setAttribute("aria-label","Three banks of 32 channels. Site "+(k+1)+
      " carries a "+(contrast>0?"positive":"negative")+" pulse in bank B and its opposite in bank C.");
  }
  function reset(){
    cue=1;step=spec.length-1+Number(turns);
    changedFirst=turns;odd=turns;
    letters=Array(spec.length).fill(-1);paint();
  }
  function write(b){
    if(turns && b>0) odd=!odd;
    letters=letters.slice(1).concat(b);step+=1;paint();
  }
  el("modeCopy").addEventListener("click",()=>{turns=false;reset();});
  el("modeTurn").addEventListener("click",()=>{turns=true;reset();});
  el("flipEarlier").addEventListener("click",()=>{
    if(!turns)return;
    changedFirst=!changedFirst;odd=!odd;paint();
  });
  el("cuePlus").addEventListener("click",()=>{cue=1;paint();});
  el("cueMinus").addEventListener("click",()=>{cue=-1;paint();});
  el("writePlus").addEventListener("click",()=>write(1));
  el("writeMinus").addEventListener("click",()=>write(-1));
  el("clockedReset").addEventListener("click",reset);
  reset();

  // Scalar four-tap calculation. This does not recalculate the 50-row table.
  const y=v=>90-37*Math.log2(v);
  const cases=[
    ["Low","The cue fades","The sum is below one. After enough steps even a small reading error can hide the cue."],
    ["Unit","The cue persists","All four values agree. Their weighted average is exactly the initial cue at every step."],
    ["High","The cue grows","The sum exceeds one. The cue remains distinguishable but its amplitude has no finite upper bound."]
  ];
  const curves=cases.map(([id],i)=>{
    const v=[1,1,1,1];
    for(let j=3;j<259;j++) v.push(((i+6)*v[j]+19*(v[j-1]+v[j-2]+v[j-3]))/64);
    const path=el("gain"+id);
    path.setAttribute("d",v.slice(3).map((z,t)=>(t?"L":"M")+(46+528*t/256).toFixed(2)+" "+y(z).toFixed(2)).join(""));
    return {path,last:v[259]};
  });
  function gain(){
    const d=Number(el("directGain").value), index=d-6, last=curves[index].last;
    curves.forEach(({path},i)=>{
      path.setAttribute("stroke",i===index?"#78dcd6":"#53687e");
      path.setAttribute("stroke-width",i===index?3:1.4);
    });
    put("directRead",d+"/64");put("tapTotal",(d+57)+"/64");
    put("tapFinal",last.toFixed(4)+"×");
    put("gainStatus",cases[index][1]);put("gainMeaning",cases[index][2]);
    el("gainPoint").setAttribute("cy",y(last));
    el("gainChart").setAttribute("aria-label","Total weight "+(d+57)+"/64. After 256 updates relative cue amplitude is "+last.toFixed(4)+".");
  }
  el("directGain").addEventListener("input",gain);gain();

  function channelError(){
    const radius=Number(el("channelRadius").value);
    // The fault in the example reduces the marker score by twice the
    // number of other A sites per unit. It does not touch the pulse or input.
    const reduction=2*(spec.slots-1)*radius, score=2*spec.amplitude-reduction;
    put("channelRead",radius+" / "+spec.unit);
    put("changedScore",String(score).replace("-","−"));
    put("channelStatus",score>0?"Pulse recovered":"Pulse erased");
    el("channelStatus").className=score>0?"right":"wrong";
    put("channelMeaning",score>0?
      "The score loses "+reduction+" points and stays above zero. The circuit can restore the original direction.":
      "The score loses "+reduction+" points. All the gates are now off, so the circuit loses the direction.");
  }
  el("channelRadius").addEventListener("input",channelError);channelError();

  let inside=0;
  spec.reference.forEach((v,j)=>{
    const a=zone.lower[j],b=zone.upper[j];
    if(a<=v && v<=b && spec.inPilot.includes(j+1)) inside++;
    const row=create("tr",el("clockedRows"));
    create("th",row,zone.names[j]).setAttribute("scope","row");
    for(const x of [a,v,b])create("td",row,x.toPrecision(7)).title=String(x);
  });
  put("clockedScope",inside+" of 50 measurements remain inside their pilot intervals and within "+
      "one billionth of a pilot scale of one reference. The check covers "+
      spec.windows.toLocaleString("en-US")+" windows, from two cues, 32 clock positions and all 256 eight-bit words.");
})();
