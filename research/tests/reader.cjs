// Dependency-free interaction checks. No browser, GPU, simulation or model.
// Run with node tests/reader.cjs viewer [output/site].
"use strict";
const fs=require("node:fs");
const path=require("node:path");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const read=f=>fs.readFileSync(f,"utf8");

class Element {
  constructor(tag) {
    this.tag=tag;
    this.children=[]; this.listeners={}; this.style={}; this.attrs={}; this.dataset={};
    this.className=""; this.textContent=""; this.value="";this.hidden=false;
    this.classList={toggle:(key,on)=>{this.attrs["class."+key]=String(on);}};
  }
  append(...nodes) {
    for(const n of nodes) {
      if (typeof n==="object") n.parentElement=this;
      if (this.tag==="select"&&!this.children.length) this.value=n.value;
      this.children.push(n);
    }
  }
  replaceChildren(...nodes){this.children=[];this.append(...nodes);}
  setAttribute(k,v){this.attrs[k]=String(v);}
  addEventListener(k,f){(this.listeners[k]??=[]).push(f);}
  emit(k,args={}){for(const f of this.listeners[k]||[])f({target:this,preventDefault(){},...args});}
  click(){this.emit("click");}
  focus(){this.emit("focus");}
  scrollIntoView(){this.scrolled=true;}
  querySelector(k){return this.children.find(e=>e.tag===k);}
  getContext(){return {
    createImageData:(w,h)=>({data:new Uint8ClampedArray(4*w*h)}),
    putImageData:img=>{this.pixels=img.data;}
  };}
}

function page(root,html,hash) {
  const code=read(path.join(root,html));
  const ids={}, groups={};
  for (const m of code.matchAll(/<(\w+)\b([^<>]*)>/g)) {
    const tag=m[1], body=m[2];
    const attrs=Object.fromEntries(Array.from(body.matchAll(/([\w-]+)="([^"]*)"/g),a=>[a[1],a[2]]));
    const el=new Element(tag);el.attrs=attrs;
    el.value=attrs.value||"";
    el.width=Number(attrs.width);el.height=Number(attrs.height);
    el.hidden=/\bhidden\b/.test(body);
    if(attrs.id) {
      assert(!ids[attrs.id],"Repeated ID "+attrs.id);
      ids[attrs.id]=el;
    }
    for (const k of Object.keys(attrs)) if (k.startsWith("data-")) {
      el.dataset[k.slice(5)]=attrs[k];
      (groups["["+k+"]"]??=[]).push(el);
    }
  }
  function get(id){assert(ids[id],html+" missing #"+id);return ids[id];}
  const doc={getElementById:get,createElement:t=>new Element(t),querySelectorAll:q=>groups[q]||[]};
  const context=vm.createContext({document:doc,location:{hash},window:{},URLSearchParams});
  function script(src) {
    assert(code.includes('src="'+src+'"'), "Missing script "+src);
    vm.runInContext(read(path.join(root,src)),context,{filename:src});
  }
  return {get,groups,script,w:context.window,context};
}

function vision(root) {
  const {get,script,w}=page(root,"paper.html","#patchLab");
  script("data/geometry/lst_trace.js");script("vision.js");
  const t=w.lstTrace;
  assert.equal(get("patchLab").hidden,false);
  assert(get("patchLab").scrolled);
  const patches=get("vlPatches").children, blocks=get("vlBlocks").children;
  assert.equal(patches.length,32);assert.equal(blocks.length,6);
  assert.equal(get("rawGrid").pixels.length,64*32*4);
  assert.equal(get("rawPrediction").pixels.length,64*32*4);
  const inspect=q=>{
    assert.equal(get("patchId").textContent,"Patch "+(q+1));
    assert.equal(patches[q].attrs["aria-pressed"],"true");
    assert.equal(patches.filter(p=>p.tabIndex===0).length,1);
    for(let y=0;y<8;y++) for(let x=0;x<8;x++) for(let c=0;c<3;c++)
      assert.equal(get("patchZoom").pixels[4*(8*y+x)+c],
        Math.round(255*t.frame[8*Math.floor(q/8)+y][8*(q%8)+x][c]));
  };
  inspect(t.meta.patch);
  patches[t.meta.patch].emit("keydown",{key:"ArrowDown"});inspect(t.meta.patch+8);
  for(let i=0;i<32;i++){patches[i].click();inspect(i);}
  get("patchReset").click();
  inspect(t.meta.patch);
  const seen=new Set();
  blocks.forEach((b,l)=>{
    b.click();
    assert.equal(b.attrs["aria-pressed"],"true");
    const heads=get("vlHeads").children;
    assert.equal(heads.length,3);
    heads.forEach((head,j)=>{
      const a=t.attn[l][j][t.meta.patch];
      assert(Math.abs(1-a.reduce((s,v)=>s+v,0))<3e-6);
      const w=(100*a.slice(32).reduce((s,v)=>s+v,0)).toFixed(1);
      assert.equal(head.children[0].children[1].textContent,w+"% registers");
      const cells=[...head.children[1].children,...head.children[2].children];
      assert.equal(cells.length,36);
      for(const i of [0,31,32,35]){
        cells[i].click();
        assert(get("vlRead").textContent.includes((100*a[i]).toFixed(3)+"%"));
      }
      seen.add(w);
    });
  });
  assert(seen.size>10);
  for(const [input,out,max] of [["vlChannel","vlCh",48],["vlState","vlSelect",96]]){
    get(input).value=String(max);
    get(input).emit("input"); assert.equal(get(out).textContent,String(max));
  }
  assert(get("vlExplain").textContent.includes("1.8387"));
  assert.equal(get("vlTime").children.length,2);
  assert.equal(get("vlReduced").children.length,8);
  console.log("32 patch crops, 18 attention maps, 48- and 96-channel inspectors");
}

function zones(root){
  const {get,groups,script,w}=page(root,"controllers.html","#zones");
  const scores=groups["[data-set]"];
  get("zones").querySelectorAll=q=>q==="button[data-set]"?scores:[];
  for(const b of scores)b.append(new Element("b"));
  get("zoneGroup").value="pooled"; get("zoneFit").value="all"; get("zoneWhich").value="all";
  const wrap=new Element("div");
  wrap.append(get("zoneTable"));get("zoneTable").append(get("zoneRows"));
  script("data/controllers/zones.js");script("data/controllers/persistence.js");script("zones.js");
  assert(get("zones").scrolled);
  const z=w.operatingZones;
  assert.equal(get("zoneRows").children.length,50);
  assert.equal(get("zoneBest").textContent,"30 / 50");
  assert.equal(scores[3].children[0].textContent,"26");
  for(const group of ["pooled","camera","mixed"])for(const seed of ["all","101","202","303"]){
    get("zoneGroup").value=group;get("zoneFit").value=seed;
    get("zoneGroup").emit("change");
    const m=z.report.groups[group], r=seed==="all"?m:m.fits[seed];
    assert.equal(get("zoneBest").textContent,r.possible.length+" / 50");
    for(const name of ["held","within","both","neither","all"]){
      const button=scores.find(b=>b.dataset.set===name);
      button.click();
      const n=name==="all"?50:name==="both"?r.held.filter(j=>r.within.includes(j)).length:
        name==="neither"?50-new Set(r.held.concat(r.within)).size:r[name].length;
      assert.equal(button.children[0].textContent,String(n));
      assert.equal(get("zoneRows").children.length,n||1);
    }
  }
  get("zoneGroup").value="pooled";get("zoneFit").value="all";get("zoneFit").emit("change");
  get("zoneFind").value="43";get("zoneFind").emit("input");
  assert.equal(get("zoneRows").children.length,1);
  assert(get("zoneName").textContent.startsWith("43 "));
  assert.equal(get("seqImpossible").textContent,"618 / 618");
  assert.equal(get("seqLate").textContent,"618 / 618");
  assert.equal(get("seqPairs").textContent,"31,721 / 31,782");
  assert.equal(get("retryRows").children.length,4);
  assert(get("spikeTotal").textContent.startsWith("68 of 20,880"));
  get("zoneFind").value="27";get("zoneFind").emit("input");
  assert.equal(get("seqAffected").textContent,"7 / 618");
  assert.equal(get("seqLate").textContent,"2 / 618");
  get("zoneFind").value="No matching record";get("zoneFind").emit("input");
  assert(get("zoneDetail").hidden);
  scores.find(b=>b.dataset.set==="all").click();
  get("zoneRows").children[0].children[0].children[0].click();
  assert(get("zoneName").textContent.startsWith("01 "));
  assert(!get("zoneDetail").hidden);
  console.log("12 evaluation selections, all count filters, search and extrema");
}

function compass(root) {
  const {get,script,context}=page(root,"controllers.html","#memory");
  const ctx=Object.fromEntries(["save","translate","beginPath","moveTo","lineTo","stroke",
    "arc","fill","fillText","setLineDash","restore"].map(key=>[key,()=>{}]));
  Object.assign(context,{
    $:get, C:{}, text:(id,t)=>get(id).textContent=t, onResize:()=>{},
    setupCanvas:()=>({ctx,w:420,h:420}),
    fillSelect:(id,labels,index)=>{get(id).replaceChildren(...labels);get(id).value=index;}
  });
  context.location.search="?readout=burn_command";
  script("data/controllers/twins.js");script("data/controllers/margins.js");script("twins.js");
  const check=(first,err)=>{
    assert.equal(get("pairSeed").value,"2");
    assert.equal(get("pairRange").value,"21");
    assert.equal(get("pairMoment").value,"5");
    assert(get("pairDegrees").textContent.startsWith("Control + "+first));
    assert(get("pairDegrees").textContent.includes("A "+err+"°"));
    assert.equal(get("pairBars").children.filter(b=>b.attrs["aria-pressed"]==="true").length,1);
  };
  check("post-burn","149.2");
  assert(get("memory").scrolled);
  get("pairFitted").onclick();check("history","25.7");
  get("pairEarly").onclick();check("post-burn","149.2");
  console.log("Matched compass switches both readouts on pair 21");
}

function clocked(root){
  const {get,script,w}=page(root,"proofs.html","#clocked");
  script("data/controllers/zones.js");script("data/controllers/coded.js");script("clocked.js");
  const info=w.codedExample, p=w.operatingZones.measurements;
  const rows=get("clockedRows").children;
  assert.equal(rows.length,50);
  rows.forEach((row,j)=>{
    assert.equal(row.children[0].textContent,p.names[j]);
    assert.equal(Number(row.children[2].title),info.reference[j]);
    assert(p.lower[j]<=info.reference[j] && info.reference[j]<=p.upper[j]);
  });
  assert.equal(info.windows,16384);assert(get("clockedScope").textContent.includes("50 of 50"));
  assert.equal(get("clockedWord").textContent,"−".repeat(8));
  for(const [num,amp] of [[6,"0.2370×"],[7,"1.0000×"],[8,"4.2579×"]]){
    get("directGain").value=String(num);get("directGain").emit("input");
    assert.equal(get("tapTotal").textContent,(num+57)+"/64");
    assert.equal(get("tapFinal").textContent,amp);
    const line=get(["gainLow","gainUnit","gainHigh"][num-6]);
    assert.equal(line.attrs["stroke-width"],"3");
    assert.equal(line.attrs.d.split("L").length,257);
    assert(!line.attrs.d.includes("NaN"));
  }
  for(let r=0;r<=6;r++){
    get("channelRadius").value=String(r);get("channelRadius").emit("input");
    assert.equal(get("channelRead").textContent,r+" / 256");
    const delta=Array.from({length:32},(_,i)=>i===1?-r:r);
    const actual=344+32*delta[1]-delta.reduce((a,b)=>a+b,0);
    assert.equal(get("changedScore").textContent,String(actual).replace("-","−"));
    assert.equal(get("channelStatus").textContent,r<6?"Pulse recovered":"Pulse erased");
  }
  const all=get("clockedGrid").children;
  assert.equal(all.length,99);
  let word="−".repeat(8);
  for(let i=0;i<64;i++){
    const bit=((i*7)%13)<6;
    word=word.slice(1)+(bit?"+":"−");
    get(bit?"writePlus":"writeMinus").click();
    assert.equal(get("clockedWord").textContent,word);
    for(const cue of [true,false]){
      get(cue?"cuePlus":"cueMinus").click();
      const j=(8+i)%32, active=all.filter(n=>n.className==="pulse");
      assert.equal(active.length,2);
      assert.equal(all.find(n=>n.className==="peak"),all[1+(j+1)%32]);
      assert.equal(active[0],all[34+j]);assert.equal(active[1],all[67+j]);
      assert.equal(get("clockedOld").textContent,(cue?"+":"−")+"1.1992");
      assert.equal(get("clockedFresh").textContent,(bit?"+":"−")+"1.3438");
      assert.equal(get("clockedPair").textContent,bit===cue?"Seen pair":"Unseen pair");
      for(const bank of [1,2]){
        const channel=info.sites[j][bank];
        assert(active[bank-1].title.startsWith("Channel "+channel+" · "));
      }
    }
  }
  get("clockedReset").click();
  assert.equal(get("clockedWord").textContent,"−".repeat(8));
  assert.equal(get("cuePlus").attrs["aria-pressed"],"true");
  get("modeTurn").click();
  assert.equal(get("turnDemo").hidden,false);
  assert.equal(get("clockedWord").textContent,"·".repeat(8));
  assert.equal(get("clockedFresh").textContent,"−1.3438");
  for(let t=0;t<35;t++){
    const entered=get("clockedWord").textContent, before=get("clockedFresh").textContent;
    get("flipEarlier").click();
    assert.equal(get("clockedWord").textContent,entered);
    assert.notEqual(get("clockedFresh").textContent,before);
    const flipped=get("clockedFresh").textContent;
    get("writeMinus").click();
    assert.equal(get("clockedFresh").textContent,flipped);
    get("writePlus").click();
    assert.equal(get("clockedFresh").textContent,before);
  }
  get("modeCopy").click();
  assert.equal(get("turnDemo").hidden,true);
  console.log("96 channels, both tasks, opposite histories, three gains and 50 calibration values");
}

function proofs(root) {
  const {get,groups,script,w}=page(root,"proofs.html","");
  // A browser selects the first option when a select becomes nonempty.
  script("data/geometry/lean.js");script("data/controllers/margins.js");script("proofs.js");
  const a=w.recallMargins;
  for(let r=0;r<=90;r++){
    get("bearingMargin").value=String(r);get("bearingMargin").emit("input");
    const counts=[0,0,0,0],ok=[0,0];
    // Independent reconstruction from circular distances to the two true positions.
    for(let i=0;i<64;i++){
      let common=3;
      for(const fit of a.records)for(const t of [0,5]){
        let mask=0;
        for(const [j,head] of a.heads.entries()){
          const q=fit.heads[head].coordinates[i][t];
          const err=q.map((v,side)=>Math.abs(v-(side?90000:-90000)));
          if(err.every(v=>Math.min(v,360000-v)+1000*r<90000))mask|=1<<j;
        }
        counts[mask]++;common&=mask;
      }
      ok[0]+=common&1;ok[1]+=common>>1;
    }
    counts.forEach((n,j)=>assert.equal(get("cell"+j).textContent,String(n)));
    assert.equal(get("earlyPairs").textContent,ok[0]+" / 64");
    assert.equal(get("fittedPairs").textContent,ok[1]+" / 64");
    assert(get("mistakes").textContent.includes(" "+(counts[1]+counts[2])+" of 768"));
    assert.equal(get("exampleResult").textContent.includes("still pass"),r<=64);
    if(!r){assert.deepEqual(ok,[29,48]);assert.deepEqual(counts,[14,3,42,325]);}
    if(r===5)assert.deepEqual(ok,[27,48]);
    if(r===15)assert.deepEqual(ok,[23,46]);
  }
  const records=w.leanResults;
  for(const a of groups["[data-axis]"])for(const g of groups["[data-gain]"]){
    a.click();g.click();
    for(const n of [1,8,24]){
      get("recallDelay").value=String(n);get("recallDelay").emit("input");
      const table=get("recallBody").children;
      assert.equal(table.length,4);
      const actual=table.map(tr=>tr.children[3].className==="right");
      const good=a.dataset.axis==="0";
      assert.deepEqual(actual,[true,true,good,good]);
      if (!good)assert.equal(get("taskGain").textContent,"0");
      assert.equal(!!get("dynSignal").attrs.d,good);
    }
  }
  for(const packet of groups["[data-packet]"]){
    packet.click();
    const bit=Number(packet.dataset.packet);
    for(const row of get("registers").children){
      const [before,action,after,sum]=row.children.map(c=>c.textContent.replaceAll("−","-"));
      const [h,c]=before.slice(1,-1).split(", ").map(Number);
      const [p,q]=after.slice(1,-1).split(", ").map(Number);
      assert.equal(p,c+Number(action));assert.equal(q,h-Number(action));
      assert.equal(p+q,h+c);assert.equal(Number(sum),h+c);
      assert.equal(p-q,bit?4:-4);assert(Math.abs(Number(action))<=4);
    }
    for(let r=0;r<=8;r++){
      get("noiseRadius").value=String(r);get("noiseRadius").emit("input");
      const left=get("minusBand").attrs, right=get("plusBand").attrs;
      assert.equal(Number(left.x)+Number(left.width)<Number(right.x),r<6);
      assert.equal(get("marginVerdict").className,r<6?"right":"wrong");
    }
  }
  const total=records.reduce((n,r)=>n+r.theorems.length,0);
  assert(get("proofCount").textContent.includes(total+" checked theorems"));
  for(const row of records){
    get("sourceGroup").value=row.file;get("sourceGroup").emit("change");
    assert.equal(get("sourceTheorem").children.length,row.theorems.length);
    const file=path.join(root,get("sourceDownload").href);
    const lines=read(file).replaceAll("\r","").split("\n");
    const checked=JSON.parse(read(path.join(root,get("checkDownload").href)));
    assert.equal(checked.public_theorems,row.theorems.length);
    for(const r of row.theorems){
      get("sourceTheorem").value=r.name;get("sourceTheorem").emit("change");
      assert.equal(get("sourceBody").textContent,r.code);
      assert.equal(r.code,lines.slice(r.number-1,r.number-1+r.code.split("\n").length).join("\n"));
    }
  }
  for(const link of groups["[data-theorem]"]){
    link.click();assert.equal(get("sourceTheorem").value,link.dataset.theorem);
  }
  console.log("18 memory examples, 18 controller settings, 91 angular thresholds and "+total+" theorem texts against their sources");
}

for(const root of (process.argv.length>2?process.argv.slice(2):["viewer"])){
  console.log(root);
  vision(root); zones(root); compass(root); clocked(root); proofs(root);
}
