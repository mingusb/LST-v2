"use strict";
// A read-only trace from the film. Choosing a patch changes the inspected
// query. It never changes the observation passed to the network.
(() => {
  const by = id => document.getElementById(id);
  const root = by("patchLab");
  const t = window.lstTrace;
  if (!root || !t) return;
  const seq = (n, f) => Array.from({length:n}, (_,i) => f(i));
  const sum = a => a.reduce((v,x) => v+x,0);
  const peak = a => a.reduce((j,x,i) => x>a[j]?i:j,0);
  const last = a => a[a.length-1];
  const fixed = (v,n=4) => (v<0?"−":"")+Math.abs(v).toFixed(n);
  const percent = (x,n=1) => (x*100).toFixed(n)+"%";
  const patchName = i => i>=32 ? "register "+(i-31) : "patch "+(i+1);
  const attr = (el,k,v) => el.setAttribute(k,String(v));
  function element(tag, parent, cls="", label="") {
    const el=document.createElement(tag);
    el.className=cls;
    if (label) el.textContent=label;
    parent.append(el);
    return el;
  }
  function control(parent, label, call) {
    const b=element("button",parent);
    b.type="button";
    b.title=label;
    attr(b,"aria-label",label);
    b.addEventListener("click",call);
    return b;
  }
  function gridMove(buttons,cols,activate) {
    buttons.forEach((b,i)=>{
      b.addEventListener("keydown",ev=>{
        const offsets={ArrowRight:1, ArrowLeft:-1, ArrowUp:-cols, ArrowDown:cols, Home:-i, End:buttons.length-1-i};
        if (!Object.prototype.hasOwnProperty.call(offsets, ev.key)) return;
        ev.preventDefault();
        const j=Math.max(0,Math.min(buttons.length-1,i+offsets[ev.key]));
        buttons.forEach((o,k)=>o.tabIndex=j===k?0:-1);
        if (activate) buttons[j].click();
        buttons[j].focus();
      });
    });
  }
  function draw(el, frame, sx=0,sy=0) {
    const ctx=el.getContext("2d",{alpha:false});
    if (!ctx) return;
    const im=ctx.createImageData(el.width,el.height);
    let offset=0;
    for (let y=0;y<el.height;y++) for (let x=0;x<el.width;x++) {
      const rgb=frame[y+sy][x+sx];
      for (let c=0;c<3;c++) im.data[offset++]=Math.round(rgb[c]*255);
      im.data[offset++]=255;
    }
    ctx.putImageData(im,0,0);
  }
  const mix=(a,b,u)=>"rgb("+a.map((x,i)=>Math.round(x+(b[i]-x)*Math.max(0,Math.min(1,u)))).join(",")+")";
  const dark=[23,36,56],mid=[35,135,139],bright=[149,245,214];
  const prob=u=>u<.5?mix(dark,mid,2*u):mix(mid,bright,2*u-1);
  const signed=u=>mix(dark,u>=0?[255,193,131]:[121,191,255],Math.abs(u));
  const ink=u=>u>.56?"#06151d":"#f4f9ff";
  let q=t.meta.patch, layer=t.meta.block;
  let activeHead=0;
  function choosePatch(i) {q=i; refresh();}
  function chooseLayer(i) {layer=i; refresh();}
  const patchButtons=seq(32,i=>control(by("vlPatches"),
    "Patch "+(i+1)+", row "+(Math.floor(i/8)+1)+", column "+(1+i%8),()=>choosePatch(i)));
  gridMove(patchButtons,8,true);
  const blockButtons=seq(6,i=>{
    const b=control(by("vlBlocks"),"Vision block "+(i+1),()=>chooseLayer(i));
    b.textContent=String(i+1);
    return b;
  });
  gridMove(blockButtons,6,true);
  function select(buttons,ix) {
    buttons.forEach((b,i)=>{
      attr(b,"aria-pressed",i===ix);
      b.tabIndex=i===ix?0:-1;
    });
  }
  const heads=seq(3,j=>{
    const box=element("div",by("vlHeads"));
    const title=element("div",box,"vlTitle");
    element("strong",title,"","Head "+(j+1));
    const mass=element("span",title);
    const grid=element("div",box,"vlCells");
    const reg=element("div",box,"vlCells vlReg");
    const keys=seq(36,i=>{
      const show=()=>inspect(j,i);
      const b=control(i<32?grid:reg,patchName(i),show);
      b.addEventListener("pointerenter",show);
      b.addEventListener("focus",show);
      return b;
    });
    gridMove(keys,8,false);
    return {keys,mass};
  });
  function weights(j) {return t.attn[layer][j][q];}
  function inspect(j,i) {
    activeHead=j;
    const w=weights(j);
    by("vlRead").textContent="Block "+(layer+1)+" · Head "+(j+1)+" · Query "+(q+1)+" → "+patchName(i)+
      "   "+percent(w[i],3)+"   ·   Patches "+percent(sum(w.slice(0,32)))+"   ·   Registers "+percent(sum(w.slice(32)));
    heads.forEach((row,h)=>row.keys.forEach((b,k)=>{
      const on=h===j && k===i;
      b.classList.toggle("current",on);
      b.tabIndex=(h===j?on:k===peak(weights(h)))?0:-1;
    }));
  }
  function drawHeads() {
    const scale=Math.max(...heads.map((_,j)=>Math.max(...weights(j))));
    heads.forEach(({keys,mass},j)=>{
      const w=weights(j);
      mass.textContent=percent(sum(w.slice(32)))+" registers";
      keys.forEach((b,i)=>{
        const label="Head "+(j+1)+" to "+patchName(i)+", "+percent(w[i],3);
        b.style.backgroundColor=prob(Math.sqrt(w[i]/scale));
        attr(b,"aria-label",label);
        b.title=label;
      });
    });
    by("vlKey").replaceChildren(document.createElement("i"),"0 to "+percent(scale)+" · square-root scale");
    inspect(activeHead,peak(weights(activeHead)));
  }
  function strips(id,rows,rangeId,outputId) {
    const idx=Number(by(rangeId).value)-1;
    by(outputId).textContent=String(idx+1);
    const container=by(id);
    const scale=Math.max(.00001,...rows.map(([,v])=>Math.max(...v.map(Math.abs))));
    container.replaceChildren();
    rows.forEach(([name,v,total])=>{
      const row=element("div",container,"vlStrip"+(total?" vlTotal":""));
      element("span",row,"",name);
      const strip=element("div",row);
      attr(strip,"aria-hidden","true");
      v.forEach((val,i)=>{
        const cell=element("i",strip,i===idx?"selected":"");
        cell.style.backgroundColor=signed(val/scale);
        cell.title="Channel "+(i+1)+" · "+fixed(val);
      });
      element("b",row,"",fixed(v[idx]));
    });
    return idx;
  }
  function token() {
    const [colour,location,structure]=t.components.map(m=>m[q]);
    const input=t.tokens[0][q];
    const rows=[["Pixels + bias",colour],["Position",location],["Local structure",structure],
      ["Initial token",input,true]];
    if (layer) rows.push(["Block "+(layer+1)+" in",t.tokens[layer][q],true]);
    rows.push(["Block "+(layer+1)+" out",t.tokens[layer+1][q],!layer]);
    const i=strips("vlStripe",rows,"vlChannel","vlCh");
    by("vlSum").textContent="At channel "+(i+1)+", the three contributions sum to "+fixed(input[i])+
      ". Block "+(layer+1)+" changes this channel from "+fixed(t.tokens[layer][q][i])+" to "+fixed(t.tokens[layer+1][q][i])+".";
    const target=by("vlReduced");
    target.replaceChildren();
    const scale=Math.max(...t.reduced.flat().map(Math.abs));
    t.reduced[q].forEach((v,k)=>{
      const cell=element("div",target,"",fixed(v,3));
      const u=v/scale;
      cell.style.backgroundColor=signed(u);
      cell.style.color=ink(Math.abs(u));
      element("small",cell,"","z"+(q*8+k+1));
    });
  }
  const raw=t.current.map((x,i)=>x+t.delayed[i]);
  function history() {
    const i=strips("vlTemporal",[
      ["Observation",last(t.h_bu)],["Previous output",t.h_src.at(-2)],["Current term",t.current,true],
      ["Delayed term",t.delayed],["Sum",raw,true],["Scaled mix",last(t.h_dest)],
      ["Layer 1 out",last(t.h_in),true],["Layer 2 out",last(t.h_src)]],"vlState","vlSelect");
    by("vlExplain").textContent="Channel "+(i+1)+" uses β = "+fixed(t.beta[i])+" and α = "+fixed(t.alpha[i])+
      ". The two contributions add to "+fixed(raw[i])+". Rescaling the whole vector gives "+fixed(last(t.h_dest)[i])+
      " in this channel. Layer 2 emits "+fixed(last(t.h_src)[i])+" for the next step.";
  }
  function timeTable() {
    t.temporal.forEach((heads,l)=>{
      const pane=element("div",by("vlTime"));
      element("span",pane,"","Layer "+(l+1));
      ["t−3","t−2","t−1","t"].forEach(k=>element("span",pane,"",k));
      heads.forEach((w,j)=>{
        element("span",pane,"","Head "+(j+1));
        w.forEach(v=>{
          const el=element("b",pane,"",percent(v,0));
          el.style.backgroundColor=prob(v);
          el.style.color=ink(v);
          el.title=percent(v,3);
        });
      });
    });
  }
  function refresh() {
    select(patchButtons,q); select(blockButtons,layer);
    by("patchId").textContent="Patch "+(q+1);
    draw(by("patchZoom"),t.frame,(q%8)*8,Math.floor(q/8)*8);
    drawHeads(); token();
  }
  by("vlChannel").addEventListener("input",token);
  by("vlState").addEventListener("input",history);
  function reset() {
    q=t.meta.patch; layer=t.meta.block; activeHead=0;
    by("vlChannel").value=String(peak(t.tokens[0][q].map(Math.abs))+1);
    by("vlState").value=String(peak(t.delayed.map(Math.abs))+1);
    refresh(); history();
  }
  by("patchReset").addEventListener("click",reset);
  draw(by("rawGrid"),t.frame);
  draw(by("rawPrediction"),t.direct);
  timeTable();
  reset();
  root.hidden=false;
  if(location.hash==="#patchLab") root.scrollIntoView();
})();
