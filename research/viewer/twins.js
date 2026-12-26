"use strict";
(()=>{
 const designs=window.twinResults;
 if(!designs?.length)return;
 const labels={control:"Control + history",history:"History alone",command:"Control + original",
    original:"Original trained head",burn_command:"Control + post-burn",after_burn:"Post-burn head"};
 const options=["Before the fix · −1","Fix received · 0","1 step later","3 steps later","6 steps later","9 steps later"];
 const degree=x=>x.toFixed(1)+"°";
 const signed=x=>(x>0?"+":"")+degree(x).replace("-","−");
 const count=v=>v.toLocaleString("en-US");
 const TAU=Math.PI*2;
 let data,pick="control",moment=0;
 function bearings(){
   if(!data)return;
   const record=data.records[+$("pairSeed").value],id=+$("pairRange").value-1;
   const target=data.truth[id][moment];
   const prediction=record.methods[pick].angles[id][moment];
   const canvas=$("pairCompass"),{ctx:c,w,h}=setupCanvas(canvas);
   c.save();c.translate(w/2,h/2);c.textAlign="center";c.textBaseline="middle";
   const r=Math.min(w,h)/2-26, tau=TAU;
   const point=(az,d)=>[d*Math.cos(az),-d*Math.sin(az)];
   function segment(a,b,color,width=1){
     c.lineWidth=width;c.strokeStyle=color;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
   }
   function ring(p,size,color,fill=false,lw=1){
     c.lineWidth=lw;c.beginPath();c.arc(...p,size,0,tau);
     if(fill){c.fillStyle=color;c.fill()}else{c.strokeStyle=color;c.stroke()}
   }
   ring([0,0],r,"#40546b");ring([0,0],r*.65,"#2a3a50");
   for(let i=0;i<72;i++){
     const a=tau*i/72;
     segment(point(a,r*(i%6 ? .96:.91)),point(a,r),i%6?"#344358":"#8094af");
     if(!(i%18)){
       c.fillStyle=C.muted;c.font="11px Consolas, monospace";
       c.fillText(["0°","90°","180°","−90°"][i/18],...point(a,r+16));
     }
   }
   const cols=[C.cyan,C.gold];
   c.setLineDash([3,4]);
   segment(point(target[0],r*.99),point(target[1],r*.99),"#a1b6c8");
   c.setLineDash([]);
   for(let j=0;j<2;j++){
      const q=prediction[j],a=target[j],color=cols[j];
      const offset=Math.atan2(Math.sin(q-a),Math.cos(q-a));
      const end=point(q,r*(j ? .73:.82)),goal=point(a,.965*r);
      ring(goal,5,"#0c1825",true);ring(goal,5,color,false,1.9);
      c.strokeStyle=color;c.lineWidth=3;c.globalAlpha=.55;c.beginPath();
      c.arc(0,0,r*(j ? .56:.62),-a,-a-offset,offset>0);c.stroke();c.globalAlpha=1;
      segment(point(q,.16*r),end,color,2.5);
      ring(end,4.5,color,true);
   }
   ring([0,0],.168*r,"#070b11",true);
   ring([0,0],.17*r,"#b88755",false,1.5);
   c.restore();
   const errors=prediction.map((p,j)=>degree(Math.abs(Math.atan2(Math.sin(p-target[j]),Math.cos(p-target[j])))*360/TAU));
   const desc=labels[pick]+" · Frame "+(1+data.frames[id][moment])+"\nBearing error  A "+errors[0]+"   B "+errors[1];
   $("pairDegrees").style.whiteSpace="pre-line";
   text("pairDegrees",desc);
   canvas.setAttribute("aria-label","Orbit bearings for pair "+(id+1)+". "+desc);
   text("pairLabel","Pair "+(id+1)+" of "+data.truth.length);
   $("pairPrev").disabled=id===0;
   $("pairNext").disabled=id===data.truth.length-1;
 }
 function selectHead(key){
    pick=key;
    for(const btn of $("pairBars").children)btn.setAttribute("aria-pressed",String(btn.dataset.arm===key));
    const comp=key==="control"?"history":key;
    const diff=data.methods[comp].delta[moment];
    text("pairEstimate","Control + history minus "+labels[comp].toLowerCase()+" gives "+signed(diff.difference)+
        " in mean bearing error. The 95% paired interval runs from "+signed(diff.low)+" to "+signed(diff.high)+
        ". Negative values favor control + history.");
    bearings();
 }
 function render(){
    moment=+$("pairMoment").value;
    text("pairTitle",options[moment]+" · mean error");
    const n=data.records.length;
    text("pairCoverage","64 pairs · "+n+" of "+data.seeds.length+" seeds · "+data.tight+"/50 steady across "+
          count(n*5120)+" windows");
    const bars=$("pairBars");
    bars.replaceChildren();
    for(const [k,title] of Object.entries(labels)){
       const button=document.createElement("button");
       const label=document.createElement("span"),bar=document.createElement("i"),value=document.createElement("strong");
       const area=document.createElement("b"),score=data.methods[k].error[moment];
       label.textContent=title;area.style.width=Math.min(score,100)+"%";
       value.textContent=degree(score);
       bar.append(area);button.append(label,bar,value);button.dataset.arm=k;
       button.onclick=()=>selectHead(k);
       bars.append(button);
    }
    text("pairChecks","The original trained head agrees with the GPU benchmark to within "+
       Math.max(...data.records.map(r=>r.gap)).toPrecision(3)+"° across all individual estimates. All "+
       count(n*5120*50)+" criticality readings match for the post-burn and history readouts under the same controller.");
    selectHead(pick);
 }
 function load(){
    data=designs[+$("pairDesign").value];
    fillSelect("pairSeed",data.records.map((r,i)=>[i,r.seed]),"0");
    render();
 }
 $("memory").hidden=false;
 fillSelect("pairDesign",designs.map((d,i)=>[i,d.name.replaceAll("_"," ")]),"0");
 fillSelect("pairMoment",options.map((o,i)=>[i,o]),"0");
 $("pairDesign").onchange=load;
 $("pairMoment").onchange=render;
 $("pairSeed").onchange=$("pairRange").oninput=bearings;
 $("pairPrev").onclick=()=>{$("pairRange").stepDown();bearings()};
 $("pairNext").onclick=()=>{$("pairRange").stepUp();bearings()};
 function witness(head){
   const x=window.recallMargins?.example;
   if(!x||!["burn_command","control"].includes(head))return;
   const design=designs.findIndex(d=>d.name==="path_moments");
   if(design<0)return;
   const seed=designs[design].records.findIndex(r=>String(r.seed)===x.seed);
   const step=designs[design].offsets.indexOf(x.offset);
   if(seed<0||step<0)return;
   $("pairDesign").value=String(design);
   $("pairRange").value=String(x.pair);
   $("pairMoment").value=String(step);
   pick=head;
   load();
   $("pairSeed").value=String(seed);
   bearings();
 }
 $("pairEarly").onclick=()=>witness("burn_command");
 $("pairFitted").onclick=()=>witness("control");
 load();
 const requested=new URLSearchParams(location.search).get("readout");
 if(requested){
   witness(requested);
   if(location.hash==="#memory")$("memory").scrollIntoView();
 }
 onResize(bearings);
})();
