"use strict";
(()=>{
 const d=window.decoderStudy;
 const titles={full:"Full image decoder",no_lrt:"Without LST features",
   no_previous:"Without previous HD frame",motion:"LST motion alone",
   hold:"Reuse current frame",resized:"Enlarge LST thumbnail"};
 const box=$("resolutionPlot");
 const append=(parent,tag,content,cls)=>{
   const item=document.createElement(tag);
   if(cls)item.className=cls;
   if(content!==null)item.textContent=content;
   parent.append(item);
   return item;
 };
 function render(){
   const i=+$("resolutionMetric").value;
   const bank=$("resolutionBank").value;
   const all=bank==="all",high=i===3;
   const score=s=>all?s.average[i]:s.families[bank][i];
   const fmt=x=>x.toFixed(i===1?6:5),delta=x=>(x>0?"+":"")+fmt(x);
   const largest=high?1:Math.max(...Object.values(d.experiments).map(score))*1.02;
   const base=score(d.experiments.full);
   const pct=x=>100*x/largest+"%";
   box.replaceChildren();
   let header=append(box,"div",null,"dRow dHeader");
   for(const item of ["Inputs",high?"Higher is better":"Lower is better","Score","Change from full"]){
     append(header,"span",item);
   }
   for(const [name,series] of Object.entries(d.experiments)){
     const value=score(series),offset=value-base;
     const row=append(box,"div",null,"dRow "+(name==="full"?"dMain":name in d.source?"dAlt":"dRef"));
     row.dataset.run=name;
     append(row,"span",titles[name]);
     const track=append(row,"div",null,"dTrack");
     track.setAttribute("aria-hidden","true");
     append(track,"span",null,"dBar").style.width=pct(value);
     append(track,"i",null,"dPoint").style.left=pct(base);
     append(row,"b",fmt(value));
     append(row,"span",name==="full"?"Reference":delta(offset),"dDiff");
   }
   $("resolutionNote").textContent=(all?d.targets:d.targets/4)+" forecast frames. The vertical tick marks the full decoder.";
   const sentences=[];
   for(const name of ["no_lrt","no_previous"]){
     const series=d.experiments[name];
     if(!series)continue;
     const a=score(series)-base;
     let line=(name==="no_lrt"?"Removing the LST inputs":"Removing the previous HD frame")+
         (a>0?" raised":a<0?" lowered":" left unchanged")+" the score"+(a===0?"":" by "+fmt(Math.abs(a)))+".";
     if(all){
       const lo=series.lower[i],hi=series.upper[i];
       line+=" The 95% interval for the change was "+delta(lo)+" to "+delta(hi)+
            (lo<=0&&hi>=0?", which includes zero.":".");
     }
     sentences.push(line);
   }
   $("resolutionFinding").textContent=sentences.join(" ");
   $("resolutionMethod").textContent="The "+d.windows+" four-frame windows come from "+d.flights+
    " distinct flights. We resampled whole flights "+d.draws.toLocaleString("en-US")+
    " times within their families, keeping repeated windows together. The overall comparison weights all four flight families equally. The intervals describe flight sampling at fixed weights. Family-specific values are descriptive.";
 }
 $("resolutionBank").onchange=$("resolutionMetric").onchange=render;
 render();
})();
