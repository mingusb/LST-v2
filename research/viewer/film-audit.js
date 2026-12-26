"use strict";
window.filmAudit={};
const filmMonitor=(()=>{
 const chart=$("livePlot"),display=x=>x==null?"—":x===0?"0":Math.abs(x)<1e-4||Math.abs(x)>1e5?x.toExponential(5):String(+x.toPrecision(8));
 let log=null,curve=null,hover=null;
 function reset(){
   log=null;curve=null;hover=null;
   $("livePanel").hidden=true;
   $("livePanel").removeAttribute("data-flight");
 }
 function text(t){
   if(!curve)return "";
   const target=t+1,name=hover==null?"Target ":"Inspect target ";
   if(target<log.start)return "The first measurement needs eight observed states. It predicts target 8.";
   const i=target-log.start,raw=curve.deploy[i];
   return name+target+"   ·   Deployed "+display(raw)+"   ·   Post-burn "+display(curve.burn[i])+
     "   ·   Shift "+display((raw-curve.reference)/curve.unit)+" scales";
 }
 function draw(){
   if(!log||!run||!curve)return;
   const target=which+1,k=target-log.start,i=hover??which;
   const y=curve.deploy[k],b=curve.burn[k],x=curve.reference;
   put("liveRef",display(x));put("liveBurn",display(b));put("liveNow",display(y));
   put("liveDeviation",display(y==null?null:(y-x)/curve.unit));
   put("liveHover",text(i));
   plot(chart,{...curve.options,tick:i});
 }
 function prepare(){
   if(!log||!run)return;
   const index=+choice("liveMetric"),scaled=choice("liveUnit")==="scale";
   const reference=log.reference[index],unit=log.scale[index];
   const burn=log.burn.map(x=>x[index]),deploy=log.deploy?log.deploy.map(x=>x[index]):burn;
   const delta=deploy.map(v=>Math.abs(v-reference)/unit);
   const peak=delta.indexOf(Math.max(...delta)),at=log.start+peak;
   const same=burn.every((v,i)=>v===deploy[i]);
   const scale=v=>scaled?(v-reference)/unit:v,values=a=>Array(log.start-1).fill(null).concat(a.map(scale));
   const target=scale(reference),left=values(burn),right=values(deploy);
   const bounds=[...left.slice(log.start-1),...right.slice(log.start-1),target];
   const lo=Math.min(...bounds),hi=Math.max(...bounds);
   const gap=Math.max(.11*(hi-lo),scaled?.001:unit*.001);
   const marks=run.crossing?[{t:run.crossing-1,color:C.cyan}]:[];
   const series=[{data:Array(run.count).fill(target),color:C.cyan,width:2,dash:[6,4]}];
   if(!same)series.push({data:left,color:C.blue,width:1.65});
   series.push({data:right,color:C.gold,width:1.7});
   setVisible("burnKey",!same);
   curve={deploy,burn,reference,unit,options:{series,start:log.start-1,end:run.count-1,marks,low:lo-gap,high:hi+gap}};
   $("livePeak").disabled=delta[peak]===0;
   $("livePeak").onclick=()=>seek(at-1);
   put("livePeak",delta[peak]===0?"No recorded departure":"Largest departure · "+at);
   put("liveExplain","The reference is one fixed calibration observation after burn-in. The two checkpoints replay the same detector stream. "+
    (same?"Their traces coincide for this measurement. ":"Their traces differ for this measurement. ")+
    "Counts cover targets "+log.start+"–"+log.stop+". The vertical line marks the simulated crossing. "+
    (index===42?"Surprise uses the withheld thumbnail after the forecast. ":"")+
    "The "+log.device.toUpperCase()+" replay differs from the original saved forecasts by at most "+display(log.output_max)+" in network output units.");
   draw();
 }
 async function init(id,ticket){
   if(!window.filmAudit[id])await scriptData("data/films/"+id+".maintenance.js");
   if(ticket!==token)return;
   const d=window.filmAudit[id];
   if(!run||run.weights!==d.weights||d.start!==8||run.count!==d.stop||d.burn.length!==d.stop-d.start+1||
       d.variant!==run.model||d.seed!==run.seed||d.metrics.length!==50||!d.scale.every(v=>v>0))
      throw new Error("Mismatched measurement series for "+id);
   log=d;
   const picked=choice("liveMetric");
   fillSelect("liveMetric",d.metrics.map((m,i)=>[i,m]),picked||"23");
   for(const [el,v] of [["samePoint",d.exact],["nearPoint",d.tight],["pairPoint",d.paired]])put(el,v+" / 50");
   $("liveCSV").href=movieRoot+id+"/maintenance.csv";
   $("livePanel").hidden=false;
   $("livePanel").dataset.flight=id;
   prepare();
 }
 $("liveMetric").onchange=prepare;$("liveUnit").onchange=prepare;
 track(chart,t=>seek(t));
 chart.addEventListener("pointermove",e=>{if(chart.pick&&e.pointerType==="mouse"){hover=chart.pick(e.clientX);draw()}});
 chart.addEventListener("pointerleave",()=>{hover=null;draw()});
 onResize(draw);
 return {init,draw,reset};
})();
