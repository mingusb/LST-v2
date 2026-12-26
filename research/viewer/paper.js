"use strict";
(()=>{
 const links=Array.from(document.querySelectorAll(".contents a"));
 const chapters=links.map(a=>document.querySelector(a.hash));
 const bar=document.querySelector("#reading");
 let requested=false,active=-1;
 function render(){
  requested=false;
  const top=Math.max(0,window.scrollY),end=document.documentElement.scrollHeight-innerHeight;
  const position=chapters.findLastIndex(chapter=>chapter.getBoundingClientRect().top<innerHeight*.32);
  const ix=top>=end-5?links.length-1:Math.max(0,position);
  if(active!==ix){
   if(active>=0)links[active].removeAttribute("aria-current");
   links[ix].setAttribute("aria-current","location");
   const scroller=links[ix].parentElement;
   if(scroller.scrollHeight>scroller.clientHeight){
    const dy=links[ix].getBoundingClientRect().top-scroller.getBoundingClientRect().top;
    if(dy<0||dy>scroller.clientHeight-32)scroller.scrollTop+=dy-56;
   }
   active=ix;
  }
  bar.style.transform="scaleX("+Math.min(1,top/Math.max(1,end))+")";
 }
 function update(){if(!requested){requested=true;requestAnimationFrame(render)}}
 addEventListener("scroll",update,{passive:true});
 addEventListener("resize",update);
 addEventListener("load",update);
 render();
})();
