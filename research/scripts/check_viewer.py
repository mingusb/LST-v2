"""Headless checks of local viewer pages in a fresh isolated browser profile."""

import argparse
from io import BytesIO
from PIL import Image
from pathlib import Path
import shutil
from playwright.sync_api import sync_playwright


def check(page,name):
    if name=="lorenz":
        page.locator("#vDiff").filter(has_text=".").wait_for(timeout=30000)
        assert abs(float(page.locator("#gap").inner_text()))>0
        page.locator("#maps").screenshot(path="experiments/previews/lorenz_maps.png")
        page.select_option("#site","63")
        page.select_option("#sample","4")
        page.select_option("#modelB","flow")
        page.get_by_role("button",name="All 6,000").click()
        page.locator("#load").wait_for(state="hidden")
        page.locator("#showErr").check()
        page.locator("#time").focus()
        page.keyboard.press("End")
        assert "6,000" in page.locator("#step").inner_text()
        page.get_by_role("button",name="Play").click()
        page.get_by_role("button",name="Pause").click()
        page.select_option("#seed","303")
        page.locator("#load").wait_for(state="hidden")
        assert "Quadratic field" in page.locator("#nameB").inner_text()
        print("Trace and map controls OK",page.locator("#gap").inner_text())
    elif name=="paper":
        refs=page.locator("ol.sources li").count()
        assert refs==19
        assert page.locator("a#paperPdf").get_attribute("href").lower().endswith(".pdf")
        assert page.locator(".paperSection").count()==page.locator(".contents a").count()
        assert page.evaluate("""()=>{
            const ids=[...document.querySelectorAll("[id]")].map(e=>e.id);
            return ids.length===new Set(ids).size&&
              [...document.querySelectorAll('a[href^="#"]')].every(a=>document.querySelector(a.hash)) &&
              new Set([...document.querySelectorAll('.cite')].map(a=>a.hash)).size===
                  document.querySelectorAll('ol.sources li').length;
        }""")
        page.locator(".paperStill").click()
        assert page.locator("#patchLab").is_visible()
        assert page.locator("#vlPatches button").count()==32
        assert page.locator("#vlBlocks button").count()==6
        for j in range(6):
            page.locator("#vlBlocks button").nth(j).click()
            assert "Block "+str(j+1) in page.locator("#vlRead").inner_text()
        page.locator("#vlPatches button").first.click()
        page.keyboard.press("ArrowDown")
        assert page.locator("#patchId").inner_text()=="Patch 9"
        page.locator("#patchReset").click()
        assert page.locator("#patchId").inner_text()=="Patch 11"
        page.locator("#vlDelay summary").click()
        assert "1.8387" in page.locator("#vlExplain").inner_text()
        page.locator("#patchLab").screenshot(path="experiments/previews/paper_patch.png")
        assert page.locator(".paperTable tbody tr").count()==3
        page.locator(".cite").first.click()
        assert page.url.endswith("#ref-1")
        page.get_by_role("link",name="Back to top").click()
        page.wait_for_function("window.scrollY<3")
    elif name=="proofs":
        page.locator("[data-axis='1']").click()
        assert page.locator("#recallBody .wrong").count()==2
        page.locator("[data-axis='0']").click()
        page.locator("[data-gain='0.5']").click()
        assert page.locator("#recallBody .right").count()==4
        assert page.locator("#largestGain").inner_text()!="1"
        page.locator("[data-theorem='LiquidState.seven_observations']").click()
        assert page.locator("#sourceBody").inner_text().startswith("theorem seven_observations")
        assert page.locator("#sourceGroup option").count()==12
        page.locator("#sourceGroup").select_option("StateRank")
        assert page.locator("#sourceBody").inner_text().startswith("theorem vc_exact")
        page.locator("#recall .proofLab").screenshot(path="experiments/previews/proof_example.png")
        assert page.locator("#clockedGrid i").count()==96
        assert page.locator("#clockedRows tr").count()==50
        page.locator("#writePlus").click()
        assert page.locator("#clockedPair").inner_text()=="Seen pair"
        page.locator("#cueMinus").click()
        assert page.locator("#clockedPair").inner_text()=="Unseen pair"
        page.locator("#directGain").press("End")
        assert page.locator("#tapFinal").inner_text()=="4.2579×"
        page.locator("#directGain").press("ArrowLeft")
        assert page.locator("#tapFinal").inner_text()=="1.0000×"
        page.locator("#clockedReset").click()
        page.locator("#clocked").screenshot(path="experiments/previews/coded_memory.png")
    elif name=="controllers":
        page.locator("body[data-controller]").wait_for(timeout=45000)
        assert page.locator("#grid button").count()==50
        assert page.locator("#zoneBest").inner_text()=="30 / 50"
        page.locator("#zones [data-set='both']").click()
        assert page.locator("#zoneRows tr").count()==26
        page.locator("#zoneGroup").select_option("camera")
        assert page.locator("#zoneBest").inner_text()=="38 / 50"
        page.locator("#zones [data-set='all']").click()
        page.locator("#zoneFind").fill("43")
        assert page.locator("#zoneRows tr").count()==1
        assert page.locator("#zoneName").inner_text().startswith("43 ")
        page.locator("#zoneFind").fill("")
        page.locator("#confirmation").wait_for(state="visible")
        page.locator("#memory").wait_for(state="visible")
        for d in range(page.locator("#pairDesign option").count()):
            page.select_option("#pairDesign",str(d))
            for moment in range(6):
                page.select_option("#pairMoment",str(moment))
                i=moment%page.locator("#pairSeed option").count()
                page.select_option("#pairSeed",str(i))
                page.locator("#pairBars button").nth(moment).click()
                page.locator("#pairRange").focus()
                page.keyboard.press("End" if moment%2 else "Home")
                assert page.evaluate("""([d,j])=>{
                   const q=twinResults[d];
                   const pos=+document.querySelector("#pairRange").value-1;
                   const button=document.querySelector("#pairBars [aria-pressed=true]");
                   const label=document.querySelector("#pairDegrees").textContent;
                   return pos===(j%2?63:0) && label.includes("Frame "+(q.frames[pos][j]+1))
                     && button.lastElementChild.textContent===q.methods[button.dataset.arm].error[j].toFixed(1)+"°";
                }""",[d,moment])
        page.select_option("#pairDesign","0")
        page.select_option("#pairMoment","0")
        page.locator("#pairBars button").first.click()
        page.locator("#pairRange").focus()
        page.keyboard.press("Home")
        page.locator("#pairNext").click()
        assert page.locator("#pairRange").input_value()=="2"
        page.locator("#memory").screenshot(path="experiments/previews/paired_memory.png")
        assert page.locator("#holdGrid button").count()==50
        assert page.locator("#holdScene option").count()==6
        for idx in range(page.locator("#holdDesign option").count()):
            page.select_option("#holdDesign",str(idx))
            for sid in range(page.locator("#holdSeed option").count()):
                page.select_option("#holdSeed",str(sid))
                for k in [0,2,5]:
                    page.select_option("#holdScene",str(k))
                    page.locator("#holdGrid button").nth(42).click()
                    assert page.evaluate("""([d,s,j])=>{
                      const a=[window.confirmation,...(window.replications||[])][d].records[s];
                      return a.controlled.names[42]===document.querySelector("#holdName").textContent
                        && document.querySelectorAll("#holdComparisons>div").length===1+Number(!!a.history)+Number(!!a.original)
                        && document.querySelector("#holdTable tr:first-child").children.length===7
                        && document.querySelector("#holdTable tbody tr").cells[1].textContent===a.controlled.cohorts[j].tight+" / 50"
                        && document.querySelector("#holdScore").textContent===a.controlled.tight+" / 50"
                        && document.querySelector("#holdPairs").textContent===a.controlled.paired.toLocaleString("en-US")+" equal"
                    }""",[idx,sid,k])
        assert page.locator("#designCards>button").count()==page.locator("#holdDesign option").count()
        page.locator("#designCards>button").last.click()
        assert page.locator("#holdDesign").input_value()==str(page.locator("#designCards>button").count()-1)
        page.locator("#confirmation").screenshot(path="experiments/previews/held_results.png")
        if page.evaluate("!!window.freshCamera"):
            assert page.locator("#reserve").is_visible()
            assert page.locator("#reserveStrip i").count()==80
            for index in range(page.locator("#reserveTable button").count()):
                page.locator("#reserveTable button").nth(index).click()
                page.locator("#reserveFlight").focus()
                page.keyboard.press("End")
                page.locator("#reserveTick").focus()
                page.keyboard.press("End")
                page.locator('#cameraTile[data-displayed="96-47"]').wait_for()
                if page.url.startswith("http"):
                    # Local file pages can display a crop but cannot read its pixels.
                    raw=page.locator("#cameraTile").evaluate("""canvas=>Array.from(
                      canvas.getContext('2d').getImageData(0,0,64,32).data)""")
                    with Image.open("viewer/data/controllers/fresh_5.png") as image:
                        expected=image.crop((39*64,15*32,40*64,16*32)).convert("RGBA")
                        assert bytes(raw)==expected.tobytes()
                assert page.evaluate("""index=>{
                  const result=window.freshCamera.results[index];
                  const a=result.original.trajectory[95][39],b=result.reserve.trajectory[95][39];
                  const line=document.querySelector("#reserveReading").textContent;
                  return line.includes("target 47")&&line.includes(a)&&line.includes(b);
                }""",index)
                if page.locator("#reserveJump").is_enabled():
                    page.locator("#reserveJump").click()
                    assert "retry moved" in page.locator("#reserveReading").inner_text()
                    field=page.locator("#reserveFlight").input_value()+"-"+page.locator("#reserveTick").input_value()
                    page.locator(f'#cameraTile[data-displayed="{field}"]').wait_for()
            page.locator("#reserve").screenshot(path="experiments/previews/fresh_cameras.png")
        page.select_option("#holdDesign","0")
        page.select_option("#holdScene","0")
        assert page.locator("#qualifiedState").inner_text()=="Passed"
        if not page.locator("#resilient").is_disabled():
            page.locator("#resilient").click()
            page.locator("body[data-controller]").wait_for(timeout=45000)
            assert page.locator("#durability").get_attribute("data-result")=="passed"
            assert page.locator("#qualifiedState").inner_text()=="Passed"
            assert page.evaluate("trial.recovery.worst<=1&&trial.recovery.completed")
            assert page.evaluate("!group.trials.some(i=>i.passes&&i.recovery.pass&&i.tight>trial.tight)")
        page.locator("#most").click()
        page.locator("body[data-controller]").wait_for(timeout=45000)
        page.locator("#grid button").nth(42).click()
        assert page.locator("#metric").input_value()=="42"
        page.select_option("#unit","scale")
        page.select_option("#condition","3")
        page.locator("#traceTime").focus()
        page.keyboard.press("End")
        assert page.locator("#traceFrame").inner_text()=="21"
        page.locator("#peak").click()
        assert float(page.locator("#error").inner_text())>0
        page.select_option("#task","2")
        assert page.locator("#costs tbody tr").count()>=3
        for option in page.locator("#trial option").all():
            key=option.get_attribute("value")
            page.select_option("#trial",key)
            page.locator(f'body[data-controller="{key}"]').wait_for(timeout=45000)
            if page.evaluate("trial.recovery.worst>1"):
                assert page.locator("#durability").get_attribute("data-result")=="warning"
                assert page.locator('#durability a').is_visible()
            page.locator("#peak").click()
        page.locator("#qualified").click()
        page.locator("body[data-controller]").wait_for(timeout=45000)
        if page.locator("#stress").is_visible():
            page.select_option("#switch","1")
            assert "flights" in page.locator("#recovery").inner_text()
        for item in page.locator("#base option").all():
            page.select_option("#base",item.get_attribute("value"))
            page.locator("body[data-controller]").wait_for(timeout=45000)
            assert float(page.locator("#jerkGap").inner_text())>0
            assert page.locator("#qualifiedState").inner_text()=="Passed"
        page.select_option("#base","0")
        page.locator("body[data-controller]").wait_for(timeout=45000)
        page.locator("#feasibility summary").click()
        page.locator('button[data-m="30"]').click()
        assert page.locator("#metric").input_value()=="29"
        print("Paired controls",page.locator("#total").inner_text(),page.locator("#equal").inner_text())
        page.evaluate("window.scrollTo(0,0)")
    elif name=="index":
        page.locator("body[data-ready]").wait_for(timeout=60000)
        page.locator("#inputCam[data-loaded]").wait_for(timeout=60000)
        assert page.locator("#lens").get_attribute("data-frame")=="1"
        w,h=page.locator("#movie").evaluate("v=>[v.videoWidth,v.videoHeight]")
        assert w==2*h
        assert page.locator("#gallery .filmCard").count()>=4
        first=page.locator("#flight").input_value()
        page.locator("#livePanel[data-flight='"+first+"']").wait_for(timeout=60000)
        assert page.locator("#liveMetric option").count()==50
        assert page.locator("#liveNow").inner_text()=="—"
        def preview(last=False):
            slider=page.locator("#time")
            slider.scroll_into_view_if_needed()
            extent=slider.bounding_box()
            n=int(slider.get_attribute("max"))
            where=extent["width"]-2 if last else extent["width"]/2
            target=n if last else (n+2)//2
            page.mouse.move(extent["x"]+where,extent["y"]+8)
            page.locator(f"#seekCard[data-preview='{target}']").wait_for(timeout=20000)
            assert page.locator("#seekTarget").inner_text()=="Frame "+str(target)
            if not last:
                page.locator("#console").screenshot(path="experiments/previews/frame_preview.png")
            else:
                assert page.locator("#seekLocation").inner_text()=="Inside"
            page.mouse.move(5,5)
            page.locator("#seekCard").wait_for(state="hidden")
        preview()
        assert page.locator("#lens").get_attribute("data-frame")=="1"
        preview(True)
        page.locator("#wide").click()
        assert page.locator(".flightGrid.wide").count()==1
        page.locator("#wide").click()
        page.locator("#gallery").screenshot(path="experiments/previews/gallery.png")
        page.locator(".watch").first.click()
        page.locator("#theater[open]").wait_for()
        page.wait_for_function("document.getElementById('reel').readyState>=2")
        page.keyboard.press("Escape")
        page.locator("#theater").wait_for(state="hidden")
        page.locator("#watchAll").click()
        page.locator("#queue").wait_for()
        tracks=page.locator("#reelTrack button")
        assert tracks.count()==page.locator(".watch").count()
        assert page.locator("#priorFilm").is_disabled()
        page.wait_for_function("document.getElementById('reel').readyState>=2")
        page.locator("#reel").evaluate("v=>{v.currentTime=v.duration-.2;return v.play()}")
        page.locator("#reelTrack button:nth-child(2)[aria-current=true]").wait_for(timeout=45000)
        page.wait_for_function("document.getElementById('reel').readyState>=2")
        page.locator("#reel").evaluate("v=>v.pause()")
        page.locator("#theater").screenshot(path="experiments/previews/playlist.png")
        page.locator("#priorFilm").click()
        assert tracks.nth(0).get_attribute("aria-current")=="true"
        tracks.last.click()
        assert page.locator("#nextFilm").is_disabled()
        page.locator("#dismiss").click()
        page.locator("#theater").wait_for(state="hidden")
        assert not page.locator("#reel").get_attribute("src")
        print("Playlist auto-advance and selection OK",tracks.count(),flush=True)
        page.locator('a[href="#shadow"]').click()
        page.locator("#shadowLens[data-frame]").wait_for(timeout=90000)
        pair=page.evaluate("window.shadowPair")
        assert pair["errors"]>=0 and pair["maxError"]<=.05
        assert page.locator("#paired").evaluate("v=>v.videoWidth===v.videoHeight")
        original=int(page.locator("#shadowLens").get_attribute("data-frame"))
        def signature():
            # File URLs can draw video but Chrome blocks canvas pixel access.
            png=page.locator("#skyScreen").screenshot(
                style="#shadowLine,#skyLabel,#diskLabel,#skyLoad {visibility:hidden!important}")
            with Image.open(BytesIO(png)) as pic:
                w,h=pic.size
                return [pic.crop((left+5,6,right-5,h-6)).tobytes()
                        for left,right in ((0,w//2),(w//2,w))]
        mix=signature()
        page.locator("#voidOnly").click()
        sky=signature()
        page.locator("#gasOnly").click()
        disk=signature()
        assert sky[0]==mix[0] and disk[1]==mix[1] and sky[0]!=disk[0] and sky[1]!=disk[1]
        page.locator("#halfGas").click()
        assert mix==signature()
        page.locator("#outline").click()
        assert mix!=signature()
        assert page.locator("#shadowLens").get_attribute("data-frame")==str(original)
        page.locator("#shadow").screenshot(path="experiments/previews/radial.png")
        page.locator("#crossShadow").click()
        position=pair["first_frame_inside"]
        page.locator(f"#shadowLens[data-frame='{position}']").wait_for(timeout=45000)
        assert page.locator("#skyZone").inner_text()=="Inside"
        page.locator("#stepSkyBack").click()
        page.locator(f"#shadowLens[data-frame='{position-1}']").wait_for(timeout=45000)
        assert page.locator("#skyZone").inner_text()=="Outside"
        page.locator("#stepSkyNext").click()
        page.locator(f"#shadowLens[data-frame='{position}']").wait_for(timeout=45000)
        page.locator("#skyTime").focus()
        page.keyboard.press("End")
        page.locator(f"#shadowLens[data-frame='{pair['frames']-1}']").wait_for(timeout=45000)
        assert page.locator("#stepSkyNext").is_disabled()
        page.locator("#playShadow").click()
        page.wait_for_function("document.querySelector('#paired').currentTime < 5 && +document.querySelector('#shadowLens').dataset.frame>0 && +document.querySelector('#shadowLens').dataset.frame<100")
        page.locator("#playShadow").click()
        assert page.locator("#paired").evaluate("v=>v.paused")
        page.locator("#rayCheck summary").click()
        assert "rays" in page.locator("#rayCount").inner_text()
        print("Paired optics, circle, next, previous, horizon, restart passed",position,flush=True)
        page.get_by_role("button",name="Next frame").click()
        page.locator("#lens[data-frame='2']").wait_for(timeout=20000)
        page.select_option("#layout","pair")
        assert int(page.locator("#screen").get_attribute("width"))==w
        page.select_option("#left","pose")
        page.get_by_role("button",name="Swap sources").click()
        assert page.locator("#right").input_value()=="pose"
        page.select_option("#layout","error")
        page.get_by_role("button",name="Jump to crossing").click()
        page.locator("#zone").filter(has_text="Inside").wait_for(timeout=30000)
        page.select_option("#liveMetric","42")
        page.select_option("#liveUnit","scale")
        assert page.locator("#liveNow").inner_text()!="—"
        page.locator("#livePanel").screenshot(path="experiments/previews/film_audit.png")
        page.locator("#livePeak").click()
        page.locator("#lens[data-frame='"+page.locator("#livePeak").inner_text().split()[-1]+"']").wait_for(timeout=30000)
        page.select_option("#layout","wipe")
        page.select_option("#left","native")
        page.select_option("#right","actual")
        page.get_by_role("button",name="Play",exact=True).click()
        page.get_by_role("button",name="Pause",exact=True).wait_for()
        page.wait_for_function("document.querySelector('video').currentTime > 0")
        page.locator("#play").click()
        def limits():
            end=page.locator("#time").get_attribute("max")
            page.locator("#time").focus()
            page.keyboard.press("End")
            page.locator("#lens[data-frame='"+end+"']").wait_for(timeout=30000)
            assert page.locator("#next").is_disabled()
            for btn in ("realCross","estCross"):
                if page.locator("#"+btn).is_disabled():
                    continue
                position=page.locator("#"+btn).inner_text().split()[-1]
                page.locator("#"+btn).click()
                page.locator("#lens[data-frame='"+position+"']").wait_for(timeout=30000)
            page.evaluate("window.scrollTo(0,0)")
        limits()
        for option in page.locator("#flight option").all():
            key=option.get_attribute("value")
            if key==page.locator("#flight").input_value():continue
            page.select_option("#flight",key)
            page.locator(f"body[data-ready='{key}']").wait_for(timeout=60000)
            page.locator(f"#inputCam[data-loaded='{key}']").wait_for(timeout=60000)
            page.locator(f"#livePanel[data-flight='{key}']").wait_for(timeout=60000)
            assert page.locator("#liveMetric").input_value()=="42"
            preview(True)
            page.get_by_role("button",name="Jump to crossing").click()
            page.locator("#zone").filter(has_text="Inside").wait_for(timeout=30000)
            limits()
            if key=="burn":
                page.locator("#toBurn").click()
                page.locator("#lens[data-frame='240']").wait_for(timeout=20000)
                assert "Impulse applied" in page.locator("#callout").inner_text()
                assert "Camera dropout" in page.locator("#packetState").inner_text()
                page.locator("#packet").focus()
                page.keyboard.press("Home")
                page.locator("#lens[data-frame='1']").wait_for(timeout=20000)
                assert "Tracker fix" in page.locator("#packetState").inner_text()
                page.locator("#command").screenshot(path="experiments/previews/command.png")
            print("Film",key,page.locator("#timing").inner_text())
        page.evaluate("window.scrollTo(0,0)")
        page.select_option("#flight",first)
        page.locator(f"body[data-ready='{first}']").wait_for(timeout=60000)
        page.select_option("#layout","wipe")
        page.select_option("#left","pose")
        page.select_option("#right","native")
        page.locator("#wipe").evaluate("(e)=>{e.value=731;e.dispatchEvent(new Event('input'))}")
        page.locator("#realCross").click()
        target=page.locator("#realCross").inner_text().split()[-1]
        page.locator("#lens[data-frame='"+target+"']").wait_for(timeout=30000)
        page.locator("#frameLink").click()
        address=page.locator("#frameAddress").input_value()
        assert "frame="+target in address and "flight="+first in address and "split=731" in address
        page.goto(address,timeout=90000)
        page.locator("#lens[data-frame='"+target+"']").wait_for(timeout=60000)
        assert page.locator("#zone").inner_text()=="Inside"
        assert [page.locator("#"+k).input_value() for k in ("left","right","layout","wipe")]==["pose","native","wipe","731"]
        assert page.locator("#frameLink").get_attribute("aria-expanded")=="false"
        print("Comparison frame link restored",target)
        page.select_option("#left","native")
        page.select_option("#right","actual")
        page.locator("#wipe").evaluate("(e)=>{e.value=500;e.dispatchEvent(new Event('input'))}")
        page.locator("#time").focus()
        page.keyboard.press("Home")
        page.locator("#lens[data-frame='1']").wait_for(timeout=30000)
        page.evaluate("window.scrollTo(0,0)")
    elif name=="study":
        assert page.locator("#variants tr").count()>2
        old=page.locator("#gap").inner_text()
        assert "90.00" in page.locator("#bMean").inner_text()
        page.locator("#switch").click()
        assert page.locator("#gap").inner_text()!=old
        page.select_option("#metric","blind")
        page.select_option("#netA","full")
        page.select_option("#netB","fixed_regulated")
        page.select_option("#family","Memory")
        page.select_option("#order","score")
        page.locator("#trialNo").focus()
        page.keyboard.press("End")
        assert "256" in page.locator("#trial").inner_text()
        page.select_option("#metric","success")
        page.select_option("#seed","101")
        print("Study",page.locator("#units").inner_text(),page.locator("#gap").inner_text())
        page.locator("#decoderLab").scroll_into_view_if_needed()
        assert page.locator("#resolutionPlot .dRow[data-run]").count()>=5
        data=page.evaluate("window.decoderStudy")
        assert data["flights"]==44 and data["targets"]==192
        def result(which):
            return float(page.locator("#resolutionPlot .dRow[data-run='"+which+"'] b").inner_text())
        for metric in range(4):
            page.select_option("#resolutionMetric",str(metric))
            for split in ["polar_test","test","whirl_test","dense_test","all"]:
                page.select_option("#resolutionBank",split)
                for key,v in data["experiments"].items():
                    scores=v["average"] if split=="all" else v["families"][split]
                    assert abs(result(key)-scores[metric])<5.1e-6
        page.select_option("#resolutionMetric","0")
        assert "includes zero" in page.locator("#resolutionFinding").inner_text()
        page.locator("#decoderLab").screenshot(path="experiments/previews/decoder.png")
        print("HD pairs and families OK",len(data["experiments"]),flush=True)
        page.evaluate("window.scrollTo(0,0)")
    elif name=="criticality":
        page.locator("body[data-run]").wait_for(timeout=30000)
        assert page.locator("#metricRows tr").count()==50
        assert page.locator("#compare tr").count()>0
        assert page.locator("#heat button").count()==50
        assert page.locator("#heatStage > div").count()==7
        page.locator("#heat button").nth(5).click()
        assert page.locator("#metric").input_value()=="5"
        page.select_option("#allStages","on_device")
        assert page.locator("#heatStage > div").count()==4
        for device in page.locator("#evalDevice option").evaluate_all("els=>els.map(e=>e.value)"):
            page.select_option("#evalDevice",device)
            print(device,page.locator("#crossCaption").inner_text())
        page.select_option("#allStages","throughout")
        page.locator("#continuity").screenshot(path="experiments/previews/continuity.png")
        if not page.locator("#impulse").is_hidden():
            page.select_option("#disturbance","different_view")
            page.locator("#lag").focus()
            page.keyboard.press("Home")
            assert "Step +0" in page.locator("#residual").inner_text()
            page.locator("#impulse").screenshot(path="experiments/previews/impulse.png")
        page.select_option("#metric","42")
        page.select_option("#mode","free")
        page.select_option("#flight","15")
        page.locator("#sample").focus()
        page.keyboard.press("End")
        assert page.locator("#at").inner_text().startswith("Target 21")
        page.locator("#burnPanel summary").click()
        page.locator("#burnStep").filter(has_text="Step ").wait_for()
        page.select_option("#tolerance","0")
        page.select_option("#sort","gap")
        page.locator("#metricRows button").first.click()
        page.select_option("#mode","clean")
        print("Criticality",page.locator("#paired").inner_text(),page.locator("#verdict").inner_text())
        page.evaluate("window.scrollTo(0,0)")
    else:
        raise KeyError(name)


def check_curves(page):
    """Hash the decoded browser Float32Arrays, including signed zeros."""
    wanted=page.evaluate("""async ()=>{
      const response=await fetch("data/lorenz/checksums.json");
      if(!response.ok || !lorenz.binary)throw Error("Expected the compressed Pages export");
      return await response.json();
    }""")
    keys=sorted(wanted)
    for i in range(0,len(keys),8):
        result=page.evaluate("""async keys=>{
          const out={};
          for(const key of keys){
            const path=await get(key);
            const bytes=new Uint8Array(path.buffer,path.byteOffset,path.byteLength);
            const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
            out[key]=Array.from(digest,x=>x.toString(16).padStart(2,"0")).join("");
            cache.delete(key);
          }
          return out;
        }""",keys[i:i+8])
        for key in keys[i:i+8]:
            if result[key]!=wanted[key]:
                raise ArithmeticError("Trajectory changed during export "+key)
        if i%64==0 or i+8>=len(keys):
            print("Browser checksums",min(i+8,len(keys)),"of",len(keys),flush=True)
    if not keys:
        raise ValueError("No trajectories to compare")


def check_all(pages,*,base=None,viewer=Path("viewer"),chrome=None,all_curves=False):
    Path("experiments/previews").mkdir(parents=True,exist_ok=True)
    chrome=chrome or shutil.which("google-chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=str(chrome),headless=True,
                    args=["--disable-gpu","--disable-background-networking","--disable-component-update"])
        for name in pages:
            page=browser.new_page(viewport=dict(width=1440,height=1050))
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
            try:
                page.set_default_timeout(60000)
                address=(base.rstrip("/")+"/"+name+".html" if base
                         else (viewer/(name+".html")).resolve().as_uri())
                page.goto(address,timeout=90000)
                # The film library can keep an MP4 range request open while
                # paused. Check each interactive surface's own ready state.
                page.wait_for_load_state("domcontentloaded")
                if name=="controllers":
                    page.locator("body[data-controller]").wait_for(timeout=60000)
                if name=="criticality":
                    page.locator("body[data-run]").wait_for(timeout=30000)
                if name=="index":
                    page.locator("body[data-ready]").wait_for(timeout=60000)
                    page.locator("#inputCam[data-loaded]").wait_for(timeout=60000)
                page.screenshot(path=f"experiments/previews/web_{name}.png",full_page=name not in ("index","criticality","controllers","paper","proofs"))
                check(page,name)
                if name=="lorenz" and all_curves:
                    check_curves(page)
                for width in (1024,390):
                    page.set_viewport_size(dict(width=width,height=850))
                    page.wait_for_timeout(250)
                    page.screenshot(path=f"experiments/previews/web_{name}_{width}.png",full_page=name not in ("paper","proofs","controllers"))
                    extra=page.evaluate("document.documentElement.scrollWidth - innerWidth")
                    if extra>1:
                        raise AssertionError(f"{name}, width {width}, overflow {extra}")
            finally:
                print("Browser errors",errors)
                page.close()
            if errors:
                raise RuntimeError(errors)
        browser.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages",nargs="+",default=["lorenz"])
    ap.add_argument("--chrome",type=Path)
    ap.add_argument("--base-url",help="Optional HTTP address including subdirectory")
    ap.add_argument("--viewer",type=Path,default=Path("viewer"))
    ap.add_argument("--curves",action="store_true")
    args=ap.parse_args()
    check_all(args.pages,base=args.base_url,viewer=args.viewer,chrome=args.chrome,all_curves=args.curves)


if __name__=="__main__":
    main()
