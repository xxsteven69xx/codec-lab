// Optional integration test. Attach to a running Chrome, never launch one.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const url = new URL(process.argv[2] || "http://127.0.0.1:7866/").href;
const endpoint = process.env.CDP_ENDPOINT || "http://127.0.0.1:9227";

async function run() {
  const browser = await chromium.connectOverCDP(endpoint, {timeout:8000});
  let p;
  try {
    const context=browser.contexts()[0];
    // The user may be writing a prompt in another Codec Lab tab.
    p=await context.newPage();
    p.setDefaultTimeout(20000);
    const errors=[];
    p.on("pageerror",e=>errors.push(e.message));
    p.on("console",msg=>{if(msg.type()==="error") errors.push(msg.text().slice(0,200));});
    const ready=async()=>{
      await p.waitForSelector("#inferred.ready, #error:not([hidden])",{timeout:65000});
      assert.equal(await p.locator("#error").isVisible(),false,await p.locator("#error span").textContent());
    };
    const open=async()=>{
      await p.goto(url,{waitUntil:"domcontentloaded"});
      await ready();
      await p.evaluate(()=>document.fonts.ready);
    };
    const result=async()=>p.evaluate(()=>["raw-class","filtered-class","inferred"].map(id=>document.getElementById(id).textContent));
    await open();
    const first=await result();
    assert.equal(first[1],"4");
    const gpu=await p.locator("#backend").evaluate(el=>el.classList.contains("ready"));
    assert.equal(first[0],gpu?"9":"7");
    await p.screenshot({path:"build/demo-digits.png"});
    const learned=await p.locator("#tile-hex").textContent();
    assert.equal(learned.split(" ").length,19);
    await p.locator("#program summary").click();
    await p.locator("#preset").selectOption("identity");
    await p.waitForFunction(()=>document.querySelector("#filter-tag").textContent==="Identity"||
      !document.querySelector("#error").hidden);
    assert.deepEqual((await result()).slice(0,2),[first[0],first[0]]);
    const identity=await p.locator("#tile-hex").textContent();
    assert.equal(identity.split(" ").length,18);
    await p.locator("#horizontal input").first().focus();
    await p.keyboard.press("ArrowRight");
    await p.waitForFunction(()=>document.querySelector("#filter-tag").textContent==="Custom");
    assert.notEqual(identity,await p.locator("#tile-hex").textContent());
    await p.locator("#preset").selectOption("default");
    await p.waitForFunction(gold=>document.querySelector("#tile-hex").textContent===gold,learned);
    assert.deepEqual((await result()).slice(0,2),first.slice(0,2));
    await p.screenshot({path:"build/demo-taps.png"});
    await p.locator("#program summary").click();
    await p.locator("#next").click();
    await p.waitForFunction(()=>document.querySelector("#sample").textContent.includes("#0")&&document.querySelector("#inferred").textContent.includes("ms"));
    assert.equal((await result())[1],"7");
    await p.locator("#prev").click();
    await p.locator("#noise").focus();
    await p.keyboard.press("Home");
    await p.waitForFunction(()=>document.querySelector("#strength").textContent==="0%"&&document.querySelector("#inferred").textContent.includes("ms"));
    assert.deepEqual((await result()).slice(0,2),["4","4"]);
    await p.locator("#model").selectOption("tricodec");
    await p.waitForFunction(()=>document.querySelector("#formula").textContent.startsWith("HEVC:")||
      !document.querySelector("#error").hidden);
    assert.equal(await p.locator("#error").isVisible(),false,await p.locator("#error span").textContent());
    assert.deepEqual((await result()).slice(0,2),["4","4"]);
    const hevc=await p.evaluate(()=>["sum","activation","formula"].map(id=>document.getElementById(id).textContent));
    assert.equal(+hevc[1],Math.min(15,Math.max(0,Math.floor((3*(+hevc[0])+16)/32))));
    await p.locator("#model").selectOption("mnist");
    await p.locator("#clear").click();
    await p.locator("#draw").scrollIntoViewIfNeeded();
    const r=await p.locator("#draw").boundingBox();
    const move=(i,j,n)=>p.mouse.move(r.x+i/28*r.width,r.y+j/28*r.height,{steps:n});
    await move(7,5,1); await p.mouse.down();
    await move(21,5,18);
    await p.waitForFunction(()=>document.querySelector("#draw") && state.pixels[5*28+20]>32);
    await move(12,24,22); await p.mouse.up();
    await p.waitForFunction(()=>document.querySelector("#inferred").textContent.includes("ms")||
      !document.querySelector("#error").hidden);
    assert.equal(await p.locator("#error").isVisible(),false,await p.locator("#error span").textContent());
    const drawn=await result();
    assert.equal(drawn[1],"7");
    await p.locator("#undo").click();
    assert.equal((await result())[1],"–");
    await p.locator("#undo").click();
    await p.waitForFunction(()=>document.querySelector("#inferred").textContent.includes("ms"));
    await p.locator("#unit").focus(); await p.keyboard.press("End");
    await p.locator("#calculations summary").click();
    const inspect=await p.evaluate(()=>({
      unit:document.querySelector("#unit-number").textContent,
      values:[...document.querySelectorAll("#tiles tr")].map(tr=>[...tr.children].map(el=>+el.textContent)),
      sum:+document.querySelector("#sum").textContent
    }));
    assert.equal(inspect.unit,"255");
    for (const [,cost,s,dot] of inspect.values) assert.equal((1024-cost/8+s)/2,dot);
    assert.equal(inspect.values.reduce((sum,r)=>sum+r[3],0),inspect.sum);
    await p.screenshot({path:"build/demo-trace.png"});
    await p.locator('nav a[href="#train"]').click();
    await p.waitForSelector("#panel-train:not([hidden]) #growth");
    await p.waitForSelector("#train-log tr",{state:"attached"});
    assert.ok((await p.locator("#growth").innerText()).includes("88.9%"));
    if(gpu) {
      await p.locator("#train").click();
      await p.waitForFunction(()=>document.querySelector("#train-state").textContent.includes("Finished")||!document.querySelector("#error").hidden,null,{timeout:65000});
      assert.equal(await p.locator("#lesson-tag").innerText(),"Live result",await p.locator("#error span").textContent());
      assert.equal(await p.locator("#train-log tr").last().locator("td").nth(1).textContent(),"455");
    } else assert.ok(await p.locator("#train").isDisabled());
    await p.screenshot({path:"build/demo-train.png"});
    await p.keyboard.press("Control+k");
    await p.locator("#query").fill("generate");
    await p.keyboard.press("Enter");
    await p.waitForSelector("#panel-text:not([hidden])");
    if(await p.locator("#language").inputValue()!=="text"){
      if(await p.locator('#language option[value="folio"]').count()) {
        await p.locator("#language").selectOption("folio");
        assert.match(await p.locator("#text-about").innerText(),/Folio.*196,608,000/);
        assert.equal(await p.locator("#score-loss").innerText(),"22.17");
      }
      const selected=await p.locator("#language").inputValue();
      const large=selected!=="story";
      const recall=await p.locator("#remember").isVisible();
      if(recall)assert.ok(await p.locator("#remember").isChecked());
      await p.locator("#generate").click();
      await p.waitForFunction(()=>document.querySelector("#generated").textContent.includes("tokens/s")||!document.querySelector("#error").hidden,null,{timeout:65000});
      assert.ok((await p.locator("#output").innerText()).length>50,await p.locator("#error span").textContent());
      assert.ok((await p.locator("#generated").textContent()).includes("AV1 frames"));
      assert.ok((await p.locator("#generated").textContent()).includes("First token"));
      if(recall) {
        assert.match(await p.locator("#generated").innerText(),/Memory: [\d,]+ entries .*% average weight/);
        assert.match(await p.locator("#generated").innerText(),/HEVC frames/);
        assert.match(await p.locator("#generated").innerText(),/Repeated phrases downweighted/);
        await p.screenshot({path:"build/demo-memory.png"});
        const saved=await p.locator("#seed").inputValue();
        await p.locator("#remember").uncheck();
        if(selected==="folio")assert.equal(await p.locator("#score-loss").innerText(),"24.84");
        await p.locator("#avoid-repeat").uncheck();
        assert.equal(await p.locator("#seed").inputValue(),saved);
        await p.locator("#length").fill("8");
        await p.locator("#generate").click();
        await p.waitForFunction(()=>document.querySelector("#generated").textContent.includes("tokens/s")||!document.querySelector("#error").hidden,null,{timeout:65000});
        assert.doesNotMatch(await p.locator("#generated").innerText(),/Memory:/);
        assert.doesNotMatch(await p.locator("#generated").innerText(),/Repeated phrases/);
        assert.equal(await p.locator("#error").isVisible(),false,await p.locator("#error span").textContent());
        await p.locator("#remember").check();
        await p.locator("#avoid-repeat").check();
        const prefix=await p.locator("#prompt").inputValue();
        await p.locator("#prompt").fill("My name was Mary. "+"The horse and the cart went slowly down the road. ".repeat(58)+"My name was");
        await p.locator("#generate").click();
        await p.waitForFunction(()=>document.querySelector("#generated").textContent.includes("tokens/s")||!document.querySelector("#error").hidden,null,{timeout:65000});
        const entries=(await p.locator("#generated").innerText()).match(/Memory: ([\d,]+) entries/);
        assert.ok(entries&&+entries[1].replace(/,/g,"")>512,await p.locator("#error span").textContent());
        await p.locator("#prompt").fill(prefix);
      }
      if(large) {
        assert.ok((await p.locator("#generated").textContent()).includes("HEVC frames"));
        await p.screenshot({path:"build/demo-folio.png"});
        await p.locator("#language").selectOption(selected+"-dense");
        assert.equal(await p.locator("#text-score").isVisible(),false);
        await p.locator("#length").fill("4");
        await p.locator("#generate").click();
        await p.waitForFunction(()=>document.querySelector("#generated").textContent.includes("tokens/s")||!document.querySelector("#error").hidden,null,{timeout:180000});
        assert.match(await p.locator("#generated").innerText(),/4 tokens.*HEVC frames/);
        await p.locator("#language").selectOption("story");
        assert.equal(await p.locator("#score-loss").innerText(),"22.07");
        await p.locator("#generate").click();
        await p.waitForFunction(()=>document.querySelector("#generated").textContent.includes("tokens/s")||!document.querySelector("#error").hidden,null,{timeout:65000});
      }
      await p.screenshot({path:"build/demo-story.png"});
      await p.locator("#language").selectOption("dense");
      await p.locator("#length").fill("4");
      await p.evaluate(()=>{
        window.observedCounts=[];
        const node=document.querySelector("#text-progress");
        new MutationObserver(()=>window.observedCounts.push(node.value)).observe(node,{attributes:true,attributeFilter:["value"]});
      });
      await p.locator("#generate").click();
      await p.waitForFunction(()=>document.querySelector("#generated").textContent.includes("tokens/s")||!document.querySelector("#error").hidden,null,{timeout:180000});
      assert.match(await p.locator("#generated").innerText(),/4 tokens.*AV1 frames/);
      assert.ok((await p.evaluate(()=>window.observedCounts)).some(v=>v>0&&v<4));
      await p.locator("#language").selectOption("text");
    }
    await p.locator("#generate").click();
    await p.waitForFunction(()=>document.querySelector("#output").textContent.length===144 || !document.querySelector("#error").hidden,null,{timeout:65000});
    const generated=await p.locator("#output").textContent();
    assert.equal(generated.length,144,await p.locator("#error span").textContent());
    await p.screenshot({path:"build/demo-text.png"});
    await p.locator('nav a[href="#results"]').click();
    await p.waitForSelector("#report table");
    const report=await p.locator("#report").innerText();
    assert.ok(report.includes("98.66%")&&report.includes("97.44%")&&report.includes("97.74%"));
    assert.ok(["22.07","22.17","455,833","459,673","3,840","97.95%","97.59%"].every(x=>report.includes(x)));
    const links=await p.locator("#report a").evaluateAll(as=>[...new Set(as.map(a=>a.href))]);
    for(const href of links){
      assert.equal(new URL(href).origin,new URL(url).origin);
      const response=await p.request.get(href);
      assert.ok(response.ok(),href);
      assert.ok((await response.text()).trim().split("\n").every(line=>typeof JSON.parse(line)==="object"));
      await response.dispose();
    }
    await p.screenshot({path:"build/demo-results.png"});
    // Exercise media queries using same-origin frames. The real browser's
    // viewport, window geometry, zoom, and device scale remain unmanaged.
    const widths=await p.evaluate(async()=>{
      const issues=[];
      for(const w of [320,375,414,480,512,640,768,920,930,1024,1280,1600]){
        const frame=document.createElement("iframe");
        frame.width=w;frame.height=3200;frame.tabIndex=-1;
        frame.style.position="absolute";frame.style.top="100%";frame.style.visibility="hidden";
        const loaded=new Promise((resolve,reject)=>{
          const id=setTimeout(()=>reject(new Error("Frame timeout")),10000);
          frame.onload=()=>{clearTimeout(id);resolve();};
        });
        frame.src="/";document.body.append(frame);
        try {
          await loaded;
           const d=frame.contentDocument;
           await d.fonts.ready;
           d.querySelector("#program").open=true;
          for(const tab of ["digits","train","text","results"]){
            d.querySelectorAll("main section").forEach(s=>s.hidden=s.id!=="panel-"+tab);
            const cw=d.documentElement.clientWidth;
            for(const el of d.querySelectorAll("a, button, select, textarea, h1, h2, .tool-head, .bar, .form-row, table, .instrument, .sample-nav, .backend, .noise, .intro")){
              const r=el.getBoundingClientRect();
              if(!r.width)continue;
              if(r.left<-.5||r.right>cw+.5||el.scrollWidth>el.clientWidth+1&&el.clientWidth) {
                issues.push([w,tab,el.id||el.className||el.tagName,Math.round(r.left),Math.round(r.right),el.clientWidth,el.scrollWidth]);
              }
            }
          }
        } finally { frame.remove(); }
      }
      return issues;
    });
    await open();
    console.log(JSON.stringify({first,hevc,drawn,inspect,generated:generated.length,links:links.length,layout:widths,errors}));
    assert.deepEqual(widths,[]);
    assert.deepEqual(errors,[]);
  } finally {
    if(p&&!p.isClosed())await p.close();
    await browser.close();  // Only detach this CDP client.
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
