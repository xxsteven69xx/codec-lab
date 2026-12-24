"use strict";
const $ = id => document.getElementById(id);
const getColor = name => getComputedStyle(document.documentElement).getPropertyValue("--color-"+name).trim();
const colors = Object.fromEntries(["graphite","grid","readout","signal","accent","well","tint","paper","ink"]
  .map(key => [key,getColor(key)]));
const number = n => n.toLocaleString("en-US");
const percent = p => p > .9995 ? ">99.9%" : p < .0005 ? "<0.1%" : (p*100).toFixed(1)+"%";
const maxIndex = a => a.indexOf(Math.max(...a));
const cell = (tag,content) => {
  const node=document.createElement(tag);
  node.textContent=content;
  return node;
};
const row = (values,tag="td") => {
  const tr=document.createElement("tr");
  tr.append(...values.map(x=>cell(tag,x)));
  return tr;
};
// This particular sample and pattern illustrate a corrected recognition.
// The recorded accuracy measurements use all 10,000 examples and seed 8191.
const state = {info:null, index:0, seed:8394, pixels:new Array(784).fill(0), drawn:false,
  result:null, pinned:false, history:[], version:0, busy:false, queued:false, drawing:false};
let retryAction, timer;
function failure(error, retry) {
  $("error").hidden=false;
  $("error").querySelector("span").textContent=error.message;
  retryAction=retry;
}
$("retry").onclick=()=>{ $("error").hidden=true; retryAction?.(); };
async function api(path, body) {
  if (window.codecBrowser) return window.codecBrowser(path, body);
  const res=await fetch(path,{signal:AbortSignal.timeout(body?.model==="dense"?190000:70000),...(body?
    {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{})});
  const data=await res.json();
  if (!res.ok) throw new Error(data.error||"The inference worker did not respond.");
  return data;
}
function showPage() {
  const pages=["digits","train","text","results"];
  const page=pages.includes(location.hash.slice(1))?location.hash.slice(1):"digits";
  for(const key of pages) {
    $("panel-"+key).hidden=page!==key;
    const link=document.querySelector(`nav [href="#${key}"]`);
    if (key===page) link.setAttribute("aria-current","page"); else link.removeAttribute("aria-current");
  }
  document.title="Codec Lab · "+page[0].toUpperCase()+page.slice(1);
  window.scrollTo({top:0,behavior:"instant"});
}
window.addEventListener("hashchange",showPage);
showPage();

// Draw the editable 28 × 28 input, plus the two frames returned by the worker.
function paint(id, values, grid=false) {
  const canvas=$(id), ctx=canvas.getContext("2d"), size=canvas.width/28;
  ctx.fillStyle=grid?colors.grid:colors.well;
  ctx.fillRect(0,0,canvas.width,canvas.height);
  for(let i=0;i<784;i++) {
    const x=(i%28)*size, y=Math.floor(i/28)*size, a=values[i]/255;
    if (grid) {
      ctx.fillStyle=colors.well;
      ctx.fillRect(x,y,size-1,size-1);
    }
    if (a>0) {
      ctx.fillStyle=colors.readout;
      ctx.globalAlpha=a;
      ctx.fillRect(x,y,size-(grid?1:0),size-(grid?1:0));
      ctx.globalAlpha=1;
    }
  }
}
function sampleLabel() {
  const s=state.info?.examples[state.index];
  $("sample").textContent=state.drawn?"Auto-center":s?`MNIST #${s.index} · ${s.label}`:"Loading samples…";
  $("undo").disabled=!state.history.length;
  $("clear").disabled=!state.pixels.some(Boolean);
}
function sample(offset=0) {
  if (!state.info) return;
  const all=state.info.examples;
  state.index=(state.index+offset+all.length)%all.length;
  state.pixels=[...all[state.index].pixels];
  state.drawn=false; state.history.length=0;
  paint("draw",state.pixels,true);
  sampleLabel(); schedule();
}
$("next").onclick=()=>sample(1);
$("prev").onclick=()=>sample(-1);
function saveStroke() {
  state.history.push({pixels:[...state.pixels],drawn:state.drawn});
  if(state.history.length>32) state.history.shift();
}
$("clear").onclick=()=>{
  saveStroke(); state.pixels.fill(0); state.drawn=true;
  paint("draw",state.pixels,true); sampleLabel(); schedule();
};
$("undo").onclick=()=>{
  if (!state.history.length) return;
  Object.assign(state,state.history.pop());
  paint("draw",state.pixels,true); sampleLabel(); schedule();
};
function point(e, n, element=e.currentTarget) {
  const r=element.getBoundingClientRect();
  return [(e.clientX-r.left)*n/r.width,(e.clientY-r.top)*n/r.height];
}
function stroke(e) {
  if(!state.drawing) return;
  const [x,y]=point(e,28,$("draw")), [x0,y0]=state.from??[x,y];
  const count=Math.max(1,Math.ceil(Math.hypot(x-x0,y-y0)*3));
  for(let s=1;s<=count;s++) {
    const cx=x0+(x-x0)*s/count, cy=y0+(y-y0)*s/count;
    for(let j=Math.max(0,Math.floor(cy)-2);j<=Math.min(27,Math.floor(cy)+2);j++)
      for(let i=Math.max(0,Math.floor(cx)-2);i<=Math.min(27,Math.floor(cx)+2);i++) {
        const a=Math.min(1,2.05-Math.hypot(i+.5-cx,j+.5-cy));
        state.pixels[j*28+i]=Math.max(state.pixels[j*28+i],Math.round(a*255));
      }
  }
  state.from=[x,y];
  paint("draw",state.pixels,true);
}
$("draw").onpointerdown=e=>{
  if (!e.isPrimary || e.button!==0 || !state.info || state.drawing) return;
  e.currentTarget.setPointerCapture(e.pointerId);
  state.pointer=e.pointerId;
  state.version++; clearTimeout(timer); saveStroke();
  if(!state.drawn) state.pixels.fill(0);
  state.drawn=state.drawing=true; state.from=null;
  stroke(e); sampleLabel();
};
$("draw").onpointermove=e=>{
  if(!state.drawing||e.pointerId!==state.pointer)return;
  const events=e.getCoalescedEvents?.();
  if(events?.length) for(const point of events)stroke(point);
  else stroke(e);
};
function finishStroke(e) {
  if(!state.drawing||e.pointerId!==state.pointer)return;
  // Do not depend on a subsequent lostpointercapture event. A release
  // provides a final coordinate even if the last few moves were coalesced.
  if(e.type==="pointerup")stroke(e);
  state.drawing=false; state.pointer=null; sampleLabel(); schedule(110);
}
$("draw").onpointerup=finishStroke;
$("draw").onpointercancel=finishStroke;
$("draw").onlostpointercapture=finishStroke;
$("noise").oninput=()=>{ $("strength").textContent=$("noise").value+"%"; schedule(110); };
$("shuffle").onclick=()=>{ state.seed=(state.seed+1)%2147483648; schedule(); };
const tapNames=["Outer","Middle","Inner"];
const taps=Array.from({length:6},(_,i)=>{
  const label=cell("label",tapNames[i%3]), knob=document.createElement("input");
  knob.type="range";knob.min=[-5,-23,-17][i%3];knob.max=[10,8,46][i%3];knob.step=1;
  knob.setAttribute("aria-label",(i<3?"Horizontal ":"Vertical ")+tapNames[i%3].toLowerCase()+" tap");
  knob.oninput=()=>{$("preset").value="custom"; kernels();schedule(95);};
  label.append(knob,cell("output",0));
  $(i<3?"horizontal":"vertical").append(label);
  return knob;
});
function kernels() {
  taps.forEach(input=>input.nextElementSibling.textContent=input.value);
  for(const [i,dir] of [[0,"h"],[3,"v"]]){
    const a=taps.slice(i,i+3).map(t=>+t.value);
    $(dir+"-kernel").textContent="["+[...a,128-2*a.reduce((s,v)=>s+v,0),...a.reverse()].join(", ")+"]";
  }
}
function configure() {
  const mode=$("preset").value;
  const base=["mnist","robust"].includes($("model").value)?"blur":"learned";
  if(mode!=="custom")state.info.filters[mode==="default"?base:mode].forEach((v,i)=>taps[i].value=v);
  kernels();
}
$("preset").onchange=()=>{configure();schedule();};
$("model").onchange=()=>{$("preset").value="default";configure();schedule();};

const bars=Array.from({length:10},(_,i)=>{
  const el=cell("div",""), track=cell("div",""), value=cell("b","–");
  const a=cell("i",""), b=cell("i","");
  el.className="bar"; track.append(a,b); el.append(cell("span",i),track,value);
  $("bars").append(el);
  return {el,a,b,value};
});
function showDigits(r) {
  state.result=r;
  const blank=Array(784).fill(0);
  const raw=r?.scores[0], filtered=r?.scores[1];
  for(const [name,scores] of [["raw",raw],["filtered",filtered]]) {
    paint(name,r?.[name]??blank);
    $(name+"-class").textContent=r?maxIndex(scores):"–";
    $(name+"-score").textContent=r?percent(Math.max(...scores)):"";
  }
  bars.forEach(({el,a,b,value},i)=>{
    a.style.setProperty("--p",raw?.[i]??0);
    b.style.setProperty("--p",filtered?.[i]??0);
    value.textContent=r?percent(filtered[i]):"–";
    el.classList.toggle("best",!!r&&i===maxIndex(filtered));
    el.title=r?`${i} · Unfiltered ${percent(raw[i])} · Filtered ${percent(filtered[i])}`:"";
  });
  $("bars").setAttribute("aria-label",r?bars.map(o=>o.el.title).join("; "):"No predictions yet");
  $("inferred").classList.toggle("ready",!!r);
  $("inferred").textContent=r?`${r.backend==="nvenc"?"CUDA match":"CPU reference"} · ${r.ms.toFixed(2)} ms`:"Draw a digit in the grid.";
  $("trace-caption").textContent=!r?"":r.backend==="nvenc"?
    `${number(r.nvenc_dots)} blocks · ${r.submissions} submissions · 64 rows including padding`:
    "Analytic costs · no video hardware";
  $("model-info").textContent={
    video:"Both video engines trained this network from random weights. AV1 uses a previously learned filter.",
    tricodec:"AV1 filters the digit. H.264 computes both layers. Between them, HEVC scales and clips all 256 hidden values.",
    learned:"The noise-tuned network uses six learned AV1 filter taps and a threshold of 107.",
    robust:"The noise-tuned network uses a fixed AV1 blur and a threshold of 100.",
    mnist:"The original network was trained on clean digits. The filtered view adds a fixed AV1 blur."
  }[$("model").value];
  if(r) $("filter-tag").textContent=r.filter==="custom"?$("preset").selectedOptions[0].textContent:
    r.filter==="learned"?"Learned":"Blur";
  $("tile-size").textContent=r?`${r.tile.length/2} bytes`:"";
  $("tile-caption").textContent=!r?"Draw a digit to run the filter.":r.backend==="nvenc"?
    `Tile sent to NVDEC · H.264 receives the pixels at threshold ${r.threshold}.`:
    `Encoded tile preview · NumPy uses the same coefficients and threshold ${r.threshold}.`;
  $("tile-hex").textContent=r?r.tile.match(/../g).join(" "):"";
  if (r && !state.pinned) $("unit").value=maxIndex(r.hidden);
  showUnit();
}
function showUnit() {
  const r=state.result, i=+$("unit").value;
  const c=$("map").getContext("2d");
  c.fillStyle=colors.paper; c.fillRect(0,0,320,320);
  for(let j=0;j<256;j++) {
    const x=j%16*20,y=Math.floor(j/16)*20;
    c.fillStyle=colors.tint; c.fillRect(x+1,y+1,18,18);
    if (r) {
      c.globalAlpha=Math.min(1,r.hidden[j]/10);
      c.fillStyle=colors.accent; c.fillRect(x+1,y+1,18,18); c.globalAlpha=1;
    }
  }
  c.strokeStyle=colors.ink; c.lineWidth=3; c.strokeRect(i%16*20+2,Math.floor(i/16)*20+2,16,16);
  $("unit-number").textContent=i;
  $("tiles").replaceChildren(...[0,1,2].map(j=>row([j+1,r?r.costs[i][j]:"–",r?r.sums[i][j]:"–",r?r.dots[i][j]:"–"])));
  const sum=r?r.dots[i].reduce((a,b)=>a+b,0):0;
  $("sum").textContent=r?sum:"–";
  $("activation").textContent=r?r.hidden[i]:"–";
  $("formula").textContent=r?`clip(round((${sum} × ${r.s1} ${r.bias[i]<0?"−":"+"} ${Math.abs(r.bias[i]).toFixed(5)}) / ${r.hs}), 0, 15) = ${r.hidden[i]}`:"";
  if(r?.hevc) $("formula").textContent=`HEVC: x = clip(${sum} + 96, 0, 255) = ${Math.min(255,Math.max(0,sum+96))}; clip(floor((3x + 16) / 32) − 9, 0, 255) = ${r.hidden[i]}`;
}
$("unit").oninput=()=>{state.pinned=true;showUnit();};
function pick(e) {
  const [x,y]=point(e,16).map(v=>Math.max(0,Math.min(15,Math.floor(v))));
  $("unit").value=y*16+x; state.pinned=true; showUnit();
}
$("map").onpointerdown=e=>{ e.currentTarget.setPointerCapture(e.pointerId); pick(e); };
$("map").onpointermove=e=>{ if(e.buttons===1) pick(e); };
function schedule(delay=0) {
  state.version++; clearTimeout(timer);
  if(!state.info) return;
  if(!state.pixels.some(Boolean)) {
    state.queued=false; $("panel-digits").classList.remove("pending"); showDigits(null); return;
  }
  $("panel-digits").classList.add("pending");
  $("inferred").textContent=window.codecBrowser?.loading?"Loading NumPy in this browser…":"Running…";
  timer=setTimeout(runDigit,delay);
}
async function runDigit() {
  if(state.busy) { state.queued=true; return; }
  if (state.drawing||!state.pixels.some(Boolean)) return;
  state.busy=true; const version=state.version;
  $("error").hidden=true;
  try {
    const req={action:"digit",pixels:state.pixels,drawing:state.drawn,seed:state.seed,noise:+$("noise").value,model:$("model").value};
    if($("preset").value!=="default")req.taps=taps.map(t=>+t.value);
    const r=await api("/infer",req);
    if(version===state.version) showDigits(r);
  } catch(e) {
    if(version===state.version) { showDigits(null); $("inferred").textContent="Inference unavailable."; failure(e,()=>schedule()); }
  } finally {
    state.busy=false;
    if(version===state.version) $("panel-digits").classList.remove("pending");
    if(state.queued) { state.queued=false; runDigit(); }
  }
}

function curve(history) {
  const canvas=$("curve"),c=canvas.getContext("2d"),w=canvas.width,h=canvas.height;
  const x=i=>124+(w-165)*i/history.at(-1).step;
  const y=p=>26+(1-p)*(h-85);
  c.clearRect(0,0,w,h); c.lineWidth=2; c.textAlign="right";
  c.font='28px "JetBrains Mono",monospace'; c.fillStyle=colors.readout;
  for(const p of [0,.5,1]) {
    c.fillText(`${p*100}%`,x(0)-22,y(p)+9);
    c.beginPath();c.strokeStyle=colors.grid;c.moveTo(x(0),y(p));c.lineTo(w-22,y(p));c.stroke();
  }
  c.textAlign="center";
  const steps=history.at(-1).step;
  for(const t of (steps===1?[0,1]:[0,steps/4,steps/2,3*steps/4,steps])) c.fillText(t,x(t),h-10);
  c.lineWidth=5;c.strokeStyle=colors.signal;c.beginPath();
  for(const r of history)c.lineTo(x(r.step),y(r.accuracy));
  c.stroke();
  for(const r of history) {
    c.beginPath();c.arc(x(r.step),y(r.accuracy),7,0,Math.PI*2);c.fillStyle=colors.signal;c.fill();
  }
  canvas.setAttribute("aria-label",history.map(r=>`Step ${r.step}: ${percent(r.accuracy)}`).join("; "));
}
function displayLesson(r,live) {
  if(!r) return;
  const a=r.history[0],b=r.history.at(-1),t=r.trace;
  curve(r.history);
  $("lesson-tag").textContent=live?"Live result":"Recorded";
  $("growth").textContent=`${percent(a.accuracy)} → ${percent(b.accuracy)}`;
  $("train-caption").textContent=`${b.correct} / ${r.validation} correct after ${r.steps} ${r.steps===1?"step":"steps"} · ${number(r.changed)} weights changed`;
  $("coord").textContent=`Hidden unit ${r.row}, input ${r.col}. NVENC returned a gradient of ${t.gradient}.`;
  $("updates").replaceChildren(...[
    ["Momentum",t.velocity_before,t.velocity],["Master value",t.master_before,t.master],["Weight",t.weight_before,t.weight]
  ].map(v=>row(v)));
  $("update-math").replaceChildren(
    cell("code",`floor((${t.left} + 14 × (${t.velocity_before}) + (${t.right}) + 8) / 16) = ${t.velocity}`),
    cell("code",`clip(${t.master_before} + (${t.step}), −56, 56) = ${t.master}`));
  $("train-counts").textContent=`NVENC: ${number(r.nvenc_forward_dots)} forward blocks including validation, ${number(r.nvenc_backward_dots+r.nvenc_gradient_dots)} backward blocks. NVDEC: ${number(r.nvdec_momentum_values)} momentum values and ${number(r.nvdec_update_values)} master updates. CUDA checks found ${r.errors} mismatches.`;
  $("train-log").replaceChildren(...r.history.map(d=>row([d.step,d.correct,percent(d.accuracy),d.loss===null?"–":d.loss.toFixed(3)])));
  $("train-state").textContent=live?`Finished in ${r.seconds.toFixed(2)} s · seed ${r.seed} · CUDA match`:
    `Recorded on Tower · seed ${r.seed} · ${r.steps} steps`+(state.info.backend==="numpy"?". Live training needs the GPU worker.":"");
}
$("reset-lesson").onclick=()=>displayLesson(state.info?.evidence.lesson?.[0],false);
$("train-form").onsubmit=async e=>{
  e.preventDefault();
  if($("train").disabled)return;
  const req={action:"train",steps:+$("steps").value,seed:+$("train-seed").value};
  const controls=[...e.target.elements];controls.forEach(c=>c.disabled=true);
  $("error").hidden=true; $("train").textContent="Training…";
  $("train-state").textContent=`Training on Tower · ${number(req.steps*256)} examples…`;
  try {
    displayLesson(await api("/infer",req),true);
  } catch(err) {
    $("train-state").textContent="Run failed. The previous result is still displayed.";
    failure(err,()=>$("train-form").requestSubmit());
  } finally {
    controls.forEach(c=>c.disabled=false);$("train").textContent="Start training";
  }
};
const sizeLabel=m=>`${(m.parameters/1e6).toFixed(1)}M`;
const hitRate=v=>`${(100*v).toFixed(2)}%`;
function heldout(model) {
  if(!model?.memory)return null;
  const run=state.info.evidence[model.name+"-heldout"];
  const total=run?.find(r=>r.summary);
  if(!total||run[0].sha256!==model.sha256||total.memory!==model.memory.sha256||
     total.split!=="test"||!total.strict||total.errors!==0)return null;
  return total;
}
function language(reset=true) {
  const mode=$("language").value,small=mode==="text",dense=mode.endsWith("dense");
  const model=Object.values(state.info.stories.models).find(m=>[m.hybrid,m.video].includes(mode));
  const memory=model?.memory;
  $("memory-row").hidden=!memory;
  if(reset)$("remember").checked=!!memory;
  const recall=!!memory&&$("remember").checked;
  if(memory)$("memory-label").textContent=`Remember up to ${number(memory.capacity)} tokens`;
  const previous=$("prompt").defaultValue;
  const sample=small?"the old man opened the door, and ":"When the door opened, I saw";
  if($("prompt").value===previous) $("prompt").value=sample;
  $("prompt").defaultValue=sample;
  $("prompt").maxLength=small||dense?96:recall?12000:model.hevc?1024:256;
  $("prompt").oninput();
  $("length-label").textContent=small?"Characters":"Tokens";
  $("length").max=small?384:dense?96:768;
  if(reset) {
    $("length").value=small?144:dense?24:128;
    $("seed").value=small?1729:118;
    $("temperature").value=small ? .8 : .75;
  }
  $("temperature").oninput();
  $("prefix").textContent="Enter a prompt and select Generate text.";
  $("output").textContent="";$("copy").disabled=true;
  $("text-about").textContent=small?"A 549,120-parameter transformer trained on 24 books predicts one character at a time.":
    `${model.name==="folio"?"Folio":"Novel"} · ${model.depth} layers · ${number(model.tokens)} training tokens. Write an opening and watch the model finish it.`;
  const recorded=heldout(model);
  $("text-score").hidden=!recorded||dense;
  if(recorded&&!dense) {
    $("score-title").textContent=`${sizeLabel(model)} · Memory ${recall?"on":"off"}`;
    $("score-count").textContent=`Five test books · ${number(recorded.targets)} tokens`;
    $("score-loss").textContent=(recall?recorded.perplexity:recorded.base_perplexity).toFixed(2);
    $("score-hit").textContent=hitRate(recall?recorded.top1:recorded.base_top1);
  }
  $("generated").textContent=small?"96-character context · 49 symbols":
    `${model.window}-token context${recall?` · ${number(memory.capacity)}-token memory`:""} · 8,192 symbols${dense?" · slower hardware run":""}`;
  $("text-info").textContent=small?(state.info.backend==="nvenc"?
    "H.264 motion estimation computes all 21 learned projections. CUDA handles attention, normalization, the context cache and sampling.":
    "This session runs the character model locally in NumPy. The two larger language models require the GPU worker. See Results for their measurements."):
    (model.hevc?`NVENC projects each token into ${model.channels} channels. HEVC rectifies half of them. AV1 mixes in earlier tokens at distances up to ${4**model.banks} positions. `:
      "NVENC projects 256 signs from each token into 16 channels. AV1 mixes each channel with the two previous positions. ")+
    (dense?`NVENC also computes all ${model.projections} dense projections, including vocabulary scores. CUDA checks the integer results and handles attention, normalization and sampling.`:
     "CUDA runs the transformer, including attention and the vocabulary scores.")+
    (recall?` The memory projects hidden states through H.264, HEVC and AV1. CUDA compares them with earlier states and mixes the words that followed into each prediction. The memory resets for each request.`:"");
  $("text-limit").textContent=small?
    "The small model learned spelling and rhythm from lowercase English. It often loses the thread of a sentence.":
    (dense?"The AV1 history filter runs on every token. This path takes longer and uses quantized weights, so its wording can differ from Hybrid.":
    "This is a fiction continuation model. It can repeat phrases, lose track of characters and invent details. Temperature zero takes the most likely token.");
}
$("language").onchange=()=>language();
$("remember").onchange=()=>language(false);
$("prompt").oninput=()=>{
  const el=$("prompt");
  el.setCustomValidity(el.value.length>el.maxLength?`Shorten this opening to ${el.maxLength} characters for the selected mode.`:"");
};
$("temperature").oninput=()=>{
  $("temp").textContent=(+$("temperature").value).toFixed(2);
  $("repeat-row").hidden=$("language").value==="text"||+$("temperature").value===0;
};
$("reseed").onclick=()=>{ $("seed").value=Math.floor(Math.random()*2147483647); };
async function streamText(req) {
  const response=await fetch("/stream",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify(req),signal:AbortSignal.timeout(req.model.endsWith("dense")?310000:100000)});
  if(!response.ok) throw new Error((await response.json()).error||"Text generation failed.");
  const source=response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer="",result=null,cursor=0;
  $("text-progress").max=req.length;
  $("text-progress").value=0;
  $("text-progress").hidden=false;
  while(true){
    const {done,value}=await source.read();
    if(done)break;
    buffer+=value;
    const lines=buffer.split("\n");buffer=lines.pop();
    for(const line of lines) {
      const part=JSON.parse(line);
      if(part.error)throw new Error(part.error);
      if(part.event==="complete"){result=part;continue;}
      if(part.event!=="partial"||part.count<=cursor||part.count>req.length)throw new Error("Invalid token stream.");
      cursor=part.count;
      $("output").append(document.createTextNode(part.text));
      $("text-progress").value=cursor;
      $("generated").textContent=`${cursor} / ${req.length} tokens · ${number(part.nvenc_dots)} NVENC blocks · ${number(part.av1)} AV1 frames`+
        (part.hevc?` · ${number(part.hevc)} HEVC frames`:"");
    }
  }
  if(!result||buffer||cursor!==req.length||result.sample!==$("output").textContent)
    throw new Error("The token stream ended before verification.");
  return result;
}
$("prompt-form").onsubmit=async e=>{
  e.preventDefault();
  if ($("generate").disabled) return;
  const req={action:"generate",model:$("language").value,prompt:$("prompt").value,length:+$("length").value,seed:+$("seed").value,temperature:+$("temperature").value};
  if(req.model!=="text"){
    req.memory=$("remember").checked;
    req.avoid_repeat=req.temperature>0&&$("avoid-repeat").checked;
  }
  $("error").hidden=true; $("copy").disabled=true; $("copy").textContent="Copy text";
  $("prefix").textContent=req.prompt; $("output").textContent="";
  $("reading").setAttribute("aria-busy","true");
  $("generated").textContent=req.model.endsWith("dense")?"Running all projections on NVENC. This can take a minute…":"Generating a continuation…";
  const controls=[...e.target.elements,$("language")].filter(x=>"disabled" in x);
  controls.forEach(c=>c.disabled=true); $("generate").textContent="Generating…";
  try {
    const r=req.model==="text"?await api("/infer",req):await streamText(req);
    $("prefix").textContent=r.prompt; $("output").textContent=r.sample;
    $("generated").textContent=r.tokens?
      `${r.tokens} tokens · ${r.tokens_sec.toFixed(1)} tokens/s · ${number(r.nvenc_dots)} NVENC blocks · ${number(r.nvdec_frames)} AV1 frames`+
      (r.hevc_frames?` · ${number(r.hevc_frames)} HEVC frames`:"")+
      `\nFirst token ${r.first_token_ms.toFixed(1)} ms · ${number((r.linear_checked||0)+r.checked_matrix_outputs+r.checked_av1_values+(r.checked_hevc_values||0))} integers matched CUDA`+
      (r.memory?`\nMemory: ${number(r.memory_entries)} entries · ${percent(r.mean_gate)} average weight`:"")+
      (r.phrase?"\nRepeated phrases downweighted during sampling.":"")+
      (r.used_prompt_tokens<r.prompt_tokens?`\nUsed the last ${number(r.used_prompt_tokens)} of ${number(r.prompt_tokens)} prompt tokens.`:""):
      `${r.characters} characters · ${r.chars_sec.toFixed(1)} char/s · `+
      (r.backend==="nvenc"?`${number(r.submissions)} NVENC submissions · ${number(r.nvenc_dots)} blocks`:"NumPy reference");
    $("copy").disabled=false;
  } catch(e) {
    $("output").textContent="";
    $("generated").textContent="Text generation stopped.";
    failure(e,()=>$("prompt-form").requestSubmit());
  } finally {
    $("reading").setAttribute("aria-busy","false");
    $("text-progress").hidden=true;
    controls.forEach(c=>c.disabled=false); $("generate").textContent="Generate text";
  }
};
$("copy").onclick=async()=>{
  try { await navigator.clipboard.writeText($("reading").textContent); $("copy").textContent="Copied"; }
  catch { $("copy").textContent="Select text"; window.getSelection().selectAllChildren($("reading")); }
};

function renderReport(data) {
  const root=$("report"); root.replaceChildren();
  function section(title,copy,headers,values,links) {
    const article=cell("article",""), content=cell("div","");
    content.append(cell("p",copy));
    if(headers) {
      const table=cell("table",""), thead=cell("thead",""), tbody=cell("tbody","");
      thead.append(row(headers,"th")); tbody.append(...values.map(r=>row(r)));
      table.append(thead,tbody); content.append(table);
    }
    for(const [file,label] of links) {
      const a=cell("a",label+" ↗");
      a.href="./results/"+file+".jsonl"; a.target="_blank"; a.rel="noopener"; content.append(a);
    }
    article.append(cell("h2",title),content); root.append(article);
  }
  const models=Object.values(state.info.stories.models).sort((a,b)=>a.parameters-b.parameters);
  const tested=models.filter(m=>heldout(m));
  if(tested.length) {
    const original=tested.find(m=>m.name==="novel");
    const note=original?` We excluded ${number(heldout(original).excluded)} targets from the 35.8M run because their windows touched training passages in Persuasion.`:"";
    section("Next-token prediction",
      `Each hybrid model read five books with memory off and on. The table shows perplexity. Lower scores mean the model assigned more probability to the tokens that came next. The training sets and context lengths differ.${note}`,
      ["Model","Tokens","Off","On"],tested.map(m=>{
        const r=heldout(m);
        return [sizeLabel(m),number(r.targets),r.base_perplexity.toFixed(2),r.perplexity.toFixed(2)];
      }),tested.map(m=>[m.name+"-heldout",`${sizeLabel(m)} test scores`]));
    section("Exact predictions",
      "How often was the model’s first choice the actual next token? Memory can recover a name from an earlier passage. The model can still confuse which character held an object, contradict a previous sentence or repeat dialogue.",
      ["Model","Off","On","Extra hits"],tested.map(m=>{
        const r=heldout(m);
        return [sizeLabel(m),hitRate(r.base_top1),hitRate(r.top1),number(r.correct-r.base_correct)];
      }),tested.map(m=>[m.memory.evidence,`${sizeLabel(m)} validation`]));
    if(tested.length===2) {
      const bookRuns=tested.map(m=>data[m.name+"-heldout"].filter(r=>r.book));
      const titles=Object.fromEntries(data["novel-test"].filter(r=>r.id).map(r=>[r.id,r.title]));
      section("Book by book",
        "Perplexity with memory enabled. Each book starts with a fresh memory. The hardware run checks video features against CUDA throughout scoring.",
        ["Title",...tested.map(sizeLabel)],bookRuns[0].map(r=>[titles[r.book],...bookRuns.map(run=>run.find(x=>x.book===r.book).perplexity.toFixed(2))]),
        tested.map(m=>[m.name+"-test",`${sizeLabel(m)} feature tests`]));
    }
  }
  const panel=data["conditional-2048-sampling-video"];
  if(panel?.length===2) section("Repeated phrases",
    `The 35.8M model generated ${panel[0].generations} continuations per setting (${number(panel[0].targets)} tokens). We counted duplicate groups of four tokens and three words within each continuation. The control lowers their probability above zero temperature.`,
    ["Control","4 tokens","3 words"],panel.map(r=>[r.phrase?"On":"Off",r.repeat_4,r.word_3]),
    [["conditional-2048-sampling-video","Paired continuations"]]);
  const accuracy=[];
  for(const [name,title] of [["video-test","Video-trained"],["tricodec-test","AV1 + HEVC"],["mnist-test","Original"],["robust-test","Noise-tuned"]]) {
    if(!data[name])continue;
    const score=tag=>(data[name].find(r=>r.run===tag).accuracy*100).toFixed(2)+"%";
    for(const [key,filter] of [["none","Off"],["video-test","tricodec-test"].includes(name)?["learned","Learned"]:["blur","Blur"]]) {
      accuracy.push([title,filter,score(key+"-clean"),score(key+"-noisy")]);
    }
  }
  if(data["learned-test"])accuracy.push(["Noise-tuned","Learned",...["clean","noisy"].map(tag=>
    (data["learned-test"].find(r=>r.run===tag).accuracy*100).toFixed(2)+"%")]);
  section("Digit accuracy","The first 55,000 training examples fit the network. The last 5,000 selected the weights. The noise test adds Gaussian noise (σ = 54) and replaces 7% of pixels with black or white on average.",
    ["Weights","AV1","Clean","Noisy"],accuracy,[["video-test","Video-trained run"],["mnist-test","Original run"],["robust-test","Noise-tuned run"],["learned-test","Learned filter"]]);
  const train=data["video-train"]?.at(-1);
  if(train) section("Training with video",`The two dense layers started with random weights. NVENC computed predictions and derivatives. AV1 handled image filtering, momentum and weight updates. CUDA managed quantization, dropout, the loss and checks. Across ${train.epoch} epochs, CUDA found ${train.errors} mismatches.`,
    ["Engine","Work","Count"],[["NVENC","Forward blocks",number(train.nvenc_forward_dots)],["NVENC","Backward blocks",number(train.nvenc_backward_dots+train.nvenc_gradient_dots)],
    ["NVDEC","Momentum",number(train.nvdec_momentum_values)],["NVDEC","Updates",number(train.nvdec_update_values)]],
    [["video-train","Learning curve"],["video-verify","Pixel and layer checks"]]);
  const checks=data.filters.reduce((n,r)=>n+r.checked,0);
  const diffs=data.filters.reduce((n,r)=>n+r.errors,0);
  const bytes=data["hevc-direct"].reduce((n,r)=>n+r.bytes,0);
  const errors=data["hevc-direct"].reduce((n,r)=>n+r.different,0);
  section("What the chips did",`NVENC measured H.264 motion costs for both learned layers. NVDEC applied AV1 Wiener filters at 8 and 10 bits: ${number(diffs)} mismatches across ${number(checks)} pixels. Direct HEVC decoding matched FFmpeg on ${number(bytes-errors)} of ${number(bytes)} bytes.`,
    ["Codec","ME only","8-bit decode","10-bit decode"],["h264","hevc","av1"].map((name,i)=>{
      const test=bits=>data.caps.find(r=>r.decode===name&&r.bits===bits).supported?"Yes":"No";
      return [["H.264","HEVC","AV1"][i],data.caps.find(r=>r.encode===name).me_only?"Yes":"No",test(8),test(10)];
    }),[["caps","Device report"],["filters","Filter checks"],["hevc-direct","HEVC output"]]);
  const lm=data["lm-test-hardware"]?.filter(r=>r.targets);
  const programs=data["hevc-arithmetic"];
  const tiles=data["tile-check"];
  if(tiles?.length) section("Programmable AV1","Each picture carries four independently chosen filters. One decoder per bit depth received 32 consecutive packets, including the extreme legal coefficients and a final return to identity.",
    ["Depth","Tile bytes","Pixels","Errors"],tiles.map(r=>[`${r.bits} bit`,`${r.min_tile_bytes}–${r.max_tile_bytes}`,number(r.pixels),r.errors]),
    [["tile-check","Reconfiguration test"]]);
  if(programs?.length) section("HEVC arithmetic","The decoder applies a weight and an offset to a reference frame. The hidden layer uses a 3/32 scale and −9 offset to produce a four-bit activation. These runs submitted pictures directly to the decoder queue.",
    ["Function","Slice (B)","Pixels","Errors"],programs.map(r=>[r.program,r.slice_bytes,number(r.pixels),r.errors]),
    [["hevc-arithmetic","HEVC operations"],...(data["tricodec-test"]?[["tricodec-test","Classifier test"]]:[])]);
  const memories=models.filter(m=>m.memory);
  if(memories.length) section("Model selection",
    `We selected the memory weights using ${number(memories[0].memory.targets)} targets in three separate validation books. Each memory can use up to 2,048 earlier tokens. These are validation perplexities.`,
    ["Model","Window","Off","On"],memories.map(m=>[sizeLabel(m),m.window,
      m.memory.base_ppl.toFixed(2),m.memory.validation_ppl.toFixed(2)]),
    memories.map(m=>[m.memory.evidence,`${sizeLabel(m)} validation`]));
  const ablated=tested.filter(m=>data[m.name+"-test"]?.some(r=>r.summary));
  if(ablated.length) section("Video features in prose",
    "We turned off retrieval and removed one part of each trained model at a time. Perplexity rises when earlier video features disappear. CUDA can also compute the same features.",
    ["Model","Base","No AV1","No video"],ablated.map(m=>{
      const r=data[m.name+"-test"].find(v=>v.summary);
      return [sizeLabel(m),...[r.nll,r.no_history_nll,r.no_stem_nll].map(v=>Math.exp(v).toFixed(2))];
    }),ablated.map(m=>[m.memory.evidence.replace(/hardware$/,"dense"),`${sizeLabel(m)} NVENC check`]));
  const training=data["bench-folio"];
  if(training) section("Training speed",
    "The 91.3M model used both encoders and the decoder for learned features and their updates. Overlapping this work with the CUDA transformer increased throughput. The CUDA reference remained faster. Medians use 16 sequences of 512 tokens.",
    ["Training configuration","Tokens/s"],[["single","One encoder"],["dual","Two encoders"],["overlap","Two, overlapped"],["cuda","CUDA reference"]]
      .map(([mode,name])=>[name,number(Math.round(training.find(r=>r.mode===mode).tokens_sec))]),
    [["bench-folio","Timing trials"],["folio-train","Training history"]]);
  if(lm?.length===2) section("Next characters","Lower bits per character means better predictions. Each test book was excluded from training. CUDA checked every projected integer while NVENC supplied the model’s inputs to the next layer.",
    ["Book","1-gram","2-gram","Model"],lm.map(r=>[r.id==="10007"?"Carmilla":"The Hampstead Mystery",r.unigram_bpc.toFixed(3),r.bigram_bpc.toFixed(3),r.bpc.toFixed(3)]),
    [["lm-test-hardware","Book scores"],["lm-check","Generation checks"]]);
  const bench=data.benchmark?.filter(r=>r.suite==="digits"&&r.filter==="none");
  if(bench?.length) section("Original classifier","Median time per batch of 64 unfiltered digits after warm-up, from image tensors to classifier scores. Device timings include synchronization. Inputs and weights start on the measured processor.",
    ["Backend","Batch (ms)","Images/s"],bench.map(r=>[r.label,r.median_ms.toFixed(3),number(Math.round(r.items_sec))]),[["benchmark","Timing samples"]]);
  const learned=data["bench-learning"]?.filter(r=>r.suite==="three_codecs");
  if(learned?.length) section("Three-codec classifier",
    "These timings include the learned filter and hidden activation. All implementations matched 10,240 reference scores exactly. We also trained from the same random weights for 148 updates. The video and CUDA runs finished with identical weights and optimizer state.",
    ["Backend","64 digits (ms)"],learned.map(r=>[r.label.replace("AV1 / H.264 / HEVC","Video"),r.median_ms.toFixed(3)]),
    [["bench-learning","Inference and training"]]);
  const blur=data.benchmark?.filter(r=>r.suite==="blur_frame");
  if(blur?.length) section("Filtering a frame",
    "For one 256 × 256 frame, AV1 restoration beat ordinary CUDA convolution and NumPy. A captured CUDA graph was fastest. The complete video classifier was slower than optimized CUDA.",
    ["Backend","Median (µs)"],blur.map(r=>[r.label,(r.median_ms*1000).toFixed(1)]),[["benchmark","Filter timings"]]);
  const overlap=data.overlap?.at(-1);
  if(overlap) section("Running the engines together",
    `Two H.264 jobs, AV1 filtering and FP16 matrix products completed ${overlap.concurrent_gain.toFixed(2)}× as fast when scheduled together. This measures independent work. A language model also has to wait for earlier layers.`,
    ["Scheduling","Median (ms)"],["all_serial","all"].map((k,i)=>[i?"Concurrent":"Serial",data.overlap.find(r=>r.label===k).median_ms.toFixed(2)]),
    [["overlap","Concurrency test"],["bench-learning","Training comparison"]]);
}

const commands=[
  ["Recognize a digit",()=>{location.hash="digits";}],
  ["Train a network",()=>{location.hash="train";}],
  ["Generate text",()=>{location.hash="text";$("prompt").focus();}],
  ["View results",()=>{location.hash="results";}],
  ["Next digit sample",()=>{location.hash="digits";sample(1);}],
  ["Clear drawing",()=>{location.hash="digits";$("clear").click();}],
  ["Change noise pattern",()=>{location.hash="digits";$("shuffle").click();}],
  ["Reset noise to zero",()=>{location.hash="digits";$("noise").value=0;$("noise").oninput();}]
];
let chosen=0;
function matches() {
  const filtered=commands.filter(([k])=>k.toLowerCase().includes($("query").value.toLowerCase().trim()));
  $("matches").replaceChildren(); chosen=0;
  if(!filtered.length) $("matches").append(cell("p","No commands found."));
  filtered.forEach(([label,fn],i)=>{
    const b=cell("button",label);
    b.onclick=()=>{ $("palette").close(); fn(); };
    b.classList.toggle("chosen",!i); $("matches").append(b);
  });
}
$("commands").onclick=()=>{ $("query").value=""; matches(); $("palette").showModal(); $("query").focus(); };
$("query").oninput=matches;
$("dismiss").onclick=()=>$("palette").close();
$("palette").onclick=e=>{ if(e.target===$("palette")) $("palette").close(); };
document.addEventListener("keydown",e=>{
  if ((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k") {
    e.preventDefault(); if($("palette").open) $("palette").close(); else $("commands").click();
  } else if($("palette").open && e.target===$("query")) {
    const list=[...$("matches").querySelectorAll("button")];
    if(e.key==="Enter") {e.preventDefault();list[chosen]?.click();}
    if(["ArrowDown","ArrowUp"].includes(e.key)&&list.length) {
      e.preventDefault();
      chosen=(chosen+list.length+(e.key==="ArrowDown"?1:-1))%list.length;
      list.forEach((b,i)=>b.classList.toggle("chosen",i===chosen));
      list[chosen].scrollIntoView({block:"nearest"});
    }
  }
});
async function init() {
  try {
    const info=state.info=await api("/info"), gpu=info.backend==="nvenc";
    $("backend").textContent=gpu?"Tower · RTX 4070 Ti":window.codecBrowser?"Browser · CPU":"NumPy · offline";
    $("backend").classList.toggle("ready",gpu);
    $("mode-line").textContent=gpu?"Tower · H.264 NVENC · HEVC / AV1 NVDEC · CUDA":"Offline NumPy reference · video engines off";
    $("filter-tag").textContent=gpu?"NVDEC":"NumPy";
    $("engine-tag").textContent=gpu?"H.264 NVENC":"NumPy";
    if(!gpu) {
      $("trace-help").textContent="Choose a square to inspect the calculated costs for this filtered digit. The hardware demo reads these values from NVENC.";
      $("cost-title").textContent="Cost";
    }
    if(!gpu) state.seed=8260;
    $("model").querySelector('[value="tricodec"]').disabled=!info.hevc;
    $("train").disabled=!gpu;
    displayLesson(info.evidence.lesson?.[0],false);
    if(gpu) {
      const select=$("language");
      for(const m of Object.values(info.stories.models).sort((a,b)=>b.parameters-a.parameters)){
        const size=(m.parameters/1e6).toFixed(1)+"M";
        select.add(new Option(`${size} · Hybrid`,m.hybrid),select.options.length-1);
        select.add(new Option(`${size} · All projections`,m.video),select.options.length-1);
      }
      select.value=info.stories.models[info.stories.default]?.hybrid||"text";
    }
    language();
    renderReport(info.evidence); configure();sample();
  } catch(e) { $("backend").textContent="Unavailable"; failure(e,init); }
}
init();
