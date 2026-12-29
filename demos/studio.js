"use strict";
// Presentation only. All probabilities, match weights and rankings come from Blood.
const $ = id => document.getElementById(id);
const stage = $("stage");
const data = Object.fromEntries(runs.map(r => [r.demo.id, r]));
const pages = [
  ["alarm", "Panic vs. harm", "Who gets help first?", "Five people wrote in. The loudest complaint drops from first to last when you change the question. Pick a line to read the original ticket.", alarm, "impact"],
  ["babel", "Lost in translation", "Two red notebooks. Which is yours?", "Four travelers lost something. Four strangers found something. Pick the right description for each traveler, then see what the model picked.", () => matchGame("babel")],
  ["ghost", "Missing listing", "One apartment is missing", "Three apartments have matching listings. The fourth has a convincing decoy. Choose a listing or call the bluff.", () => matchGame("ghost")],
  ["council", "The council", "Who’s on your side?", "Choose a speaker. Watch the argument rearrange itself around their position. One person wants to talk about something else.", council],
  ["who", "Switch partners", "Same six pets, different pairs", "Choose what counts as a match, then pick a pet. How much does the model care about who they are versus what they’re doing?", pets, "what"],
  ["twins", "Secret twins", "Can you see past the eggs?", "Three old sayings and three modern paraphrases. Pick the advice hiding behind each image.", () => matchGame("twins")],
  ["time", "The pearl", "Can you beat the model?", "Reconstruct a dive from six shuffled notes. Pick the events in order. You and Weave get one point for every pair in the right order.", timeline],
  ["domino", "The blackout", "Did the cats melt the ice cream?", "Pick an event to investigate what it caused. Compare both directions, even when neither score is convincing.", blackout]
];
const percent = x => x > .999 ? ">99.9%" : x < .001 ? "<0.1%" : (100*x).toFixed(1)+"%";
const best = a => a.indexOf(Math.max(...a));
function el(parent, type, text, cls) {
  const node = document.createElement(type);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  parent.append(node);
  return node;
}
function button(parent, text, action, cls="choice", selected) {
  const b = el(parent, "button", text, cls);
  b.type = "button";
  if (selected != null) b.setAttribute("aria-pressed", selected);
  b.onclick = () => {
    const pos = [...stage.querySelectorAll("button")].indexOf(b);
    action();
    if (!b.isConnected) stage.querySelectorAll("button")[pos]?.focus({preventScroll:true});
  };
  return b;
}
function picker(labels, selected, act) {
  const box = el(stage, "div", null, "switch");
  labels.forEach((s,i) => button(box,s,()=>act(i),"",i===selected));
}
function note(title, body, detail) {
  const box = el(stage, "div", null, "readout");
  box.setAttribute("role","status");
  el(box,"div",title,"tag");
  el(box,"blockquote",body);
  if (detail) el(box,"p",detail);
}
function row(text, score) {
  const line = el(stage,"div",null,"line");
  el(line,"span",text);
  el(line,"b",score);
}
function alarm(selected = 0) {
  const a = data.alarm, b = data.impact;
  const labels = ["Logo","Invoices","Projector","Charges","Emoji"];
  const colors = ["#bd361c","#136b67","#673dbb","#1756a0","#935a0b"];
  const left = a.result.ranking, right = b.result.ranking;
  stage.replaceChildren();
  const label = el(stage,"div",null,"label");
  el(label,"span","Panic"); el(label,"span","Harm");
  const chart = el(stage,"div",null,"ranks");
  function column(order) {
    const col=el(chart,"div");
    order.forEach((id,i)=>{
      const btn = button(col,null,()=>alarm(id),"",id===selected);
      btn.style.setProperty("--c",colors[id]);
      el(btn,"b",i+1); el(btn,"span",labels[id]);
    });
  }
  column(left);
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg");
  svg.setAttribute("viewBox","0 0 500 250");
  svg.setAttribute("preserveAspectRatio","none");
  svg.setAttribute("aria-hidden","true");
  chart.append(svg);
  for (const id of [...left.filter(i=>i!==selected),selected]) {
    const path=document.createElementNS(ns,"path");
    const from=25+left.indexOf(id)*50, to=25+right.indexOf(id)*50;
    path.setAttribute("d",`M8 ${from} C235 ${from} 265 ${to} 492 ${to}`);
    path.style.setProperty("--c",colors[id]);
    if(id===selected) path.setAttribute("class","active");
    path.onclick=()=>alarm(id); svg.append(path);
  }
  column(right);
  const rival=selected===0?3:0;
  note(`Panic #${left.indexOf(selected)+1} → Harm #${right.indexOf(selected)+1}`,
    `“${a.demo.items[selected]}”`, `Against the ${labels[rival].toLowerCase()} ticket, this one scores ${percent(a.result.probabilities[selected][rival])} for sounding more panicked and ${percent(b.result.probabilities[selected][rival])} for doing more harm.`);
}
const answers={
  babel:[2,3,1,0], ghost:[2,1,4,0], twins:[2,0,1]
};
function matchGame(id, i=0, guesses=[]) {
  const {demo:d,result:r}=data[id], count=answers[id].length;
  const options=d.items.slice(count);
  let weights=id==="twins"?r.probabilities[i].slice(count):r.probabilities[i].slice();
  if(id==="ghost"){options.push("No matching listing");weights.push(r.unmatched[i]);}
  const pick=best(weights), answered=guesses[i]!=null, correct=answers[id][i];
  stage.replaceChildren();
  picker(answers[id].map((_,j)=>`${id==="twins"?"Saying":id==="ghost"?"Renter":"Traveler"} ${j+1}${guesses[j]!=null?" ✓":""}`),i,j=>matchGame(id,j,guesses));
  note("Find the match",d.items[i]);
  options.forEach((item,j)=>{
    const b=button(stage,item,()=>{if(!answered){guesses[i]=j;matchGame(id,i,guesses);}},"choice",guesses[i]===j);
    if(answered){
      b.disabled=true;
      el(b,"b",`${j===pick?"Weave · ":""}${percent(weights[j])}`);
    }
  });
  if(answered) {
    const k=guesses.filter((x,j)=>x===answers[id][j]).length;
    const next=answers[id].findIndex((_,j)=>guesses[j]==null);
    note(`You: ${k} / ${count} · ${guesses[i]===correct?"Correct":"Missed"}`,
      `Answer: ${options[correct]}`,pick===correct?"Weave picked the same answer as the key.":`Weave picked “${options[pick]}” ${id==="ghost"&&i===2?"The decoy is short a bedroom and costs less.":""}`);
    if(next>=0)button(stage,"Next match →",()=>matchGame(id,next,guesses),"primary");
  }
}
function council(i=0) {
  const {demo:d,result:r}=data.council;
  stage.replaceChildren();
  picker(["A","B","C","D","E"].map(x=>"Speaker "+x),i,council);
  note("Selected speaker",d.items[i]);
  d.items.forEach((s,j)=>{
    if(i===j)return;
    const p=r.probabilities[i].slice(j*3,j*3+3), k=best(p);
    row(`${"ABCDE"[j]} · ${s}`,`${["Agrees","Opposes","Unrelated"][k]} · ${percent(p[k])}`);
  });
}
function pets(mode=0,i=0) {
  const {demo:d,result:r}=mode?data.what:data.who;
  stage.replaceChildren();
  picker(["Same species","Same activity"],mode,m=>pets(m,i));
  picker(["Cat","Dog","Rabbit"],i,j=>pets(mode,j));
  note("Find a partner",d.items[i]);
  const p=r.probabilities[i].slice(-3);
  d.items.slice(3).forEach((s,j)=>row(s,`${j===best(p)?"Top pick · ":""}${percent(p[j])}`));
}
function timeline(seq=[]) {
  const {demo:d,result:r}=data.time, key=[3,4,1,5,2,0], done=seq.length===key.length;
  stage.replaceChildren();
  function score(order) {
    return order.reduce((s,k,i)=>s+order.slice(i+1).filter(j=>key.indexOf(k)<key.indexOf(j)).length,0);
  }
  if(done){
    note(`You ${score(seq)}/15 · Weave ${score(r.ranking)}/15`,"The diver has to surface before showing the pearl.",
      `Weave gave the reverse order ${percent(r.probabilities[0][2])}. Its last two events are almost a coin toss.`);
    key.forEach((k,i)=>row(`${i+1}. ${d.items[k]}`,`You #${seq.indexOf(k)+1} · Weave #${r.ranking.indexOf(k)+1}`));
    return;
  }
  el(stage,"div",`Choose event ${seq.length+1} of 6`,"label");
  d.items.forEach((s,i)=>{
    const at=seq.indexOf(i);
    const b=button(stage,null,()=>timeline([...seq,i]),"choice",at>=0);
    el(b,"span",at>=0?at+1:"·","tag");el(b,"span",s);
    b.disabled=at>=0;
  });
  if(seq.length)button(stage,"Undo last pick",()=>timeline(seq.slice(0,-1)),"primary");
}
function blackout(i=2) {
  const {demo:d,result:r}=data.domino;
  stage.replaceChildren();
  picker(["Freezer","Cats","Pipe","Ice cream","Breaker"],i,blackout);
  note("Possible cause",d.items[i],"The first score reads from this event to the one below. The second reverses the arrow.");
  d.items.forEach((s,j)=>{if(i!==j)row(s,`→ ${percent(r.probabilities[i][j])}  ·  ← ${percent(r.probabilities[j][i])}`);});
  el(stage,"p","Reality check: in our story the pipe floods the fuse box, the breaker trips, the freezer loses power and the ice cream melts. Weave gives even the direct links low scores.");
}
function show() {
  const i=Math.max(0,pages.findIndex(p=>"#"+p[0]===location.hash));
  const [id,,heading,intro,render,other]=pages[i], next=pages[(i+1)%pages.length];
  $("chapters").replaceChildren();
  pages.forEach(([key,label],j)=>{
    const a=el($("chapters"),"a"); a.href="#"+key;
    el(a,"small",String(j+1).padStart(2,"0"));el(a,"span",label);
    if(i===j)a.setAttribute("aria-current","page");
    a.onclick=()=>$("menu").setAttribute("aria-expanded","false");
  });
  $("index").textContent=`Experiment ${i+1} / ${pages.length}   ·   ${data[id].demo.verb}`;
  $("title").textContent=heading; $("intro").textContent=intro;
  $("next").href="#"+next[0]; $("next").textContent=`${next[1]} →`;
  $("reset").onclick=()=>render();
  $("records").replaceChildren(); $("source").open=false;
  for(const key of [id,other].filter(Boolean)) {
    const run=data[key], r=run.result;
    el($("records"),"p",run.demo.criterion);
    el($("records"),"p",`${r.device.toUpperCase()} · ${r.mode} · ${r.tokens} tokens · ${r.forward_seconds.toFixed(2)} s forward.`);
    el($("records"),"pre",JSON.stringify(run,null,2));
  }
  render(); window.scrollTo(0,0);
}
$("menu").onclick=()=>$("menu").setAttribute("aria-expanded",$("menu").getAttribute("aria-expanded")!=="true");
window.addEventListener("hashchange",show);
show();
