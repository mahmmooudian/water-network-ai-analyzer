"use strict";
const $=id=>document.getElementById(id);
const q=(s,r=document)=>r.querySelector(s);
const qa=(s,r=document)=>[...r.querySelectorAll(s)];
const icons={
 sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
 moon:'<path d="M20.8 14.5A9 9 0 0 1 9.5 3.2a9 9 0 1 0 11.3 11.3Z"/>',
 network:'<circle cx="5" cy="5" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="12" cy="18" r="2"/><path d="m7 6 10 0M6 7l5 9m7-8-5 8"/>',
 chart:'<path d="M4 4v16h16M7 15l4-5 4 3 5-7"/><circle cx="20" cy="6" r="1"/>',
 layers:'<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
 shield:'<path d="M12 3 4 6v6c0 5 4 8 8 9 4-1 8-4 8-9V6l-8-3Z"/><path d="m8.5 12 2.1 2.1 4.9-5"/>',
 info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8v.1"/>',
 download:'<path d="M12 3v12m-4-4 4 4 4-4M5 16v4h14v-4"/>',
 gauge:'<path d="M5 18a9 9 0 1 1 14 0H5Z"/><path d="m12 14 4-5M8 10l1 1m6-4v1"/>',
 drop:'<path d="M12 3C10 7 5 11 5 15a7 7 0 1 0 14 0c0-4-5-8-7-12Z"/><path d="M8 16c0 2 2 3 3 3"/>',
 play:'<path d="m9 5 11 7-11 7Z" fill="currentColor" stroke="none"/>',
 pause:'<path d="M9 5v14m6-14v14" stroke-width="3"/>',
 back:'<path d="M7 5v14m11-14-9 7 9 7Z"/>',
 forward:'<path d="M17 5v14M6 5l9 7-9 7Z"/>',
 expand:'<path d="M4 9V4h5m6 0h5v5M4 15v5h5m11-5v5h-5"/>',
 node:'<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/>',
 pipe:'<path d="M4 9h16v6H4zM4 7v10m16-10v10"/>',
 pump:'<circle cx="12" cy="12" r="8"/><path d="m9 7 8 5-8 5Z"/>',
 valve:'<path d="m4 6 8 6-8 6V6Zm16 0-8 6 8 6V6Z"/>',
 tank:'<path d="M6 5h12v14H6zM6 9h12m-9 6h6"/>',
 reservoir:'<path d="M3 5h18v14H3zM5 12c3-3 4 3 7 0s4 3 7 0"/>'
};
function ico(name){return '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24">'+(icons[name]||icons.info)+'</svg>'}
function mountIcons(root=document){qa("[data-icon]",root).forEach(e=>e.innerHTML=ico(e.dataset.icon))}
const esc=v=>String(v??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
const num=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):"—";
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const state={catalog:null,research:null,current:null,cache:new Map(),view:"network",hour:0,selected:"J-08",layer:"pressure",play:null,zoom:1,tx:0,ty:0,request:null,compToken:0,inspector:"readings",metric:"",compareAsset:"J-08",compareMetric:"",registerPage:0};
const labelMap={network:"Monitoring",compare:"Scenario comparison",models:"Model benchmark",evidence:"Evidence & QA"};
const typeLabel={junction:"Junction",reservoir:"Reservoir",tank:"Storage tank",pipe:"Pipe",pump:"Pump",valve:"Valve"};
const familyLabel={pressure_mean:"Pressure mean",head_mean:"Head mean",harmonic_head:"Harmonic interpolation",ridge_residual:"Ridge residual",mlp:"MLP",gcn:"GCN",sage:"GraphSAGE",sage_harmonic:"GraphSAGE + harmonic",reference:"Reference",phase2_family:"Phase 2 family",selected:"Phase 3 selected"};
const nameFor=k=>familyLabel[k]||k.replaceAll("_"," ");
const names=s=>s.nodes.map(n=>n.id);
const nodeIndex=(s,id)=>s.nodes.findIndex(n=>n.id===id);
const statisticsCache=new WeakMap();
function stats(s){if(statisticsCache.has(s))return statisticsCache.get(s);const ix=s.nodes.flatMap((n,i)=>n.kind==="junction"?[i]:[]);const value={pressure:s.pressure_m.map(r=>avg(ix.map(i=>r[i]))),demand:s.demand_lps.map(r=>ix.reduce((t,i)=>t+r[i],0)),min:s.pressure_m.map(r=>ix.reduce((v,i)=>Math.min(v,r[i]),Infinity)),max:s.pressure_m.map(r=>ix.reduce((v,i)=>Math.max(v,r[i]),-Infinity))};statisticsCache.set(s,value);return value}
function asset(s,id){let i=s.nodes.findIndex(n=>n.id===id);return i>=0?{item:s.nodes[i],index:i,isNode:true}:{item:s.links.find(l=>l.id===id),index:s.links.findIndex(l=>l.id===id),isNode:false}}
function selectOptions(el,items,label=x=>x.title,value=x=>x.id){el.replaceChildren();for(const x of items){let o=document.createElement("option");o.value=value(x);o.textContent=label(x);el.append(o)}}
async function get(path,signal){if(window.WATER_PREVIEW){if(signal?.aborted)throw new DOMException("Aborted","AbortError");if(Object.hasOwn(window.WATER_PREVIEW,path))return structuredClone(window.WATER_PREVIEW[path]);throw new Error("Unknown offline preview data");}const r=await fetch(path,{signal,cache:"no-store"});if(!r.ok)throw new Error("Unable to read local evidence ("+r.status+").");return r.json()}
async function scenario(id,signal){if(state.cache.has(id))return state.cache.get(id);const s=await get("/api/v1/scenarios/"+encodeURIComponent(id),signal);state.cache.set(id,s);return s}
function previewCsv(s){const lines=[["scenario_id","time_h","asset_id","asset_type","pressure_m","head_m","demand_lps","flow_lps","link_status","evidence_status"]];s.times_h.forEach((h,i)=>{s.nodes.forEach((n,j)=>lines.push([s.id,h,n.id,n.kind,s.pressure_m[i][j],s.head_m[i][j],s.demand_lps[i][j],"","",s.evidence_status]));s.links.forEach((l,j)=>lines.push([s.id,h,l.id,l.kind,"","","",s.flow_lps[i][j],s.link_status[i][j],s.evidence_status]))});return "data:text/csv;charset=utf-8,"+encodeURIComponent(lines.map(r=>r.map(v=>String(v)).join(",")).join("\n"))}
function showError(e){if(e.name==="AbortError")return;pause();$("loading").hidden=true;$("error").hidden=false;$("error-text").textContent=e.message||"Unable to load the local workspace.";qa(".view").forEach(v=>v.hidden=true)}
async function init(){try{$("error").hidden=true;$("loading").hidden=false;[state.catalog,state.research]=await Promise.all([get("/api/v1/catalog"),get("/api/v1/research")]);for(const id of ["scenario","compare-a","compare-b"])selectOptions($(id),state.catalog.scenarios);$("compare-b").value="evening-profile";await changeScenario("day-profile");setView("network");$("loading").hidden=true}catch(e){showError(e)}}
async function changeScenario(id){
 pause();if(state.request)state.request.abort();state.request=new AbortController();
 const req=state.request;
 try{const s=await scenario(id,req.signal);if(req!==state.request)return;state.current=s;state.hour=Math.min(state.hour,s.times_h.length-1);if(!asset(s,state.selected).item)state.selected=s.nodes[0].id;
 state.registerPage=0;$("scenario").value=id;$("export").href="/api/v1/export/"+encodeURIComponent(id)+".csv";if(window.WATER_PREVIEW){$("export").href=previewCsv(s);$("export").download=id+"-synthetic.csv";}
 $("timeline-slider").max=s.times_h.length-1;const assets=[...s.nodes,...s.links];selectOptions($("asset-picker"),assets,x=>x.id+" · "+typeLabel[x.kind]);$("asset-picker").value=state.selected;
 $("error").hidden=true;$("loading").hidden=true;
 if(state.view==="network"){$("view-network").hidden=false;renderNetwork()}
 }catch(e){if(req===state.request)showError(e)}
}
function setView(v){if(!Object.hasOwn(labelMap,v))return;pause();state.view=v;qa(".view").forEach(el=>el.hidden=el.id!=="view-"+v);qa(".nav-button").forEach(b=>{const active=b.dataset.view===v;b.classList.toggle("active",active);b.setAttribute("aria-current",active?"page":"false")});$("breadcrumb").textContent=labelMap[v];$("loading").hidden=true;$("error").hidden=true;
 if(v==="network"&&state.current)renderNetwork();if(v==="compare")renderCompare();if(v==="models"){configureModels();renderModels()}if(v==="evidence")renderEvidence();window.scrollTo({top:0,behavior:"instant"});
}
function pause(){if(state.play)clearInterval(state.play);state.play=null;$("play").innerHTML=ico("play");$("play").setAttribute("aria-label","Play replay")}
function togglePlay(){if(state.play){pause();return}if(state.hour>=state.current.times_h.length-1)state.hour=0;renderNetwork();$("play").innerHTML=ico("pause");$("play").setAttribute("aria-label","Pause replay");state.play=setInterval(()=>{if(state.hour>=state.current.times_h.length-1){pause();return}state.hour++;renderNetwork()},Number($("speed").value))}
function step(v){pause();state.hour=Math.max(0,Math.min(state.current.times_h.length-1,state.hour+v));renderNetwork()}
function selectAsset(id,focus=false){if(!asset(state.current,id).item)return;state.selected=id;state.metric="";$("asset-picker").value=id;renderGraph();renderAsset();renderRegister();if(focus){const e=qa("[data-asset]",$("network-svg")).find(x=>x.dataset.asset===id);e?.focus()}}
function lerp(a,b,t){return "rgb("+a.map((v,i)=>Math.round(v+(b[i]-v)*t)).join(",")+")"}
const darkTheme=()=>document.documentElement.dataset.theme==="dark";
function pressureColor(p){let t=Math.min(1,Math.max(0,p/60));const [low,mid,high]=darkTheme()?[[244,194,119],[98,199,183],[104,167,239]]:[[241,212,155],[131,183,186],[35,92,130]];return t<.5?lerp(low,mid,t*2):lerp(mid,high,(t-.5)*2)}
function flowColor(p,max){const [low,high]=darkTheme()?[[124,148,162],[112,186,249]]:[[185,203,211],[35,92,130]];return lerp(low,high,Math.min(1,Math.abs(p)/(max||1)))}
function transformMap(){const g=$("map-transform");if(g)g.setAttribute("transform",`translate(${state.tx} ${state.ty}) scale(${state.zoom})`);$("map-zoom-value").textContent=Math.round(state.zoom*100)+"%"}
function zoomBy(factor){const before=state.zoom,next=Math.max(.8,Math.min(2.7,before*factor));const ratio=next/before;state.tx=450-(450-state.tx)*ratio;state.ty=255-(255-state.ty)*ratio;state.zoom=next;transformMap()}
function renderGraph(){
 const s=state.current, h=state.hour, map=$("network-svg"), nodes=new Map(s.nodes.map(n=>[n.id,n]));const flowMax=s.flow_lps.reduce((peak,row)=>row.reduce((p,v)=>Math.max(p,Math.abs(v)),peak),1);
 const selected=state.selected,showLabels=$("map-labels").checked,showValues=$("map-values").checked,showDirection=$("map-direction").checked;
 const jx=s.nodes.flatMap((n,i)=>n.kind==="junction"?[i]:[]);
 const layerMax=state.layer==="head"?Math.max(1,...s.head_m.flatMap(r=>jx.map(i=>Math.max(0,r[i])))):state.layer==="demand"?Math.max(.01,...s.demand_lps.flatMap(r=>jx.map(i=>Math.max(0,r[i])))):60;
 const layerMetric=state.layer==="head"?"head_m":state.layer==="demand"?"demand_lps":"pressure_m";
 let html='<defs><pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M24 0H0V24" fill="none" stroke="var(--map-grid)" stroke-width=".75"/></pattern></defs><rect width="900" height="510" fill="url(#grid)"/><g id="map-transform">';
 s.links.forEach((l,i)=>{let a=nodes.get(l.source),b=nodes.get(l.target),v=s.flow_lps[h][i],isSelected=l.id===selected;
  let col=state.layer==="flow"?flowColor(v,flowMax):l.kind==="pump"?"var(--pump-line)":l.kind==="valve"?"var(--valve-line)":"var(--pipe-line)";
  if(isSelected)col="var(--selected)";
  const width=isSelected?5:state.layer==="flow"?2+3*Math.abs(v)/flowMax:l.kind==="pipe"?2.5:3.4;
  const midX=(a.x+b.x)/2,midY=(a.y+b.y)/2;
  html+=`<g class="map-edge" tabindex="0" role="button" data-asset="${esc(l.id)}" aria-label="${esc(l.id+" "+typeLabel[l.kind]+", flow "+num(v,2)+" litres per second")}" aria-pressed="${isSelected}"><title>${esc(l.id+" · "+num(v,2)+" L/s")}</title><path class="hit" d="M${a.x} ${a.y}L${b.x} ${b.y}"/><path class="edge-visible" d="M${a.x} ${a.y}L${b.x} ${b.y}" stroke-linecap="round" fill="none" stroke="${col}" stroke-width="${width}"/>`;
  if(showDirection&&Math.abs(v)>.01&&l.kind==="pipe"){const ang=Math.atan2(b.y-a.y,b.x-a.x)*180/Math.PI+(v<0?180:0);html+=`<path d="M-4 -3L4 0L-4 3Z" transform="translate(${midX} ${midY}) rotate(${ang})" fill="${col}"/>`;}
  if(l.kind==="pump")html+=`<circle cx="${midX}" cy="${midY}" r="12" fill="var(--pump-fill)" stroke="${col}" stroke-width="2"/><path d="M${midX-4} ${midY-6}L${midX+6} ${midY}L${midX-4} ${midY+6}Z" fill="${col}"/>${showLabels?`<text x="${midX}" y="${midY-17}" text-anchor="middle" class="map-label">${l.id}</text>`:""}`;
  if(l.kind==="valve")html+=`<rect x="${midX-10}" y="${midY-10}" width="20" height="20" rx="4" fill="var(--valve-fill)" stroke="${col}" stroke-width="1.5"/><path d="M${midX-6} ${midY-5}L${midX+6} ${midY+5}V${midY-5}L${midX-6} ${midY+5}Z" fill="${col}"/>${showLabels?`<text x="${midX+16}" y="${midY+3}" class="map-label">${l.id}</text>`:""}`;
  if(showValues&&state.layer==="flow")html+=`<text x="${midX+(l.kind==="pipe"?0:19)}" y="${midY-9}" text-anchor="${l.kind==="pipe"?"middle":"start"}" class="map-value">${num(v,1)} L/s</text>`;
  if(showLabels&&isSelected&&l.kind==="pipe"&&!(showValues&&state.layer==="flow"))html+=`<text x="${midX+10}" y="${midY-7}" class="map-label selected-label">${l.id}</text>`;
  html+="</g>";
 });
 s.nodes.forEach((n,i)=>{const isSelected=n.id===selected,p=s.pressure_m[h][i],lv=s[layerMetric][h][i];let color=n.kind==="junction"?(["pressure","head","demand"].includes(state.layer)?pressureColor(lv/layerMax*60):"var(--junction-fill)"):n.kind==="reservoir"?"var(--reservoir-fill)":"var(--tank-fill)";
 const label=n.kind==="junction"&&["head","demand","pressure"].includes(state.layer)?num(lv,1)+(state.layer==="demand"?" L/s":" m")+" "+state.layer:typeLabel[n.kind];
 html+=`<g class="map-node" tabindex="0" role="button" data-asset="${esc(n.id)}" aria-label="${esc(n.id+" "+label)}" aria-pressed="${isSelected}"><title>${esc(n.id+" · "+label)}</title>`;
 html+=`<circle cx="${n.x}" cy="${n.y}" r="18" fill="transparent"/>`;
 if(isSelected)html+=`<circle cx="${n.x}" cy="${n.y}" r="18" fill="var(--selection-fill)" stroke="var(--selected)" stroke-width="1.5"/>`;
 if(n.kind==="junction")html+=`<circle class="node-shape" cx="${n.x}" cy="${n.y}" r="9.5" fill="${color}" stroke="${isSelected?"var(--selected-stroke)":"var(--node-outline)"}" stroke-width="2.4"/>`;
 else if(n.kind==="reservoir")html+=`<rect class="node-shape" x="${n.x-13}" y="${n.y-13}" width="26" height="26" rx="4" fill="${color}" stroke="var(--equipment-stroke)" stroke-width="2"/><path d="M${n.x-9} ${n.y+1}q4 -4 8 0t9 0" stroke="var(--equipment-stroke)" fill="none" stroke-width="2"/>`;
 else html+=`<path class="node-shape" d="M${n.x} ${n.y-14}L${n.x+14} ${n.y}L${n.x} ${n.y+14}L${n.x-14} ${n.y}Z" fill="${color}" stroke="var(--equipment-stroke)" stroke-width="2"/>`;
 if(showLabels)html+=`<text x="${n.x}" y="${n.y+23}" text-anchor="middle" class="map-label ${isSelected?"selected-label":""}">${n.id}</text>`;
 if(showValues&&n.kind==="junction"&&["pressure","head","demand"].includes(state.layer))html+=`<text x="${n.x}" y="${n.y+(showLabels?36:23)}" text-anchor="middle" class="map-value">${num(lv,1)} ${state.layer==="demand"?"L/s":"m"}</text>`;
 html+="</g>";
 });
 map.innerHTML=html+"</g>";transformMap();
 $("metric-legend").innerHTML=["pressure","head","demand"].includes(state.layer)?'<span>0</span><span class="ramp"></span><span>'+num(layerMax,1)+' '+(state.layer==="demand"?"L/s":"m")+' · junction scale</span>':state.layer==="flow"?'<span>0</span><span class="ramp flow"></span><span>'+num(flowMax,0)+' L/s · magnitude; labels signed</span>':'<span>Asset classes · no condition ranking</span>';
 qa("[data-layer]").forEach(b=>{b.classList.toggle("active",b.dataset.layer===state.layer);b.setAttribute("aria-pressed",String(b.dataset.layer===state.layer))});
}
function lineChart(svg,series,{width=360,height=165,unit="m",marker=null,tickCount=4}={}){
 const max=Math.max(...series.flatMap(s=>s.data)),min=Math.min(...series.flatMap(s=>s.data));const span=Math.max(max-min,Math.abs(max)*.04,.1);
 const lo=min-span*.10,hi=max+span*.12;const inset={l:width<500?40:52,r:15,t:12,b:29};const w=width-inset.l-inset.r,H=height-inset.t-inset.b;
 const x=i=>inset.l+i*w/Math.max(1,series[0].data.length-1),y=v=>inset.t+(hi-v)/(hi-lo)*H;
 const precision=Math.max(1,Math.min(4,Math.ceil(-Math.log10((hi-lo)/tickCount))+1));
 let html='';for(let i=0;i<=tickCount;i++){let v=lo+(hi-lo)*i/tickCount,Y=y(v);html+=`<path d="M${inset.l} ${Y}H${width-inset.r}" stroke="var(--chart-grid)" stroke-dasharray="3 4"/><text x="${inset.l-7}" y="${Y+3}" font-size="9" text-anchor="end" fill="var(--chart-label)">${num(v,precision)}</text>`}
 for(let i=0;i<5;i++){let k=Math.round(i*(series[0].data.length-1)/4);html+=`<text x="${x(k)}" y="${height-9}" font-size="9" text-anchor="middle" fill="var(--chart-label)">${k}h</text>`}
 if(marker!==null)html+=`<path d="M${x(marker)} ${inset.t}V${height-inset.b}" stroke="var(--chart-marker)" stroke-width="1.2" stroke-dasharray="4 3"/>`;
 for(const s of series){let path=s.data.map((v,i)=>(i===0?"M":"L")+x(i)+" "+y(v)).join(" ");html+=`<path d="${path}" stroke="${s.color}" stroke-width="2.1" stroke-dasharray="${s.dash||"none"}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`;if(marker!==null)html+=`<circle cx="${x(marker)}" cy="${y(s.data[marker])}" r="4" fill="${s.color}" stroke="var(--surface)" stroke-width="1.5"/>`}
 svg.setAttribute("viewBox",`0 0 ${width} ${height}`);svg.innerHTML=html;
}
function metricOptions(a){
 if(!a.isNode)return [{id:"flow_lps",title:"Signed simulated flow",unit:"L/s"}];
 const basic=[{id:"head_m",title:"Hydraulic head",unit:"m"},{id:"demand_lps",title:"Net simulated demand",unit:"L/s"}];
 if(a.item.kind==="reservoir")return basic;
 return [{id:"pressure_m",title:a.item.kind==="tank"?"Water level / pressure head":"Pressure head",unit:"m"},...basic];
}
function metricSeries(s,a,m){return s[m].map(row=>row[a.index])}
function assetCSV(s,a,series){
 const n=a.item,lines=[["scenario_id","time_h","asset_id","asset_type",...series.map(m=>m.id),...(a.isNode?[]:["link_status"]),"evidence_status"]];
 s.times_h.forEach((h,i)=>lines.push([s.id,h,n.id,n.kind,...series.map(m=>s[m.id][i][a.index]),...(a.isNode?[]:[s.link_status[i][a.index]]),s.evidence_status]));
 return "data:text/csv;charset=utf-8,"+encodeURIComponent(lines.map(r=>r.join(",")).join("\n"));
}
const statusName={0:"Closed",1:"Open",2:"Active"};
function renderAsset(){
 const s=state.current,h=state.hour,a=asset(s,state.selected),{item:n,index:i,isNode}=a;if(!n)return;
 $("inspector-source").textContent="Data source: "+s.simulator;
 const opts=metricOptions(a);
 if(!opts.some(m=>m.id===state.metric))state.metric=opts[0].id;
 const m=opts.find(x=>x.id===state.metric),data=metricSeries(s,a,m.id),value=data[h],icon=isNode?(n.kind==="junction"?"node":n.kind):n.kind;
 const select=$("asset-metric");
 if([...select.options].map(x=>x.value).join("|")!==opts.map(x=>x.id).join("|"))selectOptions(select,opts);
 select.value=m.id;$("asset-export").href=assetCSV(s,a,opts);$("asset-export").download=s.id+"-"+n.id+"-synthetic.csv";
 const links=isNode?s.links.filter(l=>l.source===n.id||l.target===n.id):[];
 $("asset-card").innerHTML=`<div class="asset-id"><div class="asset-avatar">${ico(icon)}</div><div><h3>${esc(n.id)}</h3><p>${esc(n.name)} · hour ${h}</p></div><span class="asset-kind">${esc(typeLabel[n.kind])}</span></div><div class="asset-detail"><div class="asset-main"><span>${esc(m.title)}</span><strong id="asset-value">${num(value)}</strong><small>${esc(m.unit)}</small></div></div>`;
 const statsRows=[["Minimum",num(Math.min(...data),3)+" "+m.unit],["Mean",num(avg(data),3)+" "+m.unit],["Maximum",num(Math.max(...data),3)+" "+m.unit],["Std. deviation",num(Math.sqrt(avg(data.map(v=>(v-avg(data))**2))),3)+" "+m.unit],["Samples",data.length+" / "+s.times_h.length]];
 const readingRows=isNode?[["Hydraulic head",num(s.head_m[h][i])+" m"],["Pressure head",num(s.pressure_m[h][i])+" m"],["Net demand",num(s.demand_lps[h][i])+" L/s"],["Elevation",n.elevation_m===null?"Not applicable":num(n.elevation_m)+" m"],["Connected links",String(links.length)]]:[["From",n.source],["To",n.target],["Simulated state",statusName[s.link_status[h][i]]||"Unavailable"],["Flow convention","Source → target"]];
 let html="";
 if(state.inspector==="connections"){
   if(isNode)html='<div class="connection-list">'+links.map(l=>{const j=s.links.findIndex(x=>x.id===l.id),other=l.source===n.id?l.target:l.source;return `<div class="connection-row"><button data-asset-link="${esc(l.id)}">${esc(l.id)}</button><span>${esc(other)}</span><b>${num(s.flow_lps[h][j])} L/s</b></div>`}).join("")+'</div><p class="inspector-caption">Signed link flow, source-to-target convention.</p>';
   else html='<div class="connection-list">'+[n.source,n.target].map((id,j)=>`<div class="connection-row"><button data-asset-link="${esc(id)}">${esc(id)}</button><span>${j?"Target":"Source"}</span><b>${num(s.head_m[h][nodeIndex(s,id)])} m</b></div>`).join("")+'</div><p class="inspector-caption">Endpoint hydraulic head at the replay hour.</p>';
 }else html=(state.inspector==="statistics"?statsRows:readingRows).map(([k,v])=>`<div class="asset-stat"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
 $("asset-extra").innerHTML=html;
 qa("[data-inspector]").forEach(b=>{b.classList.toggle("active",b.dataset.inspector===state.inspector);b.setAttribute("aria-pressed",String(b.dataset.inspector===state.inspector))});
 $("asset-chart-title").textContent=m.title+" history";$("asset-chart-unit").textContent=m.unit;
 lineChart($("asset-chart"),[{data,color:"var(--series-a)"}],{width:340,height:154,unit:m.unit,marker:h});
}
function histogram(svg,values){
 const lo=Math.min(...values),hi=Math.max(...values),span=Math.max(hi-lo,.0001),bins=Array(5).fill(0);
 values.forEach(v=>bins[Math.min(4,Math.floor((v-lo)/span*5))]++);
 const w=460,h=175,L=30,R=12,T=15,B=38,bw=(w-L-R)/5,top=Math.max(1,...bins);
 let html="";for(let i=0;i<5;i++){const x=L+i*bw,y=T+(top-bins[i])/top*(h-T-B);html+=`<rect x="${x+4}" y="${y}" width="${bw-8}" height="${h-B-y}" fill="var(--bar-fill)"/><text x="${x+bw/2}" y="${y-4}" text-anchor="middle" font-size="10" fill="var(--chart-label)">${bins[i]}</text><text x="${x+bw/2}" y="${h-B+14}" text-anchor="middle" font-size="9" fill="var(--chart-label)">${num(lo+i*span/5,1)}–${num(lo+(i+1)*span/5,1)}</text>`;}
 html+=`<path d="M${L} ${h-B}H${w-R}" stroke="var(--chart-grid)"/><text x="${w/2}" y="${h-6}" text-anchor="middle" font-size="10" fill="var(--chart-label)">Pressure head (m)</text>`;svg.setAttribute("viewBox",`0 0 ${w} ${h}`);svg.innerHTML=html;
}
function renderAnalytics(s,st,h){
 const nodes=s.nodes.flatMap((n,i)=>n.kind==="junction"?[i]:[]),v=nodes.map(i=>s.pressure_m[h][i]),sorted=[...v].sort((a,b)=>a-b),median=(sorted[Math.floor((sorted.length-1)/2)]+sorted[Math.ceil((sorted.length-1)/2)])/2;
 const width=window.innerWidth<=680?355:460;
 lineChart($("network-chart"),[{data:st.min,color:"var(--series-c)",dash:"4 4"},{data:st.max,color:"var(--series-c)",dash:"4 4"},{data:st.pressure,color:"var(--series-a)"}],{width,height:180,marker:h});
 lineChart($("demand-chart"),[{data:st.demand,color:"var(--series-b)"}],{width,height:180,unit:"L/s",marker:h});
 histogram($("distribution-chart"),v);
 $("analysis-hour").textContent=String(s.times_h[h]).padStart(2,"0")+":00";
 $("pressure-spread").textContent="Current spread: "+num(st.max[h]-st.min[h],2)+" m";
 $("demand-summary").textContent="Sample mean: "+num(avg(st.demand),2)+" L/s";
 $("distribution-count").textContent=nodes.length+" junctions";
 $("distribution-summary").textContent="Median: "+num(median,2)+" m";
 const counts={};s.link_status[h].forEach(k=>counts[k]=(counts[k]||0)+1);
 const entries=[["Min junction pressure",num(st.min[h],2)+" m"],["Max junction pressure",num(st.max[h],2)+" m"],["Open links (state 1)",String(counts[1]||0)],["Active links (state 2)",String(counts[2]||0)],["Closed links (state 0)",String(counts[0]||0)],["Samples loaded",String(s.times_h.length)],["Simulator",s.simulator],["Evidence",s.evidence_status.replaceAll("_"," ")]];
 $("snapshot-summary").innerHTML=entries.map(([label,value],i)=>`<div ${i>5?'class="full"':""}><span>${esc(label)}</span><b>${esc(value)}</b></div>`).join("");
}
function renderNetwork(){
 const s=state.current;if(!s)return;const h=state.hour, st=stats(s);
 $("kpi-pressure").textContent=num(st.pressure[h],1);$("kpi-demand").textContent=num(st.demand[h],1);$("kpi-pressure-range").textContent="Junction range "+num(st.min[h],1)+" – "+num(st.max[h],1)+" m";$("kpi-demand-range").textContent="Replay mean "+num(avg(st.demand),1)+" L/s";
 $("kpi-assets").textContent=s.nodes.length+s.links.length;$("map-asset-count").textContent=(s.nodes.length+s.links.length)+" assets · select a node or connection";$("kpi-counts").textContent=s.nodes.length+" nodes · "+s.links.length+" links";
 $("kpi-integrity").textContent=s.quality.complete&&s.quality.converged?"Complete":"Incomplete";$("kpi-quality").textContent=s.quality.snapshot_count+" time steps · "+s.quality.warnings+" solver warnings";
 $("hour-label").textContent=String(s.times_h[h]).padStart(2,"0")+":00";$("snapshot-label").textContent="Snapshot "+(h+1)+" / "+s.times_h.length;
 $("timeline-slider").value=h;$("prev").disabled=h===0;$("next").disabled=h===s.times_h.length-1;
 renderGraph();renderAsset();renderRegister();renderAnalytics(s,st,h);
}
function renderRegister(){
 if(!state.current)return;
 const s=state.current,h=state.hour,filter=$("register-filter").value,search=$("register-search").value.trim().toLowerCase();
 if(!$("asset-register").open&&filter==="all"&&!search){$("register-count").textContent=(s.nodes.length+s.links.length)+" assets";return}
 const entries=[...s.nodes.map((n,i)=>({item:n,pressure:num(s.pressure_m[h][i]),head:num(s.head_m[h][i]),demand:num(s.demand_lps[h][i]),flow:"—",status:"Node"})),...s.links.map((n,i)=>({item:n,pressure:"—",head:"—",demand:"—",flow:num(s.flow_lps[h][i]),status:statusName[s.link_status[h][i]]||"Unavailable"}))];
 const filtered=entries.filter(({item:n})=>(filter==="all"||n.kind===filter)&&(!search||(n.id+" "+n.name+" "+typeLabel[n.kind]).toLowerCase().includes(search)));
 $("register-count").textContent=filtered.length+" of "+entries.length+" assets";
 if(!$("asset-register").open)return;
 const pageSize=100,pages=Math.max(1,Math.ceil(filtered.length/pageSize));
 state.registerPage=Math.min(Math.max(state.registerPage||0,0),pages-1);
 const page=filtered.slice(state.registerPage*pageSize,(state.registerPage+1)*pageSize);
 $("register-pagination").hidden=pages<=1;
 $("register-page-label").textContent=(state.registerPage*pageSize+1)+"–"+Math.min(filtered.length,(state.registerPage+1)*pageSize)+" of "+filtered.length;
 $("register-prev").disabled=state.registerPage===0;$("register-next").disabled=state.registerPage>=pages-1;
 $("register-body").innerHTML=filtered.length?'<table class="data-table"><thead><tr><th>Asset ID</th><th>Type</th><th>Name</th><th class="numeric">Pressure (m)</th><th class="numeric">Head (m)</th><th class="numeric">Demand (L/s)</th><th class="numeric">Flow (L/s)</th><th>State</th></tr></thead><tbody>'+page.map(({item:n,pressure,head,demand,flow,status})=>`<tr class="${n.id===state.selected?"register-selected":""}"><td><button class="register-button" data-inspect="${esc(n.id)}" aria-label="Inspect ${esc(n.id)}">${esc(n.id)}</button></td><td>${esc(typeLabel[n.kind])}</td><td>${esc(n.name)}</td>${[pressure,head,demand,flow].map(x=>`<td class="numeric">${x}</td>`).join("")}<td>${esc(status)}</td></tr>`).join("")+'</tbody></table>':'<p class="evidence-note">No matching assets. Change your search or asset type.</p>';
}
function table(headers,rows){return '<div class="table-wrap"><table class="data-table"><thead><tr>'+headers.map((h,i)=>`<th ${i?"class='numeric'":""}>${esc(h)}</th>`).join("")+'</tr></thead><tbody>'+rows.map(row=>"<tr>"+row.map((c,i)=>`<td ${i?"class='numeric'":""}>${esc(c)}</td>`).join("")+"</tr>").join("")+'</tbody></table></div>'}
async function renderCompare(){
 const token=++state.compToken;
 $("compare-body").innerHTML='<div class="panel evidence-note" role="status">Loading matched scenario evidence…</div>';
 try{const [a,b]=await Promise.all([scenario($("compare-a").value),scenario($("compare-b").value)]);if(token!==state.compToken)return;
 const A=stats(a),B=stats(b),delta=(x,y)=>num(y-x,2), rows=[["Mean junction pressure",num(avg(A.pressure)),num(avg(B.pressure)),delta(avg(A.pressure),avg(B.pressure))],["Min junction pressure",num(Math.min(...A.min)),num(Math.min(...B.min)),delta(Math.min(...A.min),Math.min(...B.min))],["Mean junction demand",num(avg(A.demand)),num(avg(B.demand)),delta(avg(A.demand),avg(B.demand))]];
 $("compare-body").innerHTML=`<div class="section-grid"><article class="panel"><div class="panel-head"><div><h2>Mean junction pressure</h2><p>Pressure head (m)</p></div><span class="soft-badge">25 HOURS</span></div><svg id="cmp-pressure" class="chart" role="img" aria-label="Comparison of mean pressure across scenarios"></svg></article><article class="panel"><div class="panel-head"><div><h2>Total junction demand</h2><p>Litres per second</p></div><span class="soft-badge">25 HOURS</span></div><svg id="cmp-demand" class="chart" role="img" aria-label="Comparison of junction demand across scenarios"></svg></article></div><article class="panel"><div class="panel-head"><div><h2>Scenario summary</h2><p>Time-averaged or extremal values; simulation only.</p></div><span class="compare-key"><span><i class="key-a"></i>${esc(a.title)}</span><span><i class="key-b"></i>${esc(b.title)}</span></span></div>${table(["Metric",a.title,b.title,"Difference (B−A)"],rows)}</article>`;
 lineChart($("cmp-pressure"),[{data:A.pressure,color:"var(--series-a)"},{data:B.pressure,color:"var(--series-b)",dash:"5 3"}],{width:520,height:240});lineChart($("cmp-demand"),[{data:A.demand,color:"var(--series-a)"},{data:B.demand,color:"var(--series-b)",dash:"5 3"}],{width:520,height:240,unit:"L/s"});renderAssetComparison(a,b);
 }catch(e){if(token===state.compToken)$("compare-body").innerHTML='<div class="panel evidence-note" role="alert">'+esc(e.message)+'</div>'}
}
function renderAssetComparison(a,b){
 $("compare-body").insertAdjacentHTML("beforeend",`<article class="panel trend-panel"><div class="panel-head"><div><h2>Asset-level comparison</h2><p>Matched asset and aligned simulation hours</p></div><span class="compare-key"><span><i class="key-a"></i>${esc(a.title)}</span><span><i class="key-b"></i>${esc(b.title)}</span></span></div><div class="asset-compare-controls"><label class="select-label">Asset<select id="compare-asset"></select></label><label class="select-label">Metric<select id="compare-metric"></select></label><a id="compare-asset-export" class="small-btn" download>Export comparison</a></div><svg id="cmp-asset-chart" class="chart wide" role="img" aria-label="Aligned asset time series for both scenarios"></svg><div id="compare-asset-summary" class="analysis-foot"></div><details class="asset-compare-disclosure"><summary>View hourly comparison (25 rows)</summary><div id="compare-asset-table"></div></details></article>`);
 selectOptions($("compare-asset"),[...a.nodes,...a.links],x=>x.id+" · "+typeLabel[x.kind]);
 if(!asset(a,state.compareAsset).item)state.compareAsset=a.nodes[0].id;
 $("compare-asset").value=state.compareAsset;
 function update(){
  const A=asset(a,state.compareAsset),B=asset(b,state.compareAsset),opts=metricOptions(A);
  if(!opts.some(m=>m.id===state.compareMetric))state.compareMetric=opts[0].id;
  if([...$("compare-metric").options].map(x=>x.value).join("|")!==opts.map(x=>x.id).join("|"))selectOptions($("compare-metric"),opts);
  $("compare-metric").value=state.compareMetric;const m=opts.find(x=>x.id===state.compareMetric),x=metricSeries(a,A,m.id),y=metricSeries(b,B,m.id),d=x.map((v,i)=>y[i]-v);
  lineChart($("cmp-asset-chart"),[{data:x,color:"var(--series-a)"},{data:y,color:"var(--series-b)",dash:"5 3"}],{width:window.innerWidth<=680?355:920,height:190,unit:m.unit});
  $("compare-asset-summary").innerHTML=`<span>Mean difference (B − A): ${num(avg(d),3)} ${esc(m.unit)}</span><span>Max absolute difference: ${num(Math.max(...d.map(Math.abs)),3)} ${esc(m.unit)}</span>`;
  $("compare-asset-table").innerHTML=table(["Hour",a.title+" ("+m.unit+")",b.title+" ("+m.unit+")","B − A"],a.times_h.map((h,i)=>[h,num(x[i],3),num(y[i],3),num(d[i],3)]));
  const lines=[["asset_id","time_h","metric","reference_scenario","comparison_scenario","reference_value","comparison_value","difference","evidence_status"],...a.times_h.map((h,i)=>[A.item.id,h,m.id,a.id,b.id,x[i],y[i],d[i],a.evidence_status])];
  $("compare-asset-export").href="data:text/csv;charset=utf-8,"+encodeURIComponent(lines.map(r=>r.join(",")).join("\n"));
  $("compare-asset-export").download=A.item.id+"-synthetic-comparison.csv";
 }
 $("compare-asset").addEventListener("change",e=>{state.compareAsset=e.target.value;state.compareMetric="";update()});
 $("compare-metric").addEventListener("change",e=>{state.compareMetric=e.target.value;update()});update();
}
function configureModels(){
 const t=$("model-track").value;const profiles=t==="graph"?[{id:"weighted",title:"Weighted synthetic"},{id:"mild",title:"Mild synthetic"}]:[{id:"state",title:"Pressure reconstruction"},{id:"forecast",title:"1-hour forecast"}];
 const domains=t==="graph"?[{id:"test",title:"Known topology · fresh scenarios"},{id:"unseen",title:"Unseen topology"}]:[{id:"fresh_reserve",title:"Known networks · fresh reserve"},{id:"fresh_external",title:"Fresh external network"}];
 selectOptions($("model-profile"),profiles);selectOptions($("model-domain"),domains)
}
function renderModels(){
 const track=$("model-track").value,p=$("model-profile").value,d=$("model-domain").value;
 let records=track==="graph"?state.research.graph.filter(v=>v.profile===p&&v.partition===d).map(v=>({name:nameFor(v.family),mae:v.mae,coverage:v.coverage,width:v.width})):state.research.aggregate.filter(v=>v.track===p&&v.partition===d).map(v=>({name:nameFor(v.variant)+" · "+v.candidate,mae:v.mae,coverage:v.scenario_coverage,width:v.mean_width}));
 records.sort((a,b)=>a.mae-b.mae);const max=Math.max(...records.map(v=>v.mae),.00001);
 const bars=records.map(v=>`<div class="bar-row"><span>${esc(v.name)}</span><svg class="bar-track" viewBox="0 0 100 10" preserveAspectRatio="none" role="img" aria-label="${esc(v.name+" "+num(v.mae,4)+" metre MAE")}"><rect width="${100*v.mae/max}" height="10" fill="var(--bar-fill)" rx="2"/></svg><span class="bar-value">${num(v.mae,4)}</span></div>`).join("");
 $("model-body").innerHTML=`<article class="panel"><div class="panel-head"><div><h2>Measured mean absolute error</h2><p>Metres · lower is better · descriptive benchmark results</p></div><span class="soft-badge">RECORDED EVIDENCE</span></div><div class="bar-panel">${bars}</div></article><article class="panel trend-panel"><div class="panel-head"><div><h2>Uncertainty and performance</h2><p>Scenario-wide coverage and interval width. No deployment claim.</p></div></div>${table(["Model family","MAE (m)","Scenario coverage","Interval width (m)"],records.map(v=>[v.name,num(v.mae,4),num(v.coverage*100,1)+"%",num(v.width,2)]))}</article>`;
 if(track==="graph")renderModelExample(p,d);
}
function renderModelExample(profile,partition){
 const e=state.research.examples.find(v=>v.profile===profile&&v.partition===partition);if(!e)return;
 $("model-body").insertAdjacentHTML("beforeend",`<article class="panel trend-panel"><div class="panel-head"><div><h2>Frozen model estimate replay</h2><p>${esc(e.graph)} · scenario ${e.scenario} · 25% observed nodes · first held-out scenario by ID</p></div><span class="tag-warn">ESTIMATE · UNVERIFIED</span></div><div class="example-controls"><label class="select-label">Hidden junction<select id="example-node" aria-label="Select hidden junction"></select></label><span id="example-metrics"></span></div><div class="example-legend"><span><i class="key-a"></i>Simulated hidden target</span><span><i class="key-b"></i>Frozen GNN estimate</span><span><i class="key-c"></i>Conformal bounds</span></div><svg id="example-chart" class="chart wide" role="img" aria-label="Actual simulated hidden pressure versus frozen model estimate and interval"></svg><p class="example-note">Research replay only. Bounds were calibrated on source domains; unseen-topology coverage is not guaranteed. No model estimate is certified hydraulic evidence.</p></article>`);
 const options=e.observed.flatMap((v,i)=>v?[]:[{id:String(i),title:"Synthetic node "+String(i+1).padStart(2,"0")}]);
 selectOptions($("example-node"),options);
 function update(){const i=Number($("example-node").value),actual=e.truth_m.map(r=>r[i]),estimate=e.estimate_m.map(r=>r[i]),lo=e.lower_m.map(r=>r[i]),hi=e.upper_m.map(r=>r[i]);
 const mae=avg(actual.map((v,k)=>Math.abs(v-estimate[k])));$("example-metrics").textContent="Example MAE "+num(mae,3)+" m · radius "+num(e.radius_m,3)+" m";
 lineChart($("example-chart"),[{data:lo,color:"var(--series-c)",dash:"4 4"},{data:hi,color:"var(--series-c)",dash:"4 4"},{data:actual,color:"var(--series-a)"},{data:estimate,color:"var(--series-b)",dash:"5 3"}],{width:window.innerWidth<=680?355:920,height:210});}
 $("example-node").addEventListener("change",update);update();
}
function renderEvidence(){
 const e=state.research.verification, r=e.remediated,f=e.fresh;
 const cards=[["Solver acceptance",r.accepted_engine_runs+f.accepted_engine_runs+"/"+(r.expected_engine_runs+f.expected_engine_runs),"Passive synthetic cases; distinct from the network replay."],["Cross-solver checks",r.cross_solver_pass+f.cross_solver_pass+"/"+(r.cross_solver_total+f.cross_solver_total),"Independent controlled numerical agreement."],["Invalid inputs withheld",r.faults_withheld+f.faults_withheld+"/"+(r.fault_injections+f.fault_injections),"Malformed, missing and stale evidence blocked."]];
 $("evidence-body").innerHTML=`<div class="banner"><span class="banner-icon">${ico("shield")}</span><div><b>VERIFIED SYNTHETIC NUMERICAL · Phase 4 only</b><span>${esc(e.scope)}</span></div></div><div class="evidence-grid">${cards.map(([k,v,n])=>`<article class="panel evidence-card"><span>${k}</span><strong>${v}</strong><p>${n}</p></article>`).join("")}</div><article class="panel"><div class="panel-head"><div><h2>Verification history</h2><p>Initial failure retained; corrected independent confirmation separately recorded.</p></div></div>${table(["Suite","Accepted evaluations","Cross-solver pass","Rejected/withheld faults"],[[ "Initial default solver",e.initial.accepted_engine_runs+"/"+e.initial.expected_engine_runs,e.initial.cross_solver_pass+"/"+e.initial.case_count,e.initial.faults_withheld+"/"+e.initial.fault_injections],["Remediated",r.accepted_engine_runs+"/"+r.expected_engine_runs,r.cross_solver_pass+"/"+r.case_count,r.faults_withheld+"/"+r.fault_injections],["Fresh independent",f.accepted_engine_runs+"/"+f.expected_engine_runs,f.cross_solver_pass+"/"+f.case_count,f.faults_withheld+"/"+f.fault_injections]])}</article><article class="panel evidence-note"><h2>Evidence boundaries</h2><ul>${state.research.notes.map(n=>"<li>"+esc(n)+"</li>").join("")}</ul><div class="tag-warn">Monitoring replay remains UNVERIFIED_SIMULATION</div></article>`;
 if(state.research.hardening?.length){
  const labels={hardening:"Trial 1 · spectral",hardening_robust:"Trial 2 · inferred spread",hardening_declared:"Trial 3 · declared noise"};
  const pct=x=>x===null?"—":num(100*x,1)+"%";
  const rows=state.research.hardening.map(v=>[labels[v.trial],num(v.noise_m,2),num(v.harmonic_mae,4),num(v.selected_mae,4),pct(v.adaptive_coverage),pct(v.support_rate),pct(v.supported_coverage)]);
  $("evidence-body").insertAdjacentHTML("beforeend",`<article class="panel evidence-note"><h2>Independent transfer and noise qualification</h2><p class="example-note">Three separate artificial graph studies; 540 blind scenarios across 18 newly generated test graphs. Trial 3 requires explicitly declared synthetic noise metadata. No guarantee on an unknown domain.</p>${table(["Trial","Noise σ (m)","Harmonic MAE (m)","Selected MAE (m)","Overall adaptive coverage","In-support fraction","In-support coverage"],rows)}<p class="example-note">90% coverage target. Support is an empirical diagnostic, not proof of reliability. Withheld/out-of-support cases remain visible in overall results. Do not compare rows from different trials as if they used identical test samples.</p><span class="tag-warn">ESTIMATE_UNVERIFIED · synthetic research only</span></article>`);
 }

 if(state.research.confirmatory?.length){
  const pct=x=>num(100*x,1)+"%";
  const rows=state.research.confirmatory.map(v=>[num(v.noise_m,2),v.wins+" / "+v.graphs,num(v.harmonic_mae,4),num(v.selected_mae,4),v.holm_p.toExponential(2),pct(v.adaptive_graph_coverage),pct(v.adaptive_scenario_coverage),num(v.adaptive_width_m,2)]);
  $("evidence-body").insertAdjacentHTML("beforeend",`<article class="panel evidence-note"><h2>Fixed-policy graph-cluster confirmation</h2><p class="example-note">24 independent calibration graphs · 36 new blind synthetic graphs · fixed RC2 policy. Graph-level interval covers all scenarios, fractions and snapshots. Known injected noise only.</p>${table(["Noise σ (m)","Graph wins","Harmonic MAE","Selected MAE","Holm sign-test p","Graph coverage","Scenario coverage","Mean width (m)"],rows)}<p class="example-note">Directional graph wins are tested; they do not establish a significant mean effect. Graph-level coverage target 90%; exchangeable synthetic generator only. No field certification.</p></article>`);
 }

}
// Theme changes must not touch the selected scenario, time or benchmark.
const THEME_KEY="water-network-appearance-v1";
const themeMedia=window.matchMedia("(prefers-color-scheme: dark)");
const themeSelect=$("theme-select");
function readTheme(){try{const v=localStorage.getItem(THEME_KEY);return ["system","light","dark"].includes(v)?v:"system"}catch{return "system"}}
function applyTheme(preference,save=false){
 const effective=preference==="system"?(themeMedia.matches?"dark":"light"):preference;
 document.documentElement.dataset.theme=effective;
 themeSelect.value=preference;
 themeSelect.title="Appearance: "+preference+" ("+effective+")";
 q(".theme-icon").innerHTML=ico(effective==="dark"?"moon":"sun");
 if(save){try{localStorage.setItem(THEME_KEY,preference)}catch{/* File URLs or restricted storage remain usable. */}}
 if(state.current)renderGraph();
}
mountIcons();
applyTheme(readTheme());
themeSelect.addEventListener("change",()=>applyTheme(themeSelect.value,true));
themeMedia.addEventListener("change",()=>{if(themeSelect.value==="system")applyTheme("system")});
qa(".nav-button").forEach(b=>b.addEventListener("click",()=>setView(b.dataset.view)));
qa("[data-view-link]").forEach(b=>b.addEventListener("click",()=>setView(b.dataset.viewLink)));
$("scenario").addEventListener("change",e=>changeScenario(e.target.value));
$("asset-picker").addEventListener("change",e=>selectAsset(e.target.value));
$("asset-register").addEventListener("toggle",renderRegister);$("register-search").addEventListener("input",()=>{state.registerPage=0;renderRegister()});$("register-filter").addEventListener("change",()=>{state.registerPage=0;renderRegister()});$("register-prev").addEventListener("click",()=>{state.registerPage--;renderRegister()});$("register-next").addEventListener("click",()=>{state.registerPage++;renderRegister()});$("register-body").addEventListener("click",e=>{const b=e.target.closest("[data-inspect]");if(b){pause();selectAsset(b.dataset.inspect);q(".graph-panel").scrollIntoView({block:"start",behavior:"instant"});$("asset-picker").focus({preventScroll:true})}});
qa("[data-inspector]").forEach(b=>b.addEventListener("click",()=>{state.inspector=b.dataset.inspector;renderAsset()}));$("asset-extra").addEventListener("click",e=>{const b=e.target.closest("[data-asset-link]");if(b)selectAsset(b.dataset.assetLink)});$("asset-metric").addEventListener("change",e=>{state.metric=e.target.value;renderAsset()});
["map-labels","map-values","map-direction"].forEach(id=>$(id).addEventListener("change",renderGraph));$("map-expand").addEventListener("click",()=>{const expanded=q(".graph-panel").classList.toggle("expanded");$("map-expand").setAttribute("aria-pressed",String(expanded));$("map-expand").setAttribute("aria-label",expanded?"Restore schematic":"Expand schematic")});
["network-chart","demand-chart"].forEach(id=>$(id).addEventListener("click",e=>{if(!state.current)return;const r=e.currentTarget.getBoundingClientRect(),W=e.currentTarget.viewBox.baseVal.width,local=(e.clientX-r.left)*W/r.width,L=W<500?40:52;const index=Math.round((local-L)/(W-L-15)*(state.current.times_h.length-1));pause();state.hour=Math.max(0,Math.min(state.current.times_h.length-1,index));renderNetwork()}));
qa("[data-layer]").forEach(b=>b.addEventListener("click",()=>{state.layer=b.dataset.layer;renderGraph()}));
$("play").addEventListener("click",togglePlay);$("prev").addEventListener("click",()=>step(-1));$("next").addEventListener("click",()=>step(1));
$("timeline-slider").addEventListener("input",e=>{pause();state.hour=Number(e.target.value);renderNetwork()});
$("speed").addEventListener("change",()=>{if(state.play){pause();togglePlay()}});
$("zoom-in").addEventListener("click",()=>zoomBy(1.2));$("zoom-out").addEventListener("click",()=>zoomBy(1/1.2));$("zoom-reset").addEventListener("click",()=>{state.zoom=1;state.tx=state.ty=0;transformMap()});
const map=$("network-svg");
map.addEventListener("click",e=>{const el=e.target.closest("[data-asset]");if(el)selectAsset(el.dataset.asset)});
map.addEventListener("keydown",e=>{const el=e.target.closest("[data-asset]");if(el&&(e.key==="Enter"||e.key===" ")){e.preventDefault();selectAsset(el.dataset.asset,true)}});
let drag=null;map.addEventListener("pointerdown",e=>{if(e.target.closest("[data-asset]"))return;drag={x:e.clientX,y:e.clientY,tx:state.tx,ty:state.ty};map.setPointerCapture(e.pointerId)});
map.addEventListener("pointermove",e=>{if(!drag)return;const scale=900/map.getBoundingClientRect().width;state.tx=drag.tx+(e.clientX-drag.x)*scale;state.ty=drag.ty+(e.clientY-drag.y)*scale;transformMap()});
map.addEventListener("pointerup",()=>drag=null);map.addEventListener("pointercancel",()=>drag=null);
map.addEventListener("wheel",e=>{if(e.ctrlKey){e.preventDefault();zoomBy(e.deltaY<0?1.1:1/1.1)}},{passive:false});
$("compare-a").addEventListener("change",renderCompare);$("compare-b").addEventListener("change",renderCompare);
$("model-track").addEventListener("change",()=>{configureModels();renderModels()});$("model-profile").addEventListener("change",renderModels);$("model-domain").addEventListener("change",renderModels);
$("help").addEventListener("click",()=>$("about-dialog").showModal());$("close-help").addEventListener("click",()=>$("about-dialog").close());$("done-help").addEventListener("click",()=>$("about-dialog").close());
$("retry").addEventListener("click",init);
window.addEventListener("resize",()=>{if(state.view==="network"&&state.current)renderNetwork()});
init();
