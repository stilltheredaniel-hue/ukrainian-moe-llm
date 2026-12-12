"""A live page with the curves of a training run, for watching it in a browser.

The training script calls Live.point(...) as it goes; every few seconds this writes <name>_live.js
(the numbers) next to <name>_live.html (the page). Open the .html file in any browser by double
click: it reloads the numbers every 5 seconds and redraws three charts against tokens read:
training loss (bits per token), held-out loss (bits per byte) and speed (thousand tokens per second).
Several runs (e.g. the recipes of speed_lm.py) are drawn as separate lines; click a name in the
legend to hide or show it. Works from the disk (file://), needs no server and no internet.

Only the training scripts write these files; the page itself only reads them.
"""
import json, os, time
from pathlib import Path

PAGE = r"""<!DOCTYPE html>
<html lang="uk"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
 body{font:14px system-ui,sans-serif;margin:16px 24px;color:#1d1d1f;background:#fafafa}
 h1{font-size:18px;margin:0 0 4px} #status{color:#666;margin-bottom:12px}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}
 .card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 12px}
 .card h2{font-size:14px;margin:0 0 6px;font-weight:600} svg{width:100%;height:300px;display:block}
 #legend span{display:inline-block;margin:0 14px 6px 0;cursor:pointer;user-select:none}
 #legend i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:6px}
 .off{opacity:.35} table{border-collapse:collapse;margin-top:8px} td,th{padding:3px 10px;border-bottom:1px solid #eee;text-align:right}
 th:first-child,td:first-child{text-align:left}
</style></head><body>
<h1>__TITLE__</h1><div id="status">waiting for data…</div><div id="legend"></div>
<div class="grid">
 <div class="card"><h2>Training loss, bits per token</h2><svg id="train"></svg></div>
 <div class="card"><h2>Held-out loss, bits per byte (lower is better)</h2><svg id="heldout"></svg></div>
 <div class="card"><h2>Speed, thousand tokens per second</h2><svg id="speed"></svg></div>
 <div class="card"><h2>Latest values</h2><div id="table"></div></div>
</div>
<script>
const COLORS=["#2a6fdb","#e4572e","#17a398","#f3a712","#8e44ad","#4b4b4b","#c0392b","#27ae60","#d35400","#7f8c8d","#1abc9c","#9b59b6","#34495e"];
const hidden=new Set(); let data=null;
function load(){const s=document.createElement("script");s.src="__DATA__?t="+Date.now();
 s.onload=()=>{s.remove();data=window.LIVE;draw()};s.onerror=()=>s.remove();document.head.appendChild(s)}
function nice(v){if(!isFinite(v))return"";const a=Math.abs(v);return a>=1000?(v/1000).toFixed(a>=1e4?0:1)+"k":a>=100?v.toFixed(0):a>=10?v.toFixed(1):v.toFixed(3)}
function chart(id,kind){const svg=document.getElementById(id),W=svg.clientWidth,H=300,L=56,R=12,T=10,B=34;
 const series=Object.entries(data.series).filter(([n,s])=>s[kind]&&s[kind].length&&!hidden.has(n));
 let xs=[],ys=[];series.forEach(([n,s])=>s[kind].forEach(p=>{xs.push(p[0]);ys.push(p[1])}));
 if(!xs.length){svg.innerHTML='<text x="12" y="24" fill="#999">no points yet</text>';return}
 let x0=0,x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
 if(kind==="train"){const s=[...ys].sort((a,b)=>a-b);y1=s[Math.floor(.98*(s.length-1))]}   // drop the first huge losses
 if(y1<=y0){y1=y0+1e-3} const pad=(y1-y0)*.05;y0-=pad;y1+=pad; if(x1<=x0)x1=x0+1;
 const X=v=>L+(v-x0)/(x1-x0)*(W-L-R),Y=v=>T+(1-(v-y0)/(y1-y0))*(H-T-B);
 let g="";for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4,y=Y(v);g+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="#eee"/><text x="${L-6}" y="${y+4}" text-anchor="end" fill="#666" font-size="11">${nice(v)}</text>`}
 for(let i=0;i<=5;i++){const v=x0+(x1-x0)*i/5,x=X(v);g+=`<text x="${x}" y="${H-B+16}" text-anchor="middle" fill="#666" font-size="11">${nice(v)}</text>`}
 g+=`<text x="${(L+W-R)/2}" y="${H-4}" text-anchor="middle" fill="#666" font-size="11">million tokens</text>`;
 series.forEach(([n,s])=>{const c=COLORS[data.order.indexOf(n)%COLORS.length];
  const pts=s[kind].filter(p=>p[1]>=y0&&p[1]<=y1).map(p=>X(p[0]).toFixed(1)+","+Y(p[1]).toFixed(1)).join(" ");
  g+=`<polyline fill="none" stroke="${c}" stroke-width="1.8" points="${pts}"/>`;
  if(kind!=="train")s[kind].forEach(p=>{if(p[1]>=y0&&p[1]<=y1)g+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="2.5" fill="${c}"><title>${n}: ${p[1].toFixed(4)} at ${p[0].toFixed(0)} M tokens</title></circle>`})});
 svg.innerHTML=g}
function draw(){if(!data)return;
 const age=(Date.now()/1000-data.updated);document.getElementById("status").textContent=
  `${data.note||""} · updated ${age<90?Math.round(age)+" s":Math.round(age/60)+" min"} ago`+(age>600?" (the run may have stopped)":"");
 document.getElementById("legend").innerHTML=data.order.map((n,i)=>`<span class="${hidden.has(n)?"off":""}" data-n="${n}"><i style="background:${COLORS[i%COLORS.length]}"></i>${n}</span>`).join("");
 document.querySelectorAll("#legend span").forEach(e=>e.onclick=()=>{const n=e.dataset.n;hidden.has(n)?hidden.delete(n):hidden.add(n);draw()});
 chart("train","train");chart("heldout","heldout");chart("speed","speed");
 const last=k=>s=>s[k]&&s[k].length?s[k][s[k].length-1][1]:NaN;
 document.getElementById("table").innerHTML="<table><tr><th>run</th><th>M tokens</th><th>train</th><th>held-out</th><th>k tok/s</th></tr>"+
  data.order.map(n=>{const s=data.series[n],t=s.train&&s.train.length?s.train[s.train.length-1][0]:NaN;
   return `<tr><td>${n}</td><td>${nice(t)}</td><td>${nice(last("train")(s))}</td><td>${nice(last("heldout")(s))}</td><td>${nice(last("speed")(s))}</td></tr>`}).join("")+"</table>"}
load();setInterval(load,5000);window.onresize=draw;
</script></body></html>
"""


class Live:
    """Collects points and writes <name>_live.html (once) and <name>_live.js (at most every `every` seconds)."""

    def __init__(self, name, title=None, note="", every=3.0, keep=True):
        self.html, self.js = Path(name + "_live.html"), Path(name + "_live.js")
        self.every, self.last = every, 0.0
        self.data = dict(series={}, order=[], note=note, updated=time.time())
        if keep and self.js.exists():         # a continued run keeps its earlier curve
            try:
                text = self.js.read_text(encoding="utf-8")
                self.data = json.loads(text[text.index("=") + 1:].rstrip().rstrip(";"))
                self.data["note"] = note or self.data.get("note", "")
            except (ValueError, OSError):
                pass
        page = PAGE.replace("__TITLE__", title or name).replace("__DATA__", self.js.name)
        self.html.write_text(page, encoding="utf-8")

    def point(self, run, kind, m_tokens, value):
        """kind: 'train' (bits per token), 'heldout' (bits per byte) or 'speed' (thousand tokens per second)."""
        if run not in self.data["series"]:
            self.data["series"][run] = {}
            self.data["order"].append(run)
        pts = self.data["series"][run].setdefault(kind, [])
        if pts and m_tokens < pts[-1][0]:          # a run restarted from an earlier point: drop what it will redo
            while pts and pts[-1][0] >= m_tokens:
                pts.pop()
        pts.append([round(float(m_tokens), 3), round(float(value), 5)])
        self.flush()

    def flush(self, force=False):
        now = time.time()
        if not force and now - self.last < self.every:
            return
        self.last = self.data["updated"] = now
        tmp = Path(str(self.js) + ".tmp")
        tmp.write_text("window.LIVE=" + json.dumps(self.data, ensure_ascii=False) + ";", encoding="utf-8")
        try:
            os.replace(tmp, self.js)
        except OSError:                            # Windows: the browser may hold the file for a moment
            pass
