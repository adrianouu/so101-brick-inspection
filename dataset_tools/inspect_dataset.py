"""Episode-by-episode inspector for local LeRobot v3.0 datasets (browser UI, no extra dependencies).

    python dataset_tools/inspect_dataset.py pick/datasets/so101_pick_real_2cam
    python dataset_tools/inspect_dataset.py ~/Downloads/so101_isaac_split50_pick --port 8011

Opens http://localhost:8010: episode list (filter by task / text), the task prompt(s) of the selected
episode, all camera videos played in sync from the dataset's own mp4 files, joint plots (state vs action)
with a time cursor. Keys: <- / -> previous / next episode, space play/pause, , / . step one frame.
Synthetic datasets with meta/synthetic_sources.json also show the source episode and its checks.
"""
import argparse
import json
import mimetypes
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
import pandas as pd


def read_parquets(folder):
    return pd.concat([pd.read_parquet(f) for f in sorted(Path(folder).glob("*/*.parquet"))], ignore_index=True)


class Dataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = self.info["fps"]
        self.video_keys = [k for k, f in self.info["features"].items() if f["dtype"] == "video"]
        self.vec_keys = [k for k in ("observation.state", "action") if k in self.info["features"]]
        self.episodes = read_parquets(self.root / "meta" / "episodes").sort_values("episode_index").reset_index(drop=True)
        self.data = read_parquets(self.root / "data").sort_values("index").reset_index(drop=True)
        tasks = pd.read_parquet(self.root / "meta" / "tasks.parquet")
        self.task_name = {int(r.task_index): t for t, r in tasks.iterrows()}
        src = self.root / "meta" / "synthetic_sources.json"
        self.sources = {s["episode_index"]: s for s in json.loads(src.read_text())} if src.exists() else {}
        log = self.root / "meta" / "collection_log.jsonl"
        self.collection = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []

    def meta(self):
        eps = []
        frame_tasks = self.data.groupby("episode_index")["task_index"].unique()
        for _, e in self.episodes.iterrows():
            i = int(e["episode_index"])
            prompts = [str(t) for t in e["tasks"]] if "tasks" in e and e["tasks"] is not None else []
            used = [self.task_name.get(int(t), f"task {t}") for t in frame_tasks.get(i, [])]
            videos = {}
            for k in self.video_keys:
                rel = self.info["video_path"].format(video_key=k, chunk_index=int(e[f"videos/{k}/chunk_index"]),
                                                     file_index=int(e[f"videos/{k}/file_index"]))
                videos[k] = {"url": "/files/" + quote(rel), "from": float(e[f"videos/{k}/from_timestamp"]),
                             "to": float(e[f"videos/{k}/to_timestamp"])}
            extra = self.sources.get(i)
            eps.append({"episode_index": i, "length": int(e["length"]), "seconds": round(int(e["length"]) / self.fps, 2),
                        "prompts": prompts or used, "frame_tasks": used, "videos": videos,
                        "source": extra})
        return {"name": self.root.name, "path": str(self.root), "fps": self.fps, "robot_type": self.info.get("robot_type"),
                "total_episodes": len(eps), "total_frames": int(len(self.data)),
                "tasks": sorted(set(self.task_name.values())), "video_keys": self.video_keys,
                "names": {k: self.info["features"][k].get("names") for k in self.vec_keys}, "episodes": eps,
                "collection_log_entries": len(self.collection)}

    def episode(self, i):
        rows = self.data[self.data.episode_index == i]
        out = {"timestamp": rows["timestamp"].round(4).tolist(), "frame_index": rows["frame_index"].tolist(),
               "task": [self.task_name.get(int(t), str(t)) for t in rows["task_index"]]}
        for k in self.vec_keys:
            out[k] = np.round(np.stack(rows[k].to_numpy()), 3).T.tolist()
        return out


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>LeRobot dataset inspector</title>
<style>
body{margin:0;font:14px system-ui,sans-serif;background:#16181d;color:#e6e6e6;display:flex;height:100vh}
#side{width:330px;display:flex;flex-direction:column;border-right:1px solid #333}
#side header{padding:10px;border-bottom:1px solid #333}#side h1{font-size:15px;margin:0 0 4px}
#side .sub{color:#999;font-size:12px}#filters{padding:8px 10px;display:flex;flex-direction:column;gap:6px;border-bottom:1px solid #333}
select,input{background:#22252c;color:#eee;border:1px solid #444;border-radius:4px;padding:5px}
#list{overflow-y:auto;flex:1}.ep{padding:7px 10px;border-bottom:1px solid #26292f;cursor:pointer}
.ep:hover{background:#22252c}.ep.sel{background:#2d3a52}.ep b{color:#8ab4ff}.ep .t{color:#ccc;font-size:12px}
#main{flex:1;display:flex;flex-direction:column;overflow:auto;padding:12px;gap:10px}
#prompt{font-size:22px;font-weight:600;color:#ffd479;background:#22252c;border-radius:6px;padding:10px 14px}
#prompt .lbl{font-size:12px;color:#999;font-weight:400;display:block;margin-bottom:2px}
#info{color:#aaa;font-size:13px}#vids{display:flex;gap:8px;flex-wrap:wrap}
.cam{display:flex;flex-direction:column}.cam span{font-size:12px;color:#999}video{width:480px;max-width:45vw;background:#000;border-radius:4px}
#ctrl{display:flex;gap:8px;align-items:center}button{background:#2d3a52;color:#eee;border:0;border-radius:4px;padding:6px 12px;cursor:pointer}
#seek{flex:1}#plots{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}canvas{background:#1d2026;border-radius:4px;width:100%;height:150px}
#src{white-space:pre-wrap;font:12px monospace;color:#9c9;background:#1d2026;padding:8px;border-radius:4px;display:none}
.legend{font-size:12px;color:#aaa}.legend i{display:inline-block;width:18px;height:3px;vertical-align:middle;margin:0 4px 0 10px}
</style></head><body>
<div id="side"><header><h1 id="dsname"></h1><div class="sub" id="dsinfo"></div></header>
<div id="filters"><select id="taskf"><option value="">all tasks</option></select><input id="textf" placeholder="search episode # or prompt text"></div>
<div id="list"></div></div>
<div id="main"><div id="prompt"></div><div id="info"></div><div id="vids"></div>
<div id="ctrl"><button id="prev">&larr; prev</button><button id="play">play</button><button id="next">next &rarr;</button>
<input type="range" id="seek" min="0" max="1" step="0.001" value="0"><span id="tlabel"></span>
<select id="speed"><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select></div>
<div class="legend">joints:<i style="background:#5aa9ff"></i>observation.state<i style="background:#ff8a5a"></i>action</div>
<div id="plots"></div><div id="src"></div></div>
<script>
let M, eps=[], cur=null, D=null, playing=false, t=0, raf=null, last=0;
const $=id=>document.getElementById(id);
fetch('/api/meta').then(r=>r.json()).then(m=>{M=m;
 $('dsname').textContent=m.name; $('dsinfo').textContent=`${m.total_episodes} episodes · ${m.total_frames} frames · ${m.fps} fps · ${m.robot_type||''}`;
 m.tasks.forEach(t=>{const o=document.createElement('option');o.value=o.textContent=t;$('taskf').appendChild(o)});
 render(); select(m.episodes[0]);});
function visible(){const tf=$('taskf').value, q=$('textf').value.toLowerCase();
 return M.episodes.filter(e=>(!tf||e.prompts.includes(tf)||e.frame_tasks.includes(tf))&&(!q||String(e.episode_index)===q||e.prompts.join(' ').toLowerCase().includes(q)));}
function render(){eps=visible();$('list').innerHTML='';eps.forEach(e=>{const d=document.createElement('div');d.className='ep'+(cur&&cur.episode_index===e.episode_index?' sel':'');
 d.innerHTML=`<b>episode ${e.episode_index}</b> <span class="t">· ${e.seconds}s · ${e.length} fr</span><div class="t">${e.prompts.join(' | ')}</div>`;
 d.onclick=()=>select(e);e.el=d;$('list').appendChild(d);});}
$('taskf').onchange=render;$('textf').oninput=render;
function select(e){if(!e)return;pause();cur=e;document.querySelectorAll('.ep').forEach(x=>x.classList.remove('sel'));if(e.el){e.el.classList.add('sel');e.el.scrollIntoView({block:'nearest'});}
 $('prompt').innerHTML=`<span class="lbl">task prompt${e.prompts.length>1?'s':''} · episode ${e.episode_index}</span>`+e.prompts.join('<br>');
 const ft=[...new Set(e.frame_tasks)];
 $('info').textContent=`${e.length} frames · ${e.seconds} s`+(ft.length>1?` · per-frame tasks: ${ft.join(' / ')}`:'');
 $('src').style.display=e.source?'block':'none';$('src').textContent=e.source?'synthetic source: '+JSON.stringify(e.source,null,1):'';
 $('vids').innerHTML='';M.video_keys.forEach(k=>{const v=e.videos[k];const c=document.createElement('div');c.className='cam';
  c.innerHTML=`<span>${k.replace('observation.images.','')}</span>`;const el=document.createElement('video');el.src=v.url;el.muted=true;el.preload='auto';
  el.dataset.from=v.from;el.addEventListener('loadedmetadata',()=>{el.currentTime=v.from+t});c.appendChild(el);$('vids').appendChild(c);});
 t=0;fetch('/api/episode/'+e.episode_index).then(r=>r.json()).then(d=>{D=d;$('seek').max=e.seconds;drawPlots();setT(0);});}
function vids(){return [...document.querySelectorAll('video')];}
function setT(x,seekVideos=true){t=Math.max(0,Math.min(x,cur.seconds));$('seek').value=t;
 const f=Math.min(Math.round(t*M.fps),cur.length-1);$('tlabel').textContent=`${t.toFixed(2)} s · frame ${f}`+(D&&D.task[f]&&cur.prompts.length>1?' · '+D.task[f]:'');
 if(seekVideos)vids().forEach(v=>{v.currentTime=+v.dataset.from+t});drawCursor();}
function play(){if(!cur)return;playing=true;$('play').textContent='pause';const s=+$('speed').value;vids().forEach(v=>{v.playbackRate=s;v.play()});last=performance.now();raf=requestAnimationFrame(tick);}
function pause(){playing=false;$('play').textContent='play';vids().forEach(v=>v.pause());cancelAnimationFrame(raf);}
function tick(now){if(!playing)return;const vs=vids();let nt=vs.length?vs[0].currentTime-+vs[0].dataset.from:t+(now-last)/1000*(+$('speed').value);last=now;
 vs.slice(1).forEach(v=>{if(Math.abs(v.currentTime-+v.dataset.from-nt)>0.08)v.currentTime=+v.dataset.from+nt});
 if(nt>=cur.seconds-1/M.fps){setT(cur.seconds-1/M.fps);pause();return;}setT(nt,false);raf=requestAnimationFrame(tick);}
$('play').onclick=()=>playing?pause():play();$('seek').oninput=()=>{pause();setT(+$('seek').value)};
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
function step(d){const i=eps.findIndex(e=>e.episode_index===cur.episode_index);select(eps[Math.max(0,Math.min(eps.length-1,i+d))]);}
document.addEventListener('keydown',ev=>{if(ev.target.tagName==='INPUT'&&ev.target.type!=='range')return;
 if(ev.key==='ArrowRight'){step(1);ev.preventDefault()}else if(ev.key==='ArrowLeft'){step(-1);ev.preventDefault()}
 else if(ev.key===' '){playing?pause():play();ev.preventDefault()}else if(ev.key==='.'){pause();setT(t+1/M.fps)}else if(ev.key===','){pause();setT(t-1/M.fps)}});
let plots=[];
function drawPlots(){const names=(M.names['observation.state']||M.names['action']||[]);$('plots').innerHTML='';plots=[];
 names.forEach((n,j)=>{const c=document.createElement('canvas');c.width=420;c.height=150;$('plots').appendChild(c);
  const series=[['observation.state','#5aa9ff'],['action','#ff8a5a']].filter(s=>D[s[0]]);
  let lo=Infinity,hi=-Infinity;series.forEach(s=>D[s[0]][j].forEach(v=>{lo=Math.min(lo,v);hi=Math.max(hi,v)}));if(hi-lo<1e-6){hi+=1;lo-=1}
  const bg=document.createElement('canvas');bg.width=c.width;bg.height=c.height;const g=bg.getContext('2d');
  g.fillStyle='#bbb';g.font='12px sans-serif';g.fillText(n.replace('.pos',''),6,14);g.fillStyle='#777';g.fillText(hi.toFixed(1),6,28);g.fillText(lo.toFixed(1),6,c.height-6);
  series.forEach(([k,col])=>{const y=D[k][j];g.strokeStyle=col;g.lineWidth=1.4;g.beginPath();
   y.forEach((v,i)=>{const X=40+(c.width-46)*i/Math.max(y.length-1,1),Y=c.height-8-(c.height-24)*(v-lo)/(hi-lo);i?g.lineTo(X,Y):g.moveTo(X,Y)});g.stroke();});
  plots.push([c,bg]);});}
function drawCursor(){if(!D)return;const f=Math.min(Math.round(t*M.fps),cur.length-1);plots.forEach(([c,bg])=>{const g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);g.drawImage(bg,0,0);
 const X=40+(c.width-46)*f/Math.max(cur.length-1,1);g.strokeStyle='#ffd479';g.beginPath();g.moveTo(X,18);g.lineTo(X,c.height);g.stroke();});}
</script></body></html>"""


def make_handler(ds, meta_json):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_bytes(self, body, ctype="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            if path in ("/", "/index.html"):
                return self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/meta":
                return self.send_bytes(meta_json)
            m = re.fullmatch(r"/api/episode/(\d+)", path)
            if m:
                return self.send_bytes(json.dumps(ds.episode(int(m.group(1)))).encode())
            if path.startswith("/files/"):
                f = (ds.root / path[len("/files/"):]).resolve()
                if ds.root not in f.parents or not f.is_file():
                    return self.send_error(404)
                return self.send_file(f)
            self.send_error(404)

        def send_file(self, f):
            size = f.stat().st_size
            ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
            rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            start, end = 0, size - 1
            if rng:
                if rng.group(1):
                    start = int(rng.group(1))
                    end = int(rng.group(2)) if rng.group(2) else size - 1
                else:
                    start = max(0, size - int(rng.group(2)))
                end = min(end, size - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(f, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    ds = Dataset(args.dataset)
    meta_json = json.dumps(ds.meta()).encode()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ds, meta_json))
    url = f"http://localhost:{args.port}"
    print(f"{ds.root.name}: {len(ds.episodes)} episodes -> {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
