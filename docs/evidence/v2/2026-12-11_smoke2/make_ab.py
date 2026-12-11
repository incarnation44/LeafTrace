# 교사 vs C3 나란히 비교 HTML(50장). 어느 쪽이 교사인지 숨기고 좌우를 사진마다 무작위로 바꾼다.
# 키: ← 또는 A = 왼쪽이 낫다, ↓ 또는 S = 비슷하다, → 또는 D = 오른쪽이 낫다. CSV에는 교사 승 / 비슷 / C3 승으로 풀어서 저장.
# 잎 경계는 C3 기준을 유지하므로 병반(작은 점 누락, 그늘 과검)만 보고 고르도록 안내한다. 외부 전송 없음.
import base64, io, json, random, sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, r"D:\LeafTrace\src")
sys.path.insert(0, r"D:\LeafTrace_work\edge_band_eval")
from eval_edge_band import predict_probs_work  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / (sys.argv[1] if len(sys.argv) > 1 else "result")
C3 = r"D:\LeafTrace\web\dist\model\leaftrace_unet.onnx"  # 웹 C3 16c7e39e
sess = ort.InferenceSession(C3, providers=["CPUExecutionProvider"])
inp = {p["name"]: p for p in json.loads((HERE / "inputs2.json").read_text(encoding="utf-8"))["ab"]}


def overlay(rgb, m):
    o = rgb.copy()
    o[m == 2] = (o[m == 2] * 0.35 + np.array([255, 0, 0]) * 0.65).astype(np.uint8)
    e = cv2.morphologyEx((m >= 1).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    o[e] = (255, 230, 0)
    return o


def uri(rgb):
    ok, b = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(b.tobytes()).decode()


rng = random.Random(20261211)
items = []
names = sorted(inp)
rng.shuffle(names)
for i, n in enumerate(names):
    rgb = cv2.cvtColor(cv2.imread(str(HERE / "data" / "ab" / f"{n}.jpg")), cv2.COLOR_BGR2RGB)
    t = cv2.imread(str(R / "ab" / "masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
    _, p = predict_probs_work(sess, rgb, (256, 256))
    c = p.argmax(0).astype(np.uint8)
    if c.shape != t.shape:
        c = cv2.resize(c, t.shape[::-1], interpolation=cv2.INTER_NEAREST)
    left_is_teacher = rng.random() < 0.5
    L, Rr = (t, c) if left_is_teacher else (c, t)
    items.append({"order": i + 1, "name": n, "relpath": inp[n]["relpath"], "sha256": inp[n]["sha256"],
                  "left": "teacher" if left_is_teacher else "c3", "img": uri(rgb), "a": uri(overlay(rgb, L)), "b": uri(overlay(rgb, Rr))})

html = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>교사 vs C3 비교 (2차 스모크)</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}.row{display:flex;gap:14px;flex-wrap:wrap}
figure{margin:0}figcaption{font-size:13px;color:#bbb;text-align:center}img{width:400px;height:400px;image-rendering:pixelated;border:1px solid #444}
.k span{display:inline-block;margin:6px 8px 6px 0;padding:8px 14px;border:1px solid #555;border-radius:8px;cursor:pointer}.k span.on{background:#2a6;border-color:#2a6}
#bar{height:6px;background:#333;margin:8px 0}#fill{height:6px;background:#2a6}small{color:#aaa}</style>
<h2>병반 칠하기 비교 <small>50장 · 왼쪽/오른쪽 중 병반을 더 잘 칠한 쪽 · 이 파일은 외부로 아무것도 보내지 않습니다</small></h2>
<p><small>잎 테두리(노란 선)는 무시하고 <b>빨간 병반</b>만 보세요. 작은 점을 놓쳤는지, 그늘이나 건강한 부분을 칠했는지가 기준입니다.</small></p>
<div id="info"></div><div id="bar"><div id="fill"></div></div>
<div class="row"><figure><img id="i0"><figcaption>원본</figcaption></figure>
<figure><img id="i1"><figcaption>왼쪽</figcaption></figure><figure><img id="i2"><figcaption>오른쪽</figcaption></figure></div>
<div class="k" id="k"></div>
<p><button id="prev">이전</button> <button id="next">다음</button> <button id="save">CSV 저장</button> <small id="stat"></small></p>
<script>
const DATA = __DATA__;
const LAB = {L:'← 왼쪽이 낫다 (A)', S:'↓ 비슷하다 (S)', R:'→ 오른쪽이 낫다 (D)'};
const KEY='lt_v2_smoke2_ab'; let st=JSON.parse(localStorage.getItem(KEY)||'{}'); let i=0; const $=(x)=>document.getElementById(x);
const res=(d,v)=>v==='S'?'similar':((v==='L')===(d.left==='teacher')?'teacher_win':'c3_win');
function show(){const d=DATA[i];$('i0').src=d.img;$('i1').src=d.a;$('i2').src=d.b;
 $('info').innerHTML=`<b>${d.order} / ${DATA.length}</b> · ${d.name}`;
 $('k').innerHTML=Object.entries(LAB).map(([k,v])=>`<span data-k="${k}" class="${st[d.name]?.v===k?'on':''}">${v}</span>`).join('');
 const n=Object.keys(st).length;$('fill').style.width=(100*n/DATA.length)+'%';$('stat').textContent=`판정 ${n} / ${DATA.length}`;}
function mark(k){const d=DATA[i];st[d.name]={v:k,t:new Date().toISOString()};localStorage.setItem(KEY,JSON.stringify(st));if(i<DATA.length-1)i++;show();}
document.addEventListener('keydown',e=>{const m={ArrowLeft:'L',a:'L',A:'L',ArrowDown:'S',s:'S',S:'S',ArrowRight:'R',d:'R',D:'R'}[e.key];
 if(m){e.preventDefault();mark(m);} else if(e.key==='PageDown'&&i<DATA.length-1){i++;show();} else if(e.key==='PageUp'&&i>0){i--;show();}});
$('k').onclick=e=>{if(e.target.dataset.k)mark(e.target.dataset.k)};$('prev').onclick=()=>{if(i>0){i--;show();}};$('next').onclick=()=>{if(i<DATA.length-1){i++;show();}};
$('save').onclick=()=>{const q=s=>'"'+String(s??'').replace(/"/g,'""')+'"';const lines=['order,name,relpath,sha256,left,choice,result,time'];
 for(const d of DATA){const s=st[d.name]||{};lines.push([d.order,d.name,q(d.relpath),d.sha256,d.left,s.v||'',s.v?res(d,s.v):'',s.t||''].join(','));}
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\n')],{type:'text/csv'}));a.download='ab_smoke2_2026-12-11.csv';a.click();};
const f=DATA.findIndex(d=>!st[d.name]);i=f<0?0:f;show();
</script></html>"""
out = HERE / "ab_teacher_vs_c3_50.html"
out.write_text(html.replace("__DATA__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
print(out, out.stat().st_size, "teacher on left:", sum(d["left"] == "teacher" for d in items))
