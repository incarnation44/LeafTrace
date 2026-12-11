# 스모크 결과로 육안 검수용 로컬 HTML 한 장을 만든다. 외부 CDN·서버 전송 없음(그림은 data URI로 넣음).
# 순서: 불확실도(TTA 분산) 상위 50장 먼저, 나머지 150장은 고정 시드로 섞음.
# 판정 키: 1 맞음 / 2 과검 / 3 누락 / 4 잎 경계 오류 / 5 판단 어려움. ←/→ 이동. 판정은 브라우저 localStorage에 남고 CSV로 저장.
import base64, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
res = HERE / "result"
summary = json.loads((res / "summary.json").read_text())
inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
meta = {p["name"]: p for p in inputs["pool"]}
b64 = lambda p: base64.b64encode(p.read_bytes()).decode()

rows = []
for r in summary["pool"]:
    m = meta[r["name"]]
    rows.append({**r, "class": m["class"], "relpath": m["relpath"], "sha256": m["sha256"],
                 "img": "data:image/jpeg;base64," + b64(HERE / "data" / "pool" / f"{r['name']}.jpg"),
                 "mask": "data:image/png;base64," + b64(res / "masks" / f"{r['name']}.png"),
                 "prob": "data:image/png;base64," + b64(res / "lesion_prob" / f"{r['name']}.png")})
rows.sort(key=lambda r: -(r["tta_var"] or 0))
top, rest = rows[:50], rows[50:]
random.Random(20261210).shuffle(rest)
order = top + rest
for i, r in enumerate(order):
    r["order"] = i + 1
    r["first50"] = i < 50

html = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>가짜 라벨 육안 검수 (스모크)</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}
.row{display:flex;gap:12px;flex-wrap:wrap}.row figure{margin:0}.row figcaption{font-size:12px;color:#aaa}
canvas{width:384px;height:384px;image-rendering:pixelated;border:1px solid #444}
.keys span{display:inline-block;margin:4px 6px 4px 0;padding:6px 10px;border:1px solid #555;border-radius:6px;cursor:pointer}
.keys span.on{background:#2a6;border-color:#2a6}
#bar{height:6px;background:#333;margin:8px 0}#fill{height:6px;background:#2a6}
small{color:#aaa} textarea{width:780px;height:40px;background:#222;color:#eee}
</style>
<h2>가짜 라벨 육안 검수 <small>스모크 테스트 · 200장 · 이 파일은 외부로 아무것도 보내지 않습니다</small></h2>
<div id="info"></div><div id="bar"><div id="fill"></div></div>
<div class="row">
<figure><canvas id="c0" width="256" height="256"></canvas><figcaption>원본</figcaption></figure>
<figure><canvas id="c1" width="256" height="256"></canvas><figcaption>겹친 결과 (빨강 = 병반 칠함, 노랑 선 = 잎 경계)</figcaption></figure>
<figure><canvas id="c2" width="256" height="256"></canvas><figcaption>병반 확률 (밝을수록 높음)</figcaption></figure>
</div>
<div class="keys" id="keys"></div>
<div><textarea id="memo" placeholder="메모(선택)"></textarea></div>
<p><button id="prev">← 이전</button> <button id="next">다음 →</button> <button id="save">CSV 저장</button>
<label><input type="checkbox" id="alpha" checked> 겹침 표시</label> <small id="stat"></small></p>
<script>
const DATA = __DATA__;
const LABELS = {1:'맞음',2:'병반 과검',3:'병반 누락',4:'잎 경계 오류',5:'판단 어려움'};
const KEY = 'lt_v2_smoke_review';
let st = JSON.parse(localStorage.getItem(KEY) || '{}'); let i = 0;
const $ = (id) => document.getElementById(id);
function load(src){return new Promise(r=>{const im=new Image();im.onload=()=>r(im);im.src=src;});}
async function show(){
  const d = DATA[i]; const [im, mk, pb] = await Promise.all([load(d.img), load(d.mask), load(d.prob)]);
  const W = im.naturalWidth, H = im.naturalHeight;
  for (const id of ['c0','c1','c2']) { $(id).width = W; $(id).height = H; }
  $('c0').getContext('2d').drawImage(im,0,0);
  const c1 = $('c1').getContext('2d'); c1.drawImage(im,0,0);
  const t = document.createElement('canvas'); t.width=W; t.height=H; const tc=t.getContext('2d'); tc.drawImage(mk,0,0);
  const m = tc.getImageData(0,0,W,H).data; const o = c1.getImageData(0,0,W,H);
  if ($('alpha').checked) for (let y=0;y<H;y++) for (let x=0;x<W;x++){ const p=(y*W+x)*4, v=m[p];
    const edge = v>=1 && (x==0||y==0||x==W-1||y==H-1||m[p-4]==0||m[p+4]==0||m[p-W*4]==0||m[p+W*4]==0);
    if (v==2){o.data[p]=255;o.data[p+1]=o.data[p+1]*0.35;o.data[p+2]=o.data[p+2]*0.35;}
    if (edge){o.data[p]=255;o.data[p+1]=230;o.data[p+2]=0;} }
  c1.putImageData(o,0,0);
  const c2=$('c2').getContext('2d'); c2.drawImage(pb,0,0);
  const s = st[d.name] || {};
  $('info').innerHTML = `<b>${d.order} / ${DATA.length}</b> ${d.first50?'<small>(불확실도 상위 50)</small>':''} · ${d.name} · 원본 폴더 ${d.class}<br>`+
    `<small>병반 비율 ${d.ratio==null?'-':d.ratio.toFixed(2)+'%'} · TTA 분산 ${d.tta_var} · 평균 확신도 ${d.mean_conf} · ${d.relpath}</small>`;
  $('keys').innerHTML = Object.entries(LABELS).map(([k,v])=>`<span data-k="${k}" class="${s.v==k?'on':''}">${k} ${v}</span>`).join('');
  $('memo').value = s.memo || '';
  const n = Object.keys(st).length; $('fill').style.width = (100*n/DATA.length)+'%'; stat(n);
}
function stat(n){ const c={}; for (const v of Object.values(st)) c[v.v]=(c[v.v]||0)+1;
  $('stat').textContent = `판정 ${n}장 · ` + Object.entries(LABELS).map(([k,v])=>`${v} ${c[k]||0}`).join(' · ') +
  (n ? ` · 맞음 비율 ${(100*(c[1]||0)/n).toFixed(1)}%` : ''); }
function mark(k){ const d=DATA[i]; st[d.name]={v:Number(k),memo:$('memo').value,t:new Date().toISOString()};
  localStorage.setItem(KEY, JSON.stringify(st)); if (i<DATA.length-1) i++; show(); }
document.addEventListener('keydown', e=>{ if (e.target.tagName==='TEXTAREA') return;
  if (LABELS[e.key]) mark(e.key); else if (e.key==='ArrowRight'&&i<DATA.length-1){i++;show();} else if (e.key==='ArrowLeft'&&i>0){i--;show();} });
$('keys').addEventListener('click', e=>{ if (e.target.dataset.k) mark(e.target.dataset.k); });
$('prev').onclick=()=>{ if(i>0){i--;show();} }; $('next').onclick=()=>{ if(i<DATA.length-1){i++;show();} };
$('alpha').onchange=show; $('memo').onchange=()=>{ const d=DATA[i]; if(st[d.name]){st[d.name].memo=$('memo').value;localStorage.setItem(KEY,JSON.stringify(st));} };
$('save').onclick=()=>{ const q=(s)=>'"'+String(s??'').replace(/"/g,'""')+'"';
  const lines=['order,name,relpath,sha256,class,ratio,tta_var,verdict,verdict_label,memo,time'];
  for (const d of DATA){ const s=st[d.name]||{}; lines.push([d.order,d.name,q(d.relpath),d.sha256,q(d.class),d.ratio,d.tta_var,s.v??'',q(LABELS[s.v]||''),q(s.memo),s.t||''].join(',')); }
  const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\n')],{type:'text/csv'})); a.download='review_smoke_2026-12-10.csv'; a.click(); };
const first = DATA.findIndex(d=>!st[d.name]); i = first<0?0:first; show();
</script></html>"""
lite = [{k: r[k] for k in ("order", "first50", "name", "class", "relpath", "sha256", "ratio", "tta_var", "mean_conf", "img", "mask", "prob")} for r in order]
out = HERE / "review_smoke_200.html"
out.write_text(html.replace("__DATA__", json.dumps(lite, ensure_ascii=False)), encoding="utf-8")
print(out, out.stat().st_size)
