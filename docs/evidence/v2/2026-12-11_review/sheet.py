import json,sys,cv2,numpy as np
from pathlib import Path
sys.path.insert(0, r"D:\LeafTrace\src"); sys.path.insert(0, r"D:\LeafTrace_work\edge_band_eval")
import onnxruntime as ort
from eval_edge_band import predict_probs_work
H=Path('.'); COLOR=Path(r"D:\LeafTrace\data\raw\ds01_plantvillage\color"); SEG=Path(r"D:\LeafTrace\data\raw\ds01_plantvillage\segmented")
d=json.load(open('diag_review.json',encoding='utf-8')); inp={p['name']:p for p in json.load(open('inputs.json',encoding='utf-8'))['pool']}
sess=ort.InferenceSession(r"D:\LeafTrace\web\dist\model\leaftrace_unet.onnx",providers=['CPUExecutionProvider'])
def ov(rgb,m):
    o=rgb.copy(); o[m==2]=(o[m==2]*0.35+np.array([255,0,0])*0.65).astype(np.uint8)
    e=cv2.morphologyEx((m>=1).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0; o[e]=(255,230,0); return o
sel=[x for x in d if x['verdict']==sys.argv[1] and (len(sys.argv)<3 or x['class'].startswith(sys.argv[2]))][:int(sys.argv[3]) if len(sys.argv)>3 else 6]
rows=[]
for x in sel:
    rel=inp[x['name']]['relpath']; rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(str(COLOR/rel),np.uint8),1),cv2.COLOR_BGR2RGB)
    t=cv2.imread(f"result/masks/{x['name']}.png",0); _,p=predict_probs_work(sess,rgb,(256,256)); c=p.argmax(0).astype(np.uint8)
    sg=list((SEG/Path(rel).parent).glob(Path(rel).stem+'*')); s=cv2.cvtColor(cv2.imdecode(np.fromfile(str(sg[0]),np.uint8),1),cv2.COLOR_BGR2RGB)
    row=np.concatenate([rgb,ov(rgb,t),ov(rgb,c),s],1); cv2.putText(row,f"{x['name']} {x['verdict']} T{x['teacher_ratio']} C3{x['c3_ratio']}",(4,14),0,0.45,(255,255,255),1)
    rows.append(row)
cv2.imwrite(sys.argv[-1] if sys.argv[-1].endswith('.png') else 'sheet.png', cv2.cvtColor(np.concatenate(rows,0),cv2.COLOR_RGB2BGR))
