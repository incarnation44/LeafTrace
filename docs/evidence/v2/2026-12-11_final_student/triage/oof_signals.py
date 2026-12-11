# 학생 LX 겹 모델로 각 겹의 검증 사진(95장)을 다시 계측해 Triage 신호를 모은다(v2_spike/triage/oof_signals.py에서 모델 경로만 바꿈)
import csv, io, json, zipfile, sys
from leaftrace.unet.ort_runner import UnetOnnxRunner
W = 'D:/LeafTrace_work'
oof = {r['image']: r for r in json.load(open('D:/LeafTrace/docs/evidence/phase4/2026-12-10_track_c2/cv/oof_C2_C0-C3.json', encoding='utf-8'))['C3_last']['per_image']}
split = list(csv.DictReader(open('D:/LeafTrace/docs/evidence/phase4/2026-12-10_track_c2/cv/cv_split.csv', encoding='utf-8')))
z = zipfile.ZipFile(f'{W}/trackC/packages_full/s1_full.zip')
runners = {f: UnetOnnxRunner(f'{W}/v2_student/out/SA_st_lx_f{f}/leaftrace_unet_last.onnx') for f in range(5)}
out = []
for r in split:
    f = int(r['fold'])
    res = runners[f].analyze_image(z.read('leaftrace-train/' + r['image']), display_path=r['image'])
    ex = json.loads(res.extra_json) if isinstance(getattr(res, 'extra_json', None), str) else (res.extra or {})
    o = oof[r['image']]
    out.append({'image': r['image'], 'fold': f, 'disease': r['disease'], 'gt_ratio': o['gt_ratio'], 'oof_pred': o['pred_ratio'],
                'ratio': res.ratio_pct, 'oof_note': 'student LX', 'lo': res.ratio_lo, 'hi': res.ratio_hi, 'grade': res.grade, 'status': res.status,
                'qc': list(res.qc_flags or ()), 'mean_conf': ex.get('mean_confidence'), 'grade_ambig': ex.get('grade_ambig')})
json.dump(out, open(f'{W}/v2_student/triage/oof_signals.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
import statistics as st
print(len(out), 'mean |ratio-C3oof| (참고)', st.mean(abs(a['ratio'] - a['oof_pred']) for a in out), out[0])
