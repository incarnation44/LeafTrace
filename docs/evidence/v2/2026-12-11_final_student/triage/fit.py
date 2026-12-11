# Triage 임계값: 범위 폭(hi-lo) 상한 W, 평균 확신도 하한 C. 4겹으로 고르고 남은 1겹으로 평가(겹 교차)
import json, itertools, statistics as st
d = json.load(open('oof_signals.json', encoding='utf-8'))
EXC = {'MULTI_LEAF', 'LEAF_TOUCHES_BORDER'}; WARN = {'BLUR', 'OVEREXP', 'LOW_CHROMA', 'SPECULAR', 'BG_NONUNIFORM', 'GATE_ZEROED', 'GRADE_AMBIG'}
for a in d: a['err'] = abs(a['ratio'] - a['gt_ratio']); a['w'] = a['hi'] - a['lo']
def tri(a, W, C):
    if a['status'] != 'ok' or EXC & set(a['qc']): return 'retake'
    if WARN & set(a['qc']) or a['w'] > W or a['mean_conf'] < C: return 'review'
    return 'auto'
Ws = [2, 2.5, 3, 3.5, 4, 5, 6, 8, 99]; Cs = [0, 0.9, 0.92, 0.93, 0.94, 0.95]
def score(rows, W, C):
    auto = [a for a in rows if tri(a, W, C) == 'auto']
    return (len(auto) / len(rows), st.mean(a['err'] for a in auto) if auto else 99, auto)
def pick(rows):
    best = None
    for W, C in itertools.product(Ws, Cs):
        share, mae, _ = score(rows, W, C)
        if mae <= 3.0 and (best is None or share > best[0] or (share == best[0] and mae < best[1])): best = (share, mae, W, C)
    return best
full = pick(d); print('all95 pick', full)
cv = []
for f in range(5):
    tr = [a for a in d if a['fold'] != f]; te = [a for a in d if a['fold'] == f]
    b = pick(tr); share, mae, auto = score(te, b[2], b[3]); cv.append((f, b[2], b[3], round(share, 3), round(mae, 3), len(auto)))
print('cv', cv)
autos = [a for f, W, C, *_ in cv for a in d if a['fold'] == f and tri(a, W, C) == 'auto']
print('cv pooled auto share', len(autos) / 95, 'MAE', st.mean(a['err'] for a in autos), 'max', max(a['err'] for a in autos))
W, C = full[2], full[3]
from collections import Counter
cls = Counter(tri(a, W, C) for a in d); print('final', W, C, cls)
for k in ('auto', 'review', 'retake'):
    rs = [a for a in d if tri(a, W, C) == k]; print(k, len(rs), round(st.mean(a['err'] for a in rs), 2) if rs else '-')
print('overall MAE', round(st.mean(a['err'] for a in d), 2))
json.dump({'W': W, 'C': C, 'all95': full[:2], 'cv': cv}, open('fit.json', 'w'))
