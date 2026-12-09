// 안전 게이트 확장점(순수 JS). 지금은 아무것도 막지 않는 기본 게이트만 있다.
// 나중에 비잎 사진 차단(문지기)이나 불확실성 구간(CRC 등)을 여기에 꽂는다.
//
// GateAdapter = {
//   name: string,
//   check(ctx) -> Promise<{ allow: boolean, reason?: string,
//                          interval?: { lo: number, hi: number, method: string, coverage?: number } }>
// }
// ctx = { work, workW, workH, masks, quant, qcFlags, record32 } (analyzeRgb 결과 그대로)
// 게이트 오류는 측정을 막지 않고 결과에 error로 남긴다. 게이트는 기록 수치를 바꾸지 않고,
// 화면·배치 표에 "측정 보류"와 이유를 보여 주는 데만 쓴다. 문구는 촬영·입력 조건만 말한다.

export const PASS_THROUGH_GATE = Object.freeze({
  name: 'pass_through',
  async check() {
    return { allow: true };
  },
});

export function isGateAdapter(obj) {
  return !!obj && typeof obj.name === 'string' && typeof obj.check === 'function';
}

/** 게이트를 차례로 돌린다. 하나라도 allow=false면 보류. 구간은 마지막으로 받은 것을 쓴다. */
export async function applyGates(gates, ctx) {
  const results = [];
  const reasons = [];
  let allow = true;
  let interval = null;
  for (const g of gates || []) {
    if (!isGateAdapter(g)) continue;
    try {
      const r = (await g.check(ctx)) || { allow: true };
      results.push({ name: g.name, ...r });
      if (r.allow === false) {
        allow = false;
        if (r.reason) reasons.push(r.reason);
      }
      if (r.interval) interval = r.interval;
    } catch (err) {
      results.push({ name: g.name, allow: true, error: String(err && err.message ? err.message : err) });
    }
  }
  return { allow, reasons, interval, results };
}
