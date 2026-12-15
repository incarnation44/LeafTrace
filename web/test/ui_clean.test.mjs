// 웹 화면 정리(fix/web-ui-clean): 설정 기억 범위, 표 복사(TSV), X-Ray 겹침 배치, 단축키·인쇄 규칙
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parsePrefs, PREF_KEY, serializePrefs } from '../src/prefs.js';
import { COLS, toCsv, toTsv } from '../src/record.js';

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8');

test('prefs keep only view mode, opacity and outline (never pixels)', () => {
  assert.equal(PREF_KEY, 'leaftrace.view');
  assert.deepEqual(parsePrefs('{"mode":"xray","alpha":35,"outline":false}'), { mode: 'xray', alpha: 35, outline: false });
  assert.deepEqual(parsePrefs('{"mode":"bad","alpha":300,"outline":"y","rgb":[1,2,3]}'), {});
  assert.deepEqual(parsePrefs('not json'), {});
  assert.deepEqual(parsePrefs(null), {});
  const saved = serializePrefs({ mode: 'mask', alpha: 60, outline: true, rgb: new Uint8Array(9), work: [1, 2] });
  assert.deepEqual(Object.keys(JSON.parse(saved)).sort(), ['alpha', 'mode', 'outline']);
  assert.doesNotMatch(saved, /rgb|work/);
  const main = read('../src/main.js');
  // localStorage에 쓰는 곳은 설정 저장 하나뿐(테마는 theme.js)
  assert.equal((main.match(/localStorage\.setItem/g) || []).length, 1);
  assert.match(main, /localStorage\.setItem\(PREF_KEY, serializePrefs\(p\)\)/);
});

test('TSV copy has the 32 columns, tabs, formula guard and no BOM; CSV unchanged', () => {
  const rec = Object.fromEntries(COLS.map((c) => [c, null]));
  rec.file_path = '잎\t사진\n01.jpg';
  rec.ratio_pct = 3.25;
  rec.qc_flags = '=HYPERLINK("x")';
  const tsv = toTsv([rec]);
  const [head, row] = tsv.split('\r\n');
  assert.equal(head.split('\t').length, 32);
  assert.equal(row.split('\t').length, 32);
  assert.notEqual(tsv.charCodeAt(0), 0xfeff);
  assert.match(row, /잎 사진 01\.jpg/);
  assert.match(row, /'=HYPERLINK/);
  const csv = toCsv([rec]);
  assert.equal(csv.split('\r\n')[0], COLS.join(','));
  assert.notEqual(csv.charCodeAt(0), 0xfeff);
  assert.match(csv, /'=HYPERLINK/);
});

test('X-Ray controls float inside the stage, numbered badges and long guides are gone', () => {
  const html = read('../public/index.html');
  const css = read('../public/app.css');
  const stage = html.slice(html.indexOf('id="drop"'), html.indexOf('id="stageBusy"'));
  assert.match(stage, /id="xrayBar"/, 'X-Ray 바는 스테이지 안에');
  assert.match(css, /\.xray-bar \{\s*position: absolute;/);
  assert.doesNotMatch(html, /step-no/);
  assert.doesNotMatch(html, /class="tips"/);
  assert.match(html, /id="copyTsv"/);
  assert.match(html, /id="helpPop"[\s\S]*id="engineInfo"/, '기술 정보는 도움말 팝오버 안');
  assert.match(html, /진단 도구가 아닙니다/);
  assert.match(html, /NON_DIAGNOSTIC_V1/);
});

test('shortcuts, global drop/paste and print keep-all are wired', () => {
  const main = read('../src/main.js');
  for (const re of [/window\.addEventListener\('paste'/, /window\.addEventListener\('drop'/, /k >= '1' && k <= '4'/,
    /k === 'o' \|\| k === 'O'/, /k === 'p' \|\| k === 'P'/, /ArrowLeft/, /setPeek\(true\)/]) {
    assert.match(main, re);
  }
  const css = read('../public/app.css');
  assert.match(css, /\.report \{ word-break: keep-all;/);
  assert.match(css, /\.rep-cols div \{ display: grid; grid-template-columns: 23mm minmax\(0, 1fr\)/);
});

test('history panel sits outside sticky workbench and wheel zoom requires Ctrl/Meta', () => {
  const html = read('../public/index.html');
  const mainEnd = html.indexOf('</main>');
  const historyIdx = html.indexOf('id="historyPanel"');
  assert.ok(mainEnd > 0 && historyIdx > mainEnd, '최근 계측 패널은 </main> 뒤에 위치해야 sticky 패널과 겹치지 않는다');
  const css = read('../public/app.css');
  assert.doesNotMatch(css, /"history history history"/);
  assert.doesNotMatch(css, /#result\s*\{[^}]*overflow-y:\s*auto/);
  const main = read('../src/main.js');
  assert.match(main, /if \(!state\.last \|\| \(!ev\.ctrlKey && !ev\.metaKey\)\) return;/);
});
