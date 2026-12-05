// 라이트/다크 테마. 저장값이 없으면 시스템 설정(auto)을 따른다.
const KEY = 'leaftrace.theme';
const root = document.documentElement;

function systemDark() {
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
}

export function currentTheme() {
  const t = root.dataset.theme;
  if (t === 'light' || t === 'dark') return t;
  return systemDark() ? 'dark' : 'light';
}

function apply(theme) {
  root.dataset.theme = theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = currentTheme() === 'dark' ? '#0f172a' : '#14532d';
}

let saved = null;
try { saved = localStorage.getItem(KEY); } catch { /* 저장소 막힘 */ }
apply(saved === 'light' || saved === 'dark' ? saved : 'auto');

function wire() {
  const btn = document.getElementById('themeToggle');
  if (!btn) return;
  btn.addEventListener('click', () => {
    const next = currentTheme() === 'dark' ? 'light' : 'dark';
    apply(next);
    try { localStorage.setItem(KEY, next); } catch { /* 무시 */ }
  });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wire);
else wire();
