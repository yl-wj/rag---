(() => {
  'use strict';
  const paths = {
    book:'<path d="M3 4.5c3-1 6-.5 9 1.5 3-2 6-2.5 9-1.5v15c-3-1-6-.5-9 1.5-3-2-6-2.5-9-1.5z"/><path d="M12 6v15M6 8l3 1M15 9l3-1"/>',
    chat:'<path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5H4l-2 2V11.5a9.5 9.5 0 1 1 19 0Z"/><path d="M7 10h8M7 14h5"/>',
    files:'<path d="M14 2H5v20h14V7zM14 2v5h5M8 12h8M8 16h5"/>',
    chart:'<path d="M3 3v18h18M7 16v-4M12 16V7M17 16v-7"/>',
    arrow:'<path d="M5 12h14M13 6l6 6-6 6"/>',
    send:'<path d="m5 19 14-14M5 5h14v14"/>',
    plus:'<path d="M12 5v14M5 12h14"/>',
    trash:'<path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7"/>',
    upload:'<path d="M12 16V3M7 8l5-5 5 5M4 15v6h16v-6"/>',
    search:'<circle cx="10" cy="10" r="6"/><path d="m15 15 6 6"/>',
    refresh:'<path d="M20 7v5h-5M4 17v-5h5M6 6a8 8 0 0 1 13 3M5 15a8 8 0 0 0 13 3"/>',
    close:'<path d="m6 6 12 12M6 18 18 6"/>',
    shield:'<path d="m12 2 8 4v6c0 5-8 10-8 10S4 17 4 12V6zM8 12l3 3 5-6"/>',
    spark:'<path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5z"/>',
    tool:'<path d="M14 6a5 5 0 0 0-6 6L2 18l4 4 6-6a5 5 0 0 0 6-6l-4 3-3-3z"/>',
    network:'<rect x="8" y="3" width="8" height="5" rx="1"/><path d="M12 8v5M4 17v-4h16v4M12 13v4"/><path d="M2 17h4v4H2zM10 17h4v4h-4zM18 17h4v4h-4z"/>',
    bulb:'<path d="M9 18h6M10 21h4M8 15a7 7 0 1 1 8 0l-1 3H9z"/>'
  };
  const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${paths[name] || paths.book}</svg>`;
  document.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = icon(el.dataset.icon); });
  const isGateway = document.body.dataset.gateway === 'true';
  const api = kind => isGateway ? `/api/${kind}` : `${location.protocol}//${location.hostname}:${kind === 'query' ? 8008 : 8000}`;
  const page = document.body.dataset.page;
  if (!isGateway) {
    const base = `${location.protocol}//${location.hostname}`;
    document.querySelectorAll('[data-nav]').forEach(a => {
      a.href = a.dataset.nav === 'import' ? `${base}:8000/import` : `${base}:8008/${a.dataset.nav === 'chat' ? 'chat.html' : 'query_monitor.html'}`;
    });
  }
  let toastTimer;
  function toast(message, error = false) {
    let el = document.getElementById('toast');
    if (!el) { el = document.createElement('div'); el.id = 'toast'; el.className = 'toast'; el.setAttribute('role', 'status'); document.body.append(el); }
    el.textContent = message; el.dataset.error = error; el.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { el.hidden = true; }, 5500);
  }
  async function request(url, options = {}) {
    const res = await fetch(url, { signal: AbortSignal.timeout(30000), ...options });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = typeof data.detail === 'string' ? data.detail : `请求失败（${res.status}），请稍后重试。`;
      throw new Error(detail);
    }
    return data;
  }
  async function health() {
    const el = document.getElementById('serviceHealth');
    if (!el) return;
    try { await request(`${api(page === 'import' ? 'import' : 'query')}/health`, {signal:AbortSignal.timeout(5000)}); el.textContent = '服务已连接'; el.dataset.state = 'online'; }
    catch { el.textContent = '服务暂未连接'; el.dataset.state = 'offline'; }
  }
  function steps(details, done = [], running = [], status = '') {
    const labels = {pending:'等待处理',processing:'正在处理',completed:'处理完成',failed:'处理失败'};
    details.querySelector('summary').textContent = `${labels[status] || '处理进度'} · 已完成 ${done.length} 个步骤`;
    const list = details.querySelector('ul'); list.replaceChildren();
    [...done.map(x => [x, 'done']), ...running.map(x => [x, 'running'])].forEach(([text, state]) => {
      const li = document.createElement('li'); li.textContent = `${state === 'done' ? '✓' : '·'} ${text}`; li.className = state; list.append(li);
    });
  }
  window.KB = {icon,api,gateway:isGateway,toast,request,steps,formatTime:ts => new Date(ts ? ts * 1000 : Date.now()).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'}),statusText:{pending:'等待中',uploading:'上传中',processing:'处理中',completed:'已完成',failed:'失败'}};
  health(); const timer = setInterval(health, 30000); window.addEventListener('pagehide', () => clearInterval(timer));
})();
