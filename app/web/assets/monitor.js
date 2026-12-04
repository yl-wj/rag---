(() => {
  'use strict';
  const {api,request,toast,statusText} = window.KB;
  const base = api('query'), body = document.getElementById('requestRows'), filter = document.getElementById('filter'), detail = document.getElementById('requestDetail');
  let items = [], loading = false;
  const time = ts => ts ? new Date(ts * 1000).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit',second:'2-digit'}) : '—';
  function cell(row,text,className = '') { const td = document.createElement('td'); td.textContent = text; td.className = className; row.append(td); return td; }
  function render() {
    body.replaceChildren(); const keyword = filter.value.trim().toLowerCase();
    const rows = items.filter(item=>`${item.session_id} ${item.query}`.toLowerCase().includes(keyword));
    if (!rows.length) { const row = document.createElement('tr'); const td = cell(row,keyword ? '没有找到匹配的请求。' : '还没有查询记录，去知识问答开启一次对话吧。','table-empty'); td.colSpan = 7; body.append(row); return; }
    for (const item of rows) {
      const row = document.createElement('tr'), status = cell(row,'');
      const badge = document.createElement('span'); badge.className = 'badge'; badge.dataset.state = item.status; badge.textContent = statusText[item.status] || item.status; status.append(badge);
      const question = cell(row,item.query,'query-cell'); question.title = item.query;
      const sid = cell(row,`${item.session_id.slice(0,17)}…`,'mono muted'); sid.title = item.session_id;
      cell(row,item.latency_ms == null ? '处理中' : `${(item.latency_ms / 1000).toFixed(1)} s`);
      cell(row,`${item.done_count} / ${item.running_count}`,'muted'); cell(row,time(item.updated_at),'muted');
      const action = cell(row,''), button = document.createElement('button'); button.className = 'text-button'; button.textContent = '查看'; button.addEventListener('click',()=>showDetail(item.request_id)); action.append(button); body.append(row);
    }
  }
  async function load(manual = false) {
    if (loading) return; loading = true;
    const button = document.getElementById('refresh'); button.disabled = true;
    try {
      const data = await request(`${base}/query/monitor/recent?limit=200`,{signal:AbortSignal.timeout(8000)});
      items = data.items || []; const summary = data.summary || {};
      for (const name of ['total','completed','failed','processing']) document.getElementById(`metric-${name}`).textContent = summary[name] ?? 0;
      document.getElementById('metric-rate').textContent = summary.success_rate == null ? '—' : `${summary.success_rate}%`;
      document.getElementById('metric-p95').textContent = summary.p95_latency_ms == null ? '—' : (summary.p95_latency_ms / 1000).toFixed(1);
      document.getElementById('connectionNote').hidden = true; document.getElementById('updatedAt').textContent = `更新于 ${time(Date.now()/1000)}`; render();
    } catch(error) { document.getElementById('connectionNote').hidden = false; if (manual) toast(error.message,true); }
    finally { loading = false; button.disabled = false; }
  }
  async function showDetail(id) {
    try {
      const data = await request(`${base}/query/monitor/${encodeURIComponent(id)}`);
      const dl = detail.querySelector('dl'); dl.replaceChildren();
      const fields = [['问题',data.query],['会话',data.session_id],['状态',statusText[data.status] || data.status],['耗时',data.latency_ms == null ? '处理中' : `${(data.latency_ms/1000).toFixed(2)} 秒`],['已完成',(data.done_list || []).join(' → ') || '—'],['进行中',(data.running_list || []).join('、') || '—'],['答案长度',`${data.answer_len || 0} 字符`],['错误',data.error || '无']];
      for (const [label,text] of fields) { const dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = label; dd.textContent = text; dl.append(dt,dd); }
      detail.hidden = false; detail.scrollIntoView({behavior:'smooth',block:'nearest'});
    } catch(error) { toast(error.message,true); }
  }
  document.getElementById('refresh').addEventListener('click',()=>load(true)); filter.addEventListener('input',render);
  document.getElementById('closeDetail').addEventListener('click',()=>{ detail.hidden = true; });
  load(); const timer = setInterval(()=>{ if (!document.hidden) load(); },5000); window.addEventListener('pagehide',()=>clearInterval(timer));
})();
