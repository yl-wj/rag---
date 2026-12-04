(() => {
  'use strict';
  const {api, icon, request, toast, steps, formatTime} = window.KB;
  const base = api('query');
  const input = document.getElementById('question');
  const send = document.getElementById('send');
  const messages = document.getElementById('messages');
  const welcome = document.getElementById('welcome');
  const scroller = document.getElementById('chatScroll');
  const streamOption = document.getElementById('streamOption');
  const controls = [...document.querySelectorAll('[data-session-action]')];
  let sessionId = localStorage.getItem('kb_session_id') || newSessionId();
  let busy = false, source = null, streamTimer;
  localStorage.setItem('kb_session_id', sessionId);
  function newSessionId() { return `sess-${crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)}`; }
  function scroll(force = false) { if (force || scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 180) scroller.scrollTop = scroller.scrollHeight; }
  function setBusy(value) { busy = value; send.disabled = value; controls.forEach(b => b.disabled = value); streamOption.disabled = value; send.setAttribute('aria-label',value ? '正在生成回答' : '发送问题'); }
  function message(role, text = '', ts) {
    welcome.hidden = true;
    const article = document.createElement('article'); article.className = `message ${role}`;
    article.innerHTML = `<div class="message-avatar">${role === 'user' ? '你' : icon('book')}</div><div class="message-body"><div class="message-label"><span>${role === 'user' ? '你' : '言陵智库'}</span><time></time></div><div class="answer"></div></div>`;
    article.querySelector('time').textContent = formatTime(ts);
    article.querySelector('.answer').textContent = text;
    messages.append(article); return article;
  }
  function imageUrl(raw) {
    try {
      let url = new URL(String(raw).trim(), location.origin);
      if (!['http:','https:'].includes(url.protocol)) return null;
      if (isGateway() && (url.hostname === 'minio' || (['localhost','127.0.0.1'].includes(url.hostname) && url.port === '9000'))) return `/files${url.pathname}`;
      return url.href;
    } catch { return null; }
  }
  function isGateway() { return window.KB.gateway; }
  function renderAnswer(article, answer, images = []) {
    const content = article.querySelector('.answer');
    let text = String(answer || '处理完成，暂未返回回答。');
    const marker = /【\s*图片\s*】|\[\s*图片\s*\]/.exec(text);
    if (marker) { images = [...images,...(text.slice(marker.index).match(/(?:https?:\/\/|\/files\/)[^\s<>]+/g) || [])]; text = text.slice(0,marker.index).trimEnd(); }
    content.textContent = text;
    const unique = [...new Set(images.map(imageUrl).filter(Boolean))];
    if (unique.length) {
      const gallery = document.createElement('div'); gallery.className = 'answer-images';
      unique.forEach(url => {
        const link = document.createElement('a'); link.href = url; link.target = '_blank'; link.rel = 'noopener noreferrer';
        const image = document.createElement('img'); image.src = url; image.alt = '知识库参考图片，点击查看原图'; image.loading = 'lazy';
        image.addEventListener('error', () => { image.remove(); link.textContent = '查看参考图片'; });
        link.append(image); gallery.append(link);
      });
      content.append(gallery);
    }
  }
  function finish(article, answer, images = [], error = '') {
    clearTimeout(streamTimer); if (source) { source.close(); source = null; }
    article.querySelector('.thinking')?.remove();
    if (error) { const el = article.querySelector('.answer'); el.textContent = `本次处理未完成：${error}`; el.classList.add('error'); }
    else renderAnswer(article, answer, images);
    const progress = article.querySelector('.progress'); if (progress) progress.open = false;
    setBusy(false); scroll(); input.focus();
  }
  function watchStream(article, id) {
    let answer = '', settled = false;
    source = new EventSource(`${base}/stream/${encodeURIComponent(id)}`);
    const complete = (text, images, error) => { if (settled) return; settled = true; finish(article,text,images,error); };
    function touch() { clearTimeout(streamTimer); streamTimer = setTimeout(() => complete(answer,[],'等待时间过长，请稍后重新提问。'),180000); }
    const listen = (event, handler) => source.addEventListener(event, e => {
      if (!e.data || settled) return;
      try { touch(); handler(JSON.parse(e.data)); }
      catch { complete(answer,[],'回答数据解析失败，请重试。'); }
    });
    listen('ready', () => {});
    listen('progress', d => steps(article.querySelector('.progress'),d.done_list,d.running_list,d.status));
    listen('delta', d => { article.querySelector('.thinking')?.remove(); answer += d.delta || ''; article.querySelector('.answer').textContent = answer; scroll(); });
    listen('final', d => complete(d.answer ?? answer,d.image_urls || [],d.error || ''));
    listen('error', d => complete(answer,[],d.error || '处理失败，请重试。'));
    source.onerror = e => { if (!e.data) complete(answer,[],'连接已中断，可以刷新页面查看已保存的回答。'); };
    touch();
  }
  async function submit(event) {
    event.preventDefault(); if (busy) return;
    const text = input.value.trim(); if (!text) { input.focus(); return; }
    setBusy(true); input.value = ''; resize(); message('user',text);
    const article = message('assistant');
    article.querySelector('.message-body').insertAdjacentHTML('beforeend','<div class="thinking">正在查阅知识库…</div><details class="progress" open><summary>等待处理</summary><ul></ul></details>');
    scroll(true);
    try {
      const stream = streamOption.checked;
      const data = await request(`${base}/query`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:text,session_id:sessionId,is_stream:stream}),signal:AbortSignal.timeout(600000)});
      if (stream) watchStream(article,data.session_id);
      else { steps(article.querySelector('.progress'),data.done_list || [],[], 'completed'); finish(article,data.answer,data.image_urls || []); }
    } catch (error) { finish(article,'',[],error.message); }
  }
  let historyLoading = true;
  async function loadHistory() {
    send.disabled = true;
    try {
      const data = await request(`${base}/history/${encodeURIComponent(sessionId)}?limit=40`,{signal:AbortSignal.timeout(8000)});
      for (const item of data.items || []) { const el = message(item.role === 'user' ? 'user' : 'assistant',item.text || '',item.ts); if (item.role !== 'user') renderAnswer(el,item.text,item.image_urls || []); }
      if (messages.children.length) scroll(true);
    } catch { toast('暂时无法读取历史对话，服务连接后可刷新重试。',true); }
    finally { historyLoading = false; send.disabled = false; }
  }
  function resetMessages() { messages.replaceChildren(); welcome.hidden = false; input.value = ''; resize(); scroller.scrollTo({top:0,behavior:'instant'}); input.focus({preventScroll:true}); }
  document.getElementById('chatForm').addEventListener('submit',e => { if (historyLoading) { e.preventDefault(); return; } submit(e); });
  input.addEventListener('keydown',e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); document.getElementById('chatForm').requestSubmit(); } });
  function resize() { input.style.height = 'auto'; input.style.height = `${Math.min(input.scrollHeight,160)}px`; }
  input.addEventListener('input', resize);
  document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click',() => { input.value = button.dataset.question; resize(); input.focus(); }));
  document.getElementById('newSession').addEventListener('click', () => { if (busy || historyLoading) return; sessionId = newSessionId(); localStorage.setItem('kb_session_id',sessionId); resetMessages(); toast('已开启新的对话。'); });
  document.getElementById('clearHistory').addEventListener('click',async () => {
    if (busy || historyLoading || !messages.children.length) return;
    if (!window.confirm('清空当前会话的全部聊天记录？')) return;
    setBusy(true);
    try { await request(`${base}/history/${encodeURIComponent(sessionId)}`,{method:'DELETE'}); resetMessages(); toast('当前会话已清空。'); }
    catch (error) { toast(error.message,true); }
    finally { setBusy(false); }
  });
  window.addEventListener('pagehide',() => { source?.close(); clearTimeout(streamTimer); });
  loadHistory();
})();
