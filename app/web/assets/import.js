(() => {
  'use strict';
  const {api,icon,request,toast,steps,statusText} = window.KB;
  const base = api('import'), input = document.getElementById('fileInput'), drop = document.getElementById('dropZone'), list = document.getElementById('fileList');
  const tasks = [], queue = []; let uploading = false, disposed = false;
  const maxSize = 100 * 1024 * 1024;
  const size = n => n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${(n / 1024).toFixed(1)} KB`;
  function save() { sessionStorage.setItem('kb_import_tasks',JSON.stringify(tasks.filter(t=>t.taskId || t.status === 'completed').slice(-80).map(({name,bytes,taskId,status,done,running,error})=>({name,bytes,taskId,status,done,running,error})))); }
  function update(task, status, percent, error = '') {
    task.status = status; task.error = error;
    const badge = task.el.querySelector('.badge'); badge.dataset.state = status; badge.textContent = statusText[status] || status;
    if (percent !== null) { task.el.querySelector('.file-progress span').style.width = `${percent}%`; task.el.querySelector('[role=progressbar]').setAttribute('aria-valuenow',Math.round(percent)); }
    const errorEl = task.el.querySelector('.file-error'); errorEl.textContent = error; errorEl.hidden = !error;
    task.el.querySelector('.file-actions').hidden = status !== 'failed' || !task.file;
    document.getElementById('totalFiles').textContent = tasks.length;
    document.getElementById('completedFiles').textContent = tasks.filter(t=>t.status === 'completed').length;
    document.getElementById('processingFiles').textContent = tasks.filter(t=>['processing','uploading','pending'].includes(t.status)).length;
    save();
  }
  function row(data) {
    document.getElementById('emptyFiles').hidden = true;
    const task = {...data,done:data.done || [],running:data.running || []};
    task.el = document.createElement('article'); task.el.className = 'file-row';
    task.el.innerHTML = `<div class="file-main"><div class="file-icon">${icon('files')}</div><div class="file-info"><div class="file-name"></div><div class="file-meta"></div></div><span class="badge"></span></div><div class="file-progress" role="progressbar" aria-label="文件处理进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><span></span></div><details class="progress"><summary>等待上传</summary><ul></ul></details><p class="file-error" hidden></p><div class="file-actions" hidden><button type="button" class="text-button">重新上传</button></div>`;
    task.el.querySelector('.file-name').textContent = task.name;
    task.el.querySelector('.file-meta').textContent = `${task.name.split('.').pop().toUpperCase()} · ${size(task.bytes)}`;
    task.el.querySelector('.file-actions button').addEventListener('click',() => { update(task,'pending',0); queue.push(task); drain(); });
    tasks.push(task); list.append(task.el); update(task,task.status || 'pending',task.status === 'completed' ? 100 : 0,task.error); steps(task.el.querySelector('.progress'),task.done,task.running,task.status);
    return task;
  }
  async function poll(task) {
    let errors = 0; const started = Date.now();
    while (!disposed) {
      try {
        const data = await request(`${base}/status/${encodeURIComponent(task.taskId)}`,{signal:AbortSignal.timeout(10000)}); errors = 0;
        task.done = data.done_list || []; task.running = data.running_list || [];
        steps(task.el.querySelector('.progress'),task.done,task.running,data.status);
        update(task,data.status || 'processing',data.status === 'completed' ? 100 : Math.min(94,15 + task.done.length * (task.name.toLowerCase().endsWith('.pdf') ? 10 : 12)),data.error || '');
        if (['completed','failed'].includes(data.status)) return;
      } catch (error) { if (++errors >= 5) { update(task,'failed',null,`进度查询中断：${error.message}`); return; } }
      if (Date.now() - started > 1800000) { update(task,'failed',null,'处理时间超过 30 分钟，请检查服务日志。'); return; }
      await new Promise(resolve=>setTimeout(resolve,1800));
    }
  }
  function upload(task) {
    return new Promise((resolve,reject) => {
      const xhr = new XMLHttpRequest(), form = new FormData(); form.append('files',task.file);
      xhr.open('POST',`${base}/upload`); xhr.timeout = 300000;
      xhr.upload.onprogress = e => { if (e.lengthComputable) update(task,'uploading',Math.round(e.loaded / e.total * 14)); };
      xhr.onerror = () => reject(new Error('上传连接失败，请检查网络后重试。'));
      xhr.ontimeout = () => reject(new Error('上传超时，请重新上传。'));
      xhr.onload = () => {
        try { const data = JSON.parse(xhr.responseText); if (xhr.status < 200 || xhr.status >= 300) throw new Error(typeof data.detail === 'string' ? data.detail : '上传失败。'); if (!data.task_ids?.length) throw new Error('服务没有返回任务编号。'); resolve(data.task_ids[0]); }
        catch(error) { reject(error); }
      };
      xhr.send(form);
    });
  }
  async function drain() {
    if (uploading) return; uploading = true;
    while (queue.length && !disposed) {
      const task = queue.shift();
      try { update(task,'uploading',0); task.taskId = await upload(task); update(task,'processing',15); await poll(task); }
      catch(error) { update(task,'failed',null,error.message); }
    }
    uploading = false;
  }
  function select(files) {
    for (const file of files) {
      if (!/\.(pdf|md)$/i.test(file.name)) { toast(`“${file.name}”格式暂不支持，请选择 PDF 或 Markdown。`,true); continue; }
      if (!file.size || file.size > maxSize) { toast(`“${file.name}”须非空且小于 100 MB。`,true); continue; }
      if (tasks.some(t=>t.name === file.name && t.bytes === file.size && ['pending','processing','uploading'].includes(t.status))) { toast(`“${file.name}”已在处理队列中。`); continue; }
      queue.push(row({name:file.name,bytes:file.size,file,status:'pending'}));
    }
    input.value = ''; drain();
  }
  document.getElementById('chooseFiles').addEventListener('click',()=>input.click());
  input.addEventListener('change',()=>select(input.files));
  ['dragenter','dragover'].forEach(name=>drop.addEventListener(name,e=>{ e.preventDefault(); drop.classList.add('dragover'); }));
  drop.addEventListener('dragleave',e=>{ if (!drop.contains(e.relatedTarget)) drop.classList.remove('dragover'); });
  drop.addEventListener('drop',e=>{ e.preventDefault(); drop.classList.remove('dragover'); select(e.dataTransfer.files); });
  window.addEventListener('dragover',e=>e.preventDefault()); window.addEventListener('drop',e=>e.preventDefault());
  window.addEventListener('pagehide',()=>{ disposed = true; save(); });
  try {
    const previous = JSON.parse(sessionStorage.getItem('kb_import_tasks') || '[]');
    for (const data of previous) { const task = row(data); if (task.taskId && !['completed','failed'].includes(task.status)) poll(task); }
  } catch { sessionStorage.removeItem('kb_import_tasks'); }
})();
