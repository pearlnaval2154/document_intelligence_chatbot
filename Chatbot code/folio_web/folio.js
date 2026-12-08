const icons = {
  plus:'M12 5v14M5 12h14', home:'m3 10 9-7 9 7v10H3z', library:'M4 4h4v16H4zM10 4h4v16h-4zM16 5l3-1 4 15-4 1z',
  pin:'M9 3h6l-1 6 4 4H6l4-4zM12 13v8', file:'M6 3h8l4 4v14H6zM14 3v5h4', upload:'M12 16V3m-5 5 5-5 5 5M5 20h14',
  dots:'M5 12h.1m6.9 0h.1m6.9 0h.1', pencil:'m5 15 11-11 4 4L9 19l-5 1zM14 6l4 4', trash:'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 10v6m4-6v6',
  search:'M16 16l5 5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0z', down:'m6 9 6 6 6-6', left:'m15 6-6 6 6 6', right:'m9 6 6 6-6 6',
  clip:'M8 13l6-6a3 3 0 0 1 4 4l-8 8a5 5 0 0 1-7-7l9-9', close:'m6 6 12 12M18 6 6 18', menu:'M4 6h16M4 12h16M4 18h16',
  danger:'M12 3 2.5 20h19L12 3zM12 9v5m0 3h.01', stop:'M7 7h10v10H7z',
  check:'m5 12 4 4L19 6', download:'M12 3v13m-5-5 5 5 5-5M5 20h14', minus:'M5 12h14',
  retry:'M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7',
};
const el = (selector) => document.querySelector(selector);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const icon = (name) => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[name] || ''}"/></svg>`;
const attr = (name, value) => value ? ` ${name}` : '';
const INITIAL_QUESTIONS = ['Summarize the key points', 'List every deadline and date', 'Explain this in plain language'];
const PENDING = new Set(['Waiting', 'Indexing']);
const errors = new Set(["Can't read", 'Password needed']);
const statusClasses = {Ready:'ready', Indexing:'indexing', Waiting:'waiting', "Can't read":'unreadable', 'Password needed':'password'};
const state = {
  files:[], chats:[], screen:'home', chat:null, active:null, menu:null, rename:null, renameDraft:'', viewer:null,
  libraryView:false, showPdf:true, mobileViewer:false, mobileNav:false, batch:[], uploads:[], now:0, fetchedAt:0,
  fileRename:null, libraryFilter:'All', librarySearch:'', pickerSearch:'', pickerSelected:new Set(), draft:{}, pending:{},
  queuedPrompt:'', fixOpen:new Set(), fixing:new Set(), addedChips:{}, uploadTarget:null, replacement:null, scrollChat:false,
};
const highlights = new Map();
const pageLayouts = new Map();
let pageObserver;
const passwordDrafts = new Map();
const latest = (id) => state.files.find((file) => file.id === id);
const current = () => state.chats.find((chat) => chat.id === state.active);
const chatPath = (id, suffix='') => `/api/chats/${encodeURIComponent(id)}${suffix}`;
const filePath = (id, suffix='') => `/api/files/${encodeURIComponent(id)}${suffix}`;

class FolioError extends Error {
  constructor(message, status) {
    super(message);
    this.status=status;
  }
}

async function api(path, {method='GET', data, form}={}) {
  const response = await fetch(path, {
    method, headers: data ? {'Content-Type':'application/json'} : {},
    body: form ?? (data ? JSON.stringify(data) : undefined), cache:'no-store',
  });
  let result;
  try { result = await response.json(); } catch { throw new FolioError('Folio could not complete the request. Try again.', response.status); }
  if (!response.ok) throw new FolioError(result.error || 'Folio could not complete the request. Try again.', response.status);
  return result;
}

function action(name, label, options={}) {
  const {symbol, id, cls='', disabled=false, expanded, type='button'} = options;
  const isIcon = cls.includes('icon-button');
  return `<button type="${type}" class="${isIcon ? '' : 'button '}${cls}" data-action="${name}"${id ? ` data-id="${esc(id)}"` : ''}${attr('disabled', disabled)}${expanded === undefined ? '' : ` aria-expanded="${expanded}"`}${isIcon ? ` title="${esc(label)}" aria-label="${esc(label)}"` : ''}>${symbol ? icon(symbol) : ''}${isIcon ? '' : esc(label)}</button>`;
}
const status = (file, numeric=false) => `<span class="status ${statusClasses[file.status]}">${esc(file.status)}${numeric && file.status === 'Indexing' ? ` ${file.progress}%` : ''}</span>`;
const fileIcon = (file) => `<span class="doc-icon${errors.has(file.status) ? ' error' : ''}">${icon('file')}</span>`;
const pages = (file) => file.pages ? `${file.pages} ${file.pages === 1 ? 'page' : 'pages'}` : '';
const size = (file) => file.size >= 1024**2 ? `${(file.size / 1024**2).toFixed(1)} MB` : `${Math.max(1, Math.round(file.size / 1024))} KB`;
function added(file) {
  const date = new Date(file.added.replace(' ', 'T') + 'Z');
  const today = new Date(), yesterday = new Date(); yesterday.setDate(today.getDate() - 1);
  if (date.toDateString() === today.toDateString()) return 'Today';
  if (date.toDateString() === yesterday.toDateString()) return 'Yesterday';
  return new Intl.DateTimeFormat(undefined,{day:'numeric',month:'short'}).format(date);
}

function fileDetails(file) {
  const time=new Date(file.added.replace(' ', 'T')+'Z');
  const date=new Intl.DateTimeFormat(undefined,{dateStyle:'medium',timeStyle:'medium'}).format(time);
  const repeated=state.files.filter((row)=>row.name===file.name).length>1;
  return `${date} · ${file.size.toLocaleString()} bytes${repeated?` · Upload ${file.upload_number}`:''}`;
}

function libraryName(file) {
  if (state.fileRename===file.id) {
    return `<form class="rename-file" data-file="${esc(file.id)}"><input class="input" id="rename-file" value="${esc(file.name)}" aria-label="PDF display name" maxlength="220" required>
      ${action('save-file-name','Save',{type:'submit',cls:'small'})}</form>`;
  }
  return `<div class="filename">${esc(file.name)}</div><div class="muted small-text">${esc(fileDetails(file))}</div>`;
}

function sidebar() {
  const row = (chat) => state.rename === chat.id ? `<form class="rename" data-chat="${esc(chat.id)}"><input id="rename" class="input" aria-label="Rename chat" value="${esc(state.renameDraft)}" maxlength="80" required><small>Enter to save, Esc to cancel</small></form>` :
    `<div class="chat-row${state.active === chat.id && state.screen === 'chat' ? ' active' : ''}"><button class="chat-link" data-action="open-chat" data-id="${esc(chat.id)}" title="${esc(chat.title)}">${chat.pinned ? icon('pin') : ''}<span>${esc(chat.title)}</span></button>${action('chat-menu','Chat options',{id:chat.id,symbol:'dots',cls:'icon-button tiny row-menu',expanded:state.menu===`chat:${chat.id}`})}${state.menu===`chat:${chat.id}` ? `<div class="popover chat-menu">${menuItem('pin',chat.pinned?'Unpin chat':'Pin chat','pin',chat.id)}${menuItem('rename','Rename','pencil',chat.id)}${menuItem('delete-chat','Delete chat','trash',chat.id,true)}</div>` : ''}</div>`;
  const nav = (screen, label, symbol, active) => `<button data-action="navigate" data-id="${screen}" class="${active?'active':''}"${active?' aria-current="page"':''}>${icon(symbol)}${label}</button>`;
  const pinned = state.chats.filter((chat) => chat.pinned), recent = state.chats.filter((chat) => !chat.pinned);
  return `<aside class="sidebar${state.mobileNav?' mobile-open':''}"><button class="brand" data-action="navigate" data-id="home">Folio</button>
    ${action('new-chat','New chat',{symbol:'plus',cls:'primary new-chat'})}
    <nav class="nav" aria-label="Workspace">${nav('home','Home','home',['home','processing'].includes(state.screen))}${nav('library','Library','library',state.screen==='library')}</nav>
    <div class="chat-list">${pinned.length?'<div class="sidebar-label">Pinned</div>'+pinned.map(row).join(''):''}<div class="sidebar-label">Recent</div>${recent.map(row).join('')}</div>
    <div class="workspace">${icon('file')}Your workspace</div></aside>`;
}

function menuItem(name, label, symbol, id='', danger=false) {
  return `<button type="button" class="menu-option${danger?' red':''}" data-action="${name}"${id?` data-id="${esc(id)}"`:''}>${icon(symbol)}${esc(label)}</button>`;
}

function mobileTop() {
  return `<div class="mobile-top desktop-hide">${action('mobile-nav','Open navigation',{symbol:'menu',cls:'icon-button'})}<button class="brand" data-action="navigate" data-id="home">Folio</button></div>`;
}

function documentRow(file, button) {
  return `<div class="doc-row">${fileIcon(file)}<div><div class="filename">${esc(file.name)}</div><div class="muted small-text">${esc([pages(file), `added ${added(file).toLowerCase()}`].filter(Boolean).join(', '))}</div></div>${button}</div>`;
}

function home() {
  const recent = state.files.slice(0, 4);
  return `<section class="page-wrap">${mobileTop()}<h1 class="page-title">Ask your documents anything.</h1>
    <p class="page-intro">Upload PDFs, ask in plain language, and every answer points to the page it came from.</p>
    <div class="dropzone" data-drop="home"><span class="drop-icon">${icon('upload')}</span><div><h2 class="drop-heading">Drop PDFs here to upload</h2><p class="muted small-text">Up to 10 files, 50 MB each</p></div>${action('browse','Browse files',{id:'home',cls:'primary'})}</div>
    <div class="suggested"><span class="muted small-text">Try asking:</span>${INITIAL_QUESTIONS.map((q) => action('suggest',q,{id:q,cls:'small'})).join('')}</div>
    <h2 class="section-label">Recent documents</h2><div class="list-card">${recent.length ? recent.map((file) => documentRow(file, action(errors.has(file.status)?'focus-fix':'open-file',errors.has(file.status)?'Fix':'Open',{id:file.id,cls:'small',disabled:PENDING.has(file.status)}))).join('') : '<p class="empty-note">Uploaded PDFs will appear here.</p>'}</div></section>`;
}

// ---- Upload and reading progress -------------------------------------------------------------
// The bar always shows a real count (bytes, pages, sections, words) reported by the server, never a timer.
const SUMMARY_STAGES = new Set(['summary-wait','paused','summary','summary-writing','windows']);
const mb = (bytes) => bytes >= 1024**2 ? `${(bytes/1024**2).toFixed(1)} MB` : `${Math.max(1,Math.round(bytes/1024))} KB`;
const serverNow = () => state.now + (Date.now() - state.fetchedAt) / 1000;

function errorCode(file) {
  if (file.error_code) return file.error_code;
  if (file.status === 'Password needed') return 'password';
  if (file.error === 'No selectable text found') return 'scanned';
  if (/between 1 and \d+ pages/.test(file.error || '')) return 'too_many_pages';
  return 'failed';
}

function stageLabel(file) {
  const {stage, done=0, total=0} = file;
  if (file.status === 'Waiting') return file.ahead ? `Waiting, ${file.ahead} ${file.ahead===1?'file':'files'} ahead` : 'Waiting to start';
  if (stage === 'checking') return total ? `Checking file, page ${done} of ${total}` : 'Checking file';
  // While a batch is being read the label names the next page or section in progress, never "0 of N".
  const next = Math.min(total, done + 1);
  if (stage === 'reading') return `${(file.step || '').startsWith('Reading scanned') ? 'Reading scanned page' : 'Reading page'} ${next} of ${total}`;
  if (stage === 'indexing') return total && done >= total ? 'Finalising' : `Indexing section ${next} of ${total}`;
  // After a PDF is ready to chat, Folio keeps preparing it quietly (saved readings, summary); none of that is shown.
  if (SUMMARY_STAGES.has(stage)) return 'Finalising';
  return 'Getting started';
}

function percentFor(file) {
  if (file.status === 'Waiting') return 0;
  if (file.stage === 'summary-wait' || file.stage === 'paused') return 95;
  if (file.stage === 'summary') return 95 + Math.round(3 * Math.min(1, (file.done || 0) / Math.max(1, file.total)));
  if (file.stage === 'summary-writing') return 98 + Math.round(2 * Math.min(1, (file.done || 0) / 200));
  if (file.stage === 'windows') return 99;
  return Math.max(20, file.progress || 0);
}

// Seconds since the count last moved, ignoring stages where the file is simply waiting its turn.
function idleSeconds(file) {
  if (!file.moved || !state.now || file.status === 'Waiting' || ['summary-wait','paused'].includes(file.stage)) return 0;
  return Math.max(0, serverNow() - file.moved);
}

// What a row shows while work is in progress: bar position, labels, and how worried to look.
function progressInfo(file) {
  if (file.uploading) {
    const fraction = file.size ? file.loaded / file.size : 0;
    if (file.queued) return {percent:0, label: file.ahead ? `Waiting to upload, ${file.ahead} ${file.ahead===1?'file':'files'} ahead` : 'Waiting to upload', right:'', tone:'waiting'};
    return {percent:20*fraction, label:`Uploading ${mb(file.loaded)} of ${mb(file.size)}`, right:`${Math.round(100*fraction)}%`, tone:'normal'};
  }
  const working = PENDING.has(file.status);       // a PDF that can be chatted with is complete
  if (!working) return null;
  const label = stageLabel(file);
  const idle = idleSeconds(file);
  const reading = PENDING.has(file.status);
  let tone = file.status === 'Waiting' || ['summary-wait','paused'].includes(file.stage) ? 'waiting' : 'normal';
  let shown = label;
  if (idle >= 10) shown = reading ? `Still working, ${label.charAt(0).toLowerCase()}${label.slice(1)}. Large pages take longer.` : `Still working, ${label.charAt(0).toLowerCase()}${label.slice(1)}`;
  if (reading && idle >= 30) tone = 'slow';
  if (reading && idle >= 60) tone = 'stalled';
  return {percent:percentFor(file), label:shown, right:'', tone};
}

function progressBar(info, name) {
  return `<div class="bar ${info.tone}" role="progressbar" aria-label="${esc(name)} progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(info.percent)}"><span style="width:${Math.min(100,Math.max(0,info.percent)).toFixed(1)}%"></span></div>`;
}

const ERROR_TEXT = {
  scanned:['No selectable text found','This looks like a scanned or handwritten PDF. Run OCR and Folio will answer questions about it, but its answers can\'t link to the exact text on the page. Or upload a version with selectable text.'],
  password:['This file is password protected','Enter its password to unlock it. Folio keeps an unlocked copy, not your password.'],
  not_pdf:["This file isn't a PDF",'It may be another kind of file renamed to .pdf. Upload the original PDF instead.'],
  damaged:['This PDF is damaged',"Its contents can't be opened. Download or export it again, then replace it."],
  too_large:['This file is too large','Folio takes PDFs up to 50 MB. Compress it or split it into smaller PDFs.'],
  too_many_pages:['This PDF has too many pages','Split it into smaller PDFs (up to 500 pages each) and upload those.'],
  empty:['This file is empty','Upload a copy of the PDF that contains its pages.'],
  ocr_empty:['No readable text found',"Even OCR couldn't find text on these pages. Upload a clearer scan."],
  failed:["Couldn't finish reading this file",'Folio tried twice. Retry, or replace the file.'],
};

// Only problems a person can fix are shown; everything else is retried by Folio first.
function errorBox(file) {
  const code = errorCode(file);
  const busy = state.fixing.has(file.id);
  const [title, help] = ERROR_TEXT[code] || ERROR_TEXT.failed;
  const detail = code === 'too_many_pages' && file.error && !/between 1 and/.test(file.error) ? `${file.error} ` : '';
  const remove = action('remove-file','Remove file',{id:file.id,cls:'small',disabled:busy});
  const replace = action('replace','Replace file',{id:file.id,cls:'small',disabled:busy});
  if (code === 'password') return `<div class="error-panel password"><strong>${icon('danger')} ${title}</strong><p>${help}</p><form class="unlock-form" data-file="${esc(file.id)}"><input class="input" id="password-${esc(file.id)}" aria-label="PDF password" type="password" value="${esc(passwordDrafts.get(file.id) || '')}" placeholder="Enter password" autocomplete="off" required>${action('unlock','Unlock file',{cls:'primary small',type:'submit',disabled:busy})}${remove}</form></div>`;
  const first = code === 'scanned' ? action('ocr','Run OCR',{id:file.id,cls:'primary small',disabled:busy}) : code === 'failed' ? action('retry-file','Retry',{id:file.id,cls:'primary small',disabled:busy}) : '';
  return `<div class="error-panel" role="alert"><strong>${icon('danger')} ${title}</strong><p>${esc(detail)}${help}</p><div class="button-row">${first}${replace}${remove}</div></div>`;
}

// A stalled read: amber after 30 seconds without movement, red with an error box after 60.
function stallBox(file, info) {
  if (info?.tone === 'slow') return `<div class="stall-note"><span>Taking longer than usual</span><div class="button-row">${action('retry-file','Retry this file',{id:file.id,cls:'small'})}${action('cancel-file','Cancel',{id:file.id,cls:'small'})}</div></div>`;
  if (info?.tone === 'stalled') return `<div class="error-panel" role="alert"><strong>${icon('danger')} Couldn't finish reading this file</strong><p>Retry, or replace the file.</p><div class="button-row">${action('retry-file','Retry',{id:file.id,cls:'primary small'})}${action('replace','Replace file',{id:file.id,cls:'small'})}</div></div>`;
  return '';
}

function dotTone(file) {
  if (file.uploading || PENDING.has(file.status)) return file.status === 'Waiting' || file.queued ? 'waiting' : 'working';
  if (errors.has(file.status)) return 'problem';
  return 'ready';
}

function uploadRows(filter=()=>true) {
  return state.uploads.filter(filter).map((entry, index, all) => ({
    id:`up:${entry.key}`, key:entry.key, name:entry.name, size:entry.size, loaded:entry.loaded, uploading:true,
    queued:entry.state === 'queued', ahead:all.slice(0,index).filter((other)=>other.chatId===entry.chatId).length, status:'Uploading',
  }));
}

// One row per PDF: name and details, then whatever the current state needs (bar, error box or actions).
function fileRow(file, {compact=false}={}) {
  const info = progressInfo(file);
  const failed = errors.has(file.status);
  const details = file.uploading ? mb(file.size) : [pages(file), size(file)].filter(Boolean).join(', ');
  const when = !compact && file.added ? `Added ${added(file).toLowerCase()}${file.chat_name ? ` in ${file.chat_name}` : ''}` : '';
  let actions = '';
  if (file.uploading) actions = action('cancel-upload','Cancel upload',{id:file.key,symbol:'close',cls:'icon-button tiny'});
  else if (PENDING.has(file.status)) actions = action('cancel-file','Cancel',{id:file.id,symbol:'close',cls:'icon-button tiny'});
  else if (file.status === 'Ready') actions = `${info ? '' : '<span class="status ready">Ready</span>'}${compact ? '' : `${action('open-file','Open',{id:file.id,cls:'small'})}${action('remove-file','Remove from Library',{id:file.id,symbol:'trash',cls:'icon-button tiny'})}`}`;
  else if (failed) actions = status(file);
  const renaming = !compact && !file.uploading && state.fileRename === file.id;
  const name = renaming ? libraryName(file) : `<div class="filename">${esc(file.name)}</div>`;
  const meta = renaming ? '' : `<div class="muted small-text">${esc([details, when].filter(Boolean).join(' · '))}</div>`;
  return `<div class="file-row${failed ? ' failed' : ''}" data-row="${esc(file.id)}"><span class="state-dot ${dotTone(file)}" title="${esc(file.uploading ? 'Uploading' : file.status)}"></span>${fileIcon(file)}
    <div class="file-main"><div class="file-top"><div class="file-name">${name}${meta}</div><div class="file-actions">${actions}</div></div>
    ${info ? `${progressBar(info, file.name)}<div class="bar-labels"><span>${esc(info.label)}</span><span>${esc(info.right || '')}</span></div>${stallBox(file, info)}` : ''}
    ${failed ? errorBox(file) : ''}</div></div>`;
}

function batchFiles() {
  const uploads = new Map(uploadRows((entry)=>entry.target==='home').map((row)=>[row.id,row]));
  return state.batch.map((id)=>uploads.get(id) || latest(id)).filter(Boolean);
}

function stageSteps(file) {
  const order = ['Uploaded','Read text','Indexing','Ready to chat'];
  const reached = file.uploading ? 0 : file.status === 'Waiting' || ['checking','reading'].includes(file.stage) && PENDING.has(file.status) ? 1 : PENDING.has(file.status) ? 2 : 4;
  const current = file.uploading ? 0 : reached;
  return `<div class="steps">${order.map((label, i) => i < reached ? `<span class="done">${icon('check')} ${label}</span>` : i === current ? `<span class="current">${label}</span>` : `<span>${label}</span>`).join('')}</div>`;
}

function processing() {
  const batch = batchFiles();
  const ready = batch.filter((file) => file.status === 'Ready').length;
  const failed = batch.filter((file) => errors.has(file.status)).length;
  const pending = batch.some((file) => file.uploading || PENDING.has(file.status));
  const title = failed ? `${failed} ${failed===1?'file needs':'files need'} your attention` : pending ? 'Preparing your documents' : 'Your documents are ready';
  const description = failed ? 'The rest are ready. Fix these to include them in your chat.' : pending ? 'You can start chatting as soon as one file is ready.' : 'Start a chat with them, or upload more.';
  const entries = batch.map((file) => `<div class="process-entry">${fileRow(file,{compact:true})}${file.uploading || PENDING.has(file.status) ? stageSteps(file) : ''}</div>`);
  return `<section class="page-wrap spaced">${mobileTop()}<h1 class="page-title compact">${title}</h1><p class="page-intro compact">${description}</p><div class="list-card process-card">${entries.join('') || '<p class="empty-note">There are no files in this upload.</p>'}</div><div class="button-row process-actions">${action('chat-ready',`${failed?'Continue':'Chat'} with ${ready} ready ${ready===1?'file':'files'}`,{cls:'primary',disabled:!ready})}${pending?action('cancel-uploads','Cancel uploads'):action('navigate','Back to Home',{id:'home'})}${failed?'<span class="muted small-text">Files with problems stay out of your chat until fixed.</span>':''}</div></section>`;
}

function searchBox(id, value, placeholder) {
  return `<label class="search-box">${icon('search')}<input class="input" type="search" id="${id}" aria-label="${placeholder}" placeholder="${placeholder}" value="${esc(value)}"></label>`;
}

function inProgress(file) {
  return file.uploading || PENDING.has(file.status);
}

function library() {
  const all = [...uploadRows(), ...state.files];
  const matches = (file) => {
    if (!file.name.toLowerCase().includes(state.librarySearch.toLowerCase())) return false;
    if (state.libraryFilter === 'Ready') return file.status === 'Ready';
    if (state.libraryFilter === 'In progress') return inProgress(file);
    if (state.libraryFilter === 'Needs attention') return errors.has(file.status) || ['slow','stalled'].includes(progressInfo(file)?.tone);
    return true;
  };
  const rows = all.filter(matches).map((file)=>fileRow(file)).join('');
  const working = all.filter(inProgress).length;
  const content = `<section class="page-wrap spaced">${mobileTop()}<div class="library-heading"><div><h1 class="page-title compact">Library</h1><p class="muted small-text">${state.files.length} ${state.files.length===1?'document':'documents'}${working?`, ${working} in progress`:''}</p></div>${action('browse','Add PDFs',{id:'library',cls:'primary'})}</div>
    <div class="library-tools">${searchBox('library-search',state.librarySearch,'Search by name')}${['All','Ready','In progress','Needs attention'].map((name)=>action('filter',name,{id:name,cls:`filter small${state.libraryFilter===name?' active':''}`})).join('')}</div>
    <div class="list-card file-list">${rows || '<p class="empty-note">No documents match this view.</p>'}</div></section>`;
  return state.libraryView && state.viewer?.file ? `<div class="library-view"><div class="page-scroll">${content}</div>${viewer([state.viewer.file],true)}</div>` : content;
}

function shortFile(name) {
  return name.replace(/\.pdf$/i,'').replace(/[_-]+/g,' ');
}

function chip(number, sources) {
  const source = sources[number-1];
  if (source && latest(source.document_id)) {
    const label = `${shortFile(latest(source.document_id).name)} p.${source.page}`;
    const active = state.viewer?.file === source.document_id && state.viewer?.citedPage === source.page && state.viewer?.quote === source.quote;
    return `<button type="button" class="citation${active?' active':''}" data-action="citation" data-id="${esc(source.document_id)}" data-page="${esc(source.page)}" data-quote="${esc(source.quote)}" title="${esc(label)}">${esc(label)}</button>`;
  }
  if (source) return `<span class="citation" title="PDF removed from Library">${esc(shortFile(source.filename))} p.${source.page}</span>`;
  return esc(`[${number}]`);
}

// Inline markdown (bold, italics, code) with citation chips placed exactly where the answer cites.
function inline(text, sources) {
  return text.split(/(\[\d+\])/g).map((part) => {
    const marker = /^\[(\d+)\]$/.exec(part);
    if (marker) return chip(Number(marker[1]), sources);
    return part.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\s][^*\n]*\*)/g).map((piece) => {
      if (piece.startsWith('**') && piece.endsWith('**') && piece.length > 4) return `<strong>${esc(piece.slice(2,-2))}</strong>`;
      if (piece.startsWith('`') && piece.endsWith('`') && piece.length > 2) return `<code>${esc(piece.slice(1,-1))}</code>`;
      if (piece.startsWith('*') && piece.endsWith('*') && piece.length > 2) return `<em>${esc(piece.slice(1,-1))}</em>`;
      return esc(piece);
    }).join('');
  }).join('');
}

// One renderer for every answer, streamed or saved, so text never re-renders differently once shown.
function answerHTML(text, sources=[]) {
  const out = [];
  let list = null, table = null, paragraph = [];
  const flushParagraph = () => { if (paragraph.length) out.push(`<p>${inline(paragraph.join('\n'),sources)}</p>`); paragraph = []; };
  const flushList = () => { if (list) out.push(`<${list.tag} class="overview-list"${list.start>1?` start="${list.start}"`:''}>${list.items.map((item)=>`<li>${inline(item,sources)}</li>`).join('')}</${list.tag}>`); list = null; };
  const flushTable = () => {
    if (!table) return;
    const cells = (line, tag) => `<tr>${line.replace(/^\||\|$/g,'').split('|').map((value)=>`<${tag}>${inline(value.trim(),sources)}</${tag}>`).join('')}</tr>`;
    const [head, ...rows] = table;
    const wrap = table.some((line)=>line.split('|').some((cell)=>cell.length>65)) ? ' wrap-cells' : '';
    out.push(`<div class="overview-table${wrap}"><table><thead>${cells(head,'th')}</thead><tbody>${rows.map((line)=>cells(line,'td')).join('')}</tbody></table></div>`);
    table = null;
  };
  const flush = () => { flushParagraph(); flushList(); flushTable(); };
  for (const raw of text.split('\n')) {
    const line = raw.trimEnd();
    if (!line.trim()) { flush(); continue; }
    const heading = /^#{1,4}\s+(.*)$/.exec(line.trim());
    const bullet = /^\s*[-*•]\s+(.*)$/.exec(line);
    const numbered = /^\s*(\d{1,3})[.)]\s+(.*)$/.exec(line);
    if (heading) { flush(); out.push(`<h3>${inline(heading[1],sources)}</h3>`); continue; }
    if (line.trim().startsWith('|')) {
      flushParagraph(); flushList();
      if (!/^\|[\s:|-]+\|?$/.test(line.trim())) (table ??= []).push(line.trim());
      continue;
    }
    flushTable();
    if (bullet || numbered) {
      const tag = bullet ? 'ul' : 'ol';
      flushParagraph();
      if (list && list.tag !== tag) flushList();
      list ??= {tag, items:[], start: numbered ? Number(numbered[1]) : 1};
      list.items.push(bullet ? bullet[1] : numbered[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(raw)) { list.items[list.items.length-1] += ' ' + line.trim(); continue; }
    flushList();
    paragraph.push(line);
  }
  flush();
  return out.join('');
}

function chatAttachments() {
  return Object.keys(state.chat?.files || {}).map(latest).filter(Boolean);
}

function suggestions(followUp=false, summary=false) {
  const values = summary ? ['Explain this in plain language','List the key details'] : !followUp ? INITIAL_QUESTIONS : ['Explain this in plain language','List the key details',state.chat && activeFiles().length>1?'Compare across the selected PDFs':'Which pages support that?'];
  return `<div class="suggested">${values.map((question)=>action('suggest',question,{id:question,cls:'small'})).join('')}</div>`;
}

function conversation() {
  const messages = state.chat?.messages || [];
  const waiting = state.pending[state.active];
  if (!messages.length && !waiting) return `<div class="welcome-chat"><h2>Ask about your PDFs</h2><p class="muted">${activeFiles().length ? 'Ask a question or start with a suggestion.' : 'Use Add PDF to bring a document into this chat.'}</p>${activeFiles().length?suggestions():''}</div>`;
  return messages.map((message,index) => {
    if (message.role==='user') return `<div class="message user">${esc(message.text)}</div>`;
    const choices=message.metadata?.choices;
    const overview=Boolean(message.metadata?.summary_documents);
    const content=answerHTML(message.text,message.sources || []);
    const quick = choices && index===messages.length-1 && !waiting ?
      `<div class="suggested" aria-label="Choose a PDF">${choices.map(({id,label})=>action('clarify',label,{id,cls:'small'})).join('')}</div>` : '';
    const last = index === messages.length-1 && !waiting;
    return `<div class="message assistant">${content}${choices ? quick : last ? suggestions(Boolean(message.sources?.length),overview) : ''}</div>`;
  }).join('') + (waiting ? `<div class="message user">${esc(waiting.question || waiting.label)}</div>
    <div class="message assistant streaming" aria-live="polite">${waiting.text ? answerHTML(waiting.text, waiting.sources || []) : ''}</div>
    <div class="pending-answer"><span class="spinner" aria-hidden="true"></span><span class="stage-label" role="status">${esc(waiting.text ? 'Writing…' : waiting.stage)}</span>${action('stop','Stop',{symbol:'stop',cls:'small',disabled:waiting.stopping})}</div>` : '');

}

function activeFiles() {
  return chatAttachments().filter((file) => state.chat.files[file.id] && !errors.has(file.status));
}

function picker() {
  const files = state.files.filter((file)=>file.name.toLowerCase().includes(state.pickerSearch.toLowerCase()));
  const readyCount = state.files.filter((file)=>file.status==='Ready').length;
  return `<div class="popover composer-menu" aria-label="Choose PDFs for chat">${searchBox('picker-search',state.pickerSearch,'Search PDFs')}<div class="dialog-heading">Chat with</div><div class="picker-list">${files.length?files.map((file)=>`<label class="picker-row"><input type="checkbox" data-pick="${esc(file.id)}" aria-label="${esc(file.name)}"${attr('checked',state.pickerSelected.has(file.id))}${attr('disabled',file.status!=='Ready')}>${fileIcon(file)}<span class="truncate" title="${esc(file.name)}">${esc(file.name)}<br><span class="muted file-detail">${esc(fileDetails(file))}</span></span>${file.status==='Ready'?`<span class="muted small-text">${pages(file)}</span>`:status(file)}</label>`).join(''):'<p class="empty-note">No PDFs found.</p>'}</div><div class="picker-footer"><span class="muted small-text">${state.pickerSelected.size} of ${readyCount} ready PDFs selected</span><div class="button-row">${action('select-all','Select all',{cls:'small',disabled:!readyCount})}${action('picker-done','Done',{cls:'primary small'})}</div></div></div>`;
}

function addMenu() {
  const libraryFiles = state.files.filter((file)=>file.status==='Ready' && !state.chat?.files[file.id]);
  return `<div class="popover composer-menu" aria-label="Add PDF"><button type="button" class="menu-option" data-action="browse" data-id="chat">${icon('upload')}<span><strong>Upload from computer</strong><br><span class="muted small-text">PDF up to 50 MB</span></span></button><div class="dialog-heading">From your Library</div><div class="picker-list">${libraryFiles.length?libraryFiles.map((file)=>`<div class="picker-row">${fileIcon(file)}<span class="truncate" title="${esc(file.name)}">${esc(file.name)}<br><span class="muted">${pages(file)}</span></span>${action('add-library','Add',{id:file.id,cls:'small'})}</div>`).join(''):'<p class="muted small-text">No other ready PDFs in your Library.</p>'}</div><p class="popover-note">You can also drop a PDF anywhere on this chat.</p></div>`;
}

function chipStatus(file) {
  if (file.uploading) return `<span class="status indexing">${file.queued ? 'Waiting' : `Uploading ${Math.round(100*file.loaded/Math.max(1,file.size))}%`}</span>`;
  if (file.status === 'Indexing') return `<span class="status indexing">${file.stage === 'indexing' ? 'Indexing' : 'Reading'} ${percentFor(file)}%</span>`;
  return status(file);
}

// Chips show PDFs that are still on their way into this chat. Once a question is sent they have arrived.
function composer() {
  const uploads = uploadRows((entry)=>entry.chatId===state.active);
  const added = chatAttachments().filter((file)=>state.chat.files[file.id] && (
    file.status !== 'Ready' || state.addedChips[state.active]?.has(file.id)
  ));
  const chips = [...uploads, ...added].map((file)=>`<div class="upload-chip">${fileIcon(file)}<span class="filename truncate" title="${esc(file.name)}">${esc(file.name)}</span>${chipStatus(file)}${errors.has(file.status)?action('chat-fix','Fix',{id:file.id,cls:'small'}):''}${file.uploading?action('cancel-upload','Cancel upload',{id:file.key,symbol:'close',cls:'icon-button tiny'}):action('remove-from-chat','Remove from chat',{id:file.id,symbol:'close',cls:'icon-button tiny'})}</div>`).join('');
  const active = activeFiles().length;
  return `<div class="chat-entry"><form id="composer-form" class="composer">${chips?`<div class="composer-chips">${chips}</div>`:''}
    <textarea id="question" aria-label="Ask about your PDFs" placeholder="Ask about your PDFs" rows="1" maxlength="1200">${esc(state.draft[state.active] || '')}</textarea><div class="composer-actions"><button type="button" class="button small" data-action="picker" aria-expanded="${state.menu==='picker'}">Using ${active} ${active===1?'PDF':'PDFs'}${icon('down')}</button>${action('add-menu','Add PDF',{symbol:'clip',cls:'small',expanded:state.menu==='add'})}${action('send','Send',{type:'submit',cls:'primary small',disabled:!active || !!state.pending[state.active] || !(state.draft[state.active] || '').trim()})}</div>
    ${state.menu==='picker'?picker():state.menu==='add'?addMenu():''}</form></div>`;
}

const highlightKey = (view) => JSON.stringify([view.file,view.citedPage,view.quote]);
function viewer(fileIds, inLibrary=false) {
  const view = state.viewer;
  const file = view && latest(view.file);
  const list = [...new Set([...fileIds, ...(file?[file.id]:[])])].map(latest).filter(Boolean);
  const ready = file?.status === 'Ready';

  return `<aside id="pdf-viewer" class="viewer${state.mobileViewer?' mobile-visible':''}" aria-label="PDF viewer">
    <div class="viewer-tabs" aria-label="PDFs in viewer">${list.map((entry)=>`<button type="button" class="${entry.id===view?.file?'active':''}${PENDING.has(entry.status)?' pending':''}" aria-pressed="${entry.id===view?.file}" data-action="viewer-file" data-id="${esc(entry.id)}" title="${esc(entry.name)}">${esc(shortFile(entry.name))}</button>`).join('')}${inLibrary?action('close-library-view','Close PDF viewer',{symbol:'close',cls:'icon-button'}):''}</div>
    ${file ? `<div class="viewer-bar"><div class="viewer-bar-top"><strong class="truncate" title="${esc(file.name)}">${esc(file.name)}</strong><span class="muted small-text" id="viewer-page-number">${ready?`Page ${view.page} of ${file.pages}`:status(file)}</span></div>${ready?`<div class="viewer-controls"><div class="button-row">${action('zoom-out','Zoom out',{symbol:'minus',cls:'icon-button',disabled:view.zoom<=50})}<span class="small-text">${view.zoom}%</span>${action('zoom-in','Zoom in',{symbol:'plus',cls:'icon-button',disabled:view.zoom>=225})}</div><div class="button-row">${action('fullscreen',document.fullscreenElement?'Exit full screen':'Full screen',{cls:'small'})}<a class="button small" href="${filePath(file.id,'/pdf')}" aria-label="Download PDF" title="Download PDF">${icon('download')}</a></div></div>`:''}</div>`:''}
    <div class="viewer-view" tabindex="0" aria-label="Scroll PDF pages">${ready ? '<div class="pdf-pages"></div>'  : file && errors.has(file.status) ? errorBox(file) : `<p class="empty-note">${file?'This PDF will open when it is ready.':'Add a PDF to view its pages here.'}</p>`}</div></aside>`;
}

// The preview pane always shows one of the chat's PDFs: as soon as a PDF is selected it opens there.
function ensureViewer(selected) {
  const shown = state.viewer?.file && latest(state.viewer.file);
  const stillHere = shown && (state.chat.files[state.viewer.file] || state.viewer.explicit);
  if (stillHere || !selected.length) return;
  const next = selected.find((file)=>file.status==='Ready') || selected[0];
  state.viewer = {file:next.id,page:1,zoom:state.viewer?.zoom || 100,quote:''};
  state.resetView = true;
}

function chat() {
  const item = current();
  const attachments = chatAttachments();
  const selected = attachments.filter((file)=>state.chat.files[file.id]);
  ensureViewer(selected);
  const hasViewer = (state.showPdf && (selected.length || state.viewer?.file));
  return `<div class="chat-layout${hasViewer?' with-viewer':''}"><section class="chat-main" data-drop="chat"><header class="chat-header">${action('mobile-nav','Open navigation',{symbol:'menu',cls:'icon-button desktop-hide'})}<h1 class="chat-title truncate">${esc(item?.title || 'New chat')}</h1>${item?action('rename','Rename',{id:item.id,symbol:'pencil',cls:'icon-button tiny'}):''}${item?action('pin',item.pinned?'Unpin chat':'Pin chat',{id:item.id,symbol:'pin',cls:`icon-button tiny${item.pinned?' active':''}`}):''}<span class="end"></span>${selected.length || state.viewer?.file ? action('toggle-viewer',hasViewer&&(!window.matchMedia('(max-width:690px)').matches||state.mobileViewer)?'Hide PDF':'Show PDF',{cls:'small'}):''}</header><div class="chat-scroll"><div class="conversation">${conversation()}</div></div>${composer()}</section>${hasViewer?viewer(selected.map((file)=>file.id)):''}</div>`;
}

function render() {
  const active = document.activeElement;
  const focus = active?.id;
  const selection = active?.matches('input:not([type=checkbox]),textarea') ? [active.selectionStart,active.selectionEnd] : null;
  const chatScroll = el('.chat-scroll')?.scrollTop || 0;
  const oldPages = el('.pdf-pages');
  const viewScroll = el('.viewer-view')?.scrollTop || 0;
  const sideScroll = el('.chat-list')?.scrollTop || 0;
  const pageScroll = el('main')?.scrollTop || 0;
  const display = state.screen==='processing' ? processing() : state.screen==='library' ? library() : state.screen==='chat' && state.chat ? chat() : home();
  el('#app').innerHTML = `${sidebar()}<main id="folio-main">${display}</main>`;
  if (el('.chat-scroll')) el('.chat-scroll').scrollTop = state.scrollChat ? el('.chat-scroll').scrollHeight : chatScroll;
  mountPages(oldPages, viewScroll);
  el('.chat-list').scrollTop = sideScroll;
  el('main').scrollTop = state.resetPage ? 0 : pageScroll;
  state.scrollChat = state.resetView = state.resetPage = false;
  if (focus) {
    const replacement = document.getElementById(focus);
    if (replacement && !replacement.hidden) {
      replacement.focus({preventScroll:true});
      if (selection?.[0] !== null && selection && replacement.setSelectionRange) replacement.setSelectionRange(...selection);
    }
  }
  if (state.focus) {
    const target = document.getElementById(state.focus);
    if (target) target.focus({preventScroll:true});
    state.focus = null;
  }
  locateCitation();
  drawCitation();
}

function toast(message, options={}) {
  const node = document.createElement('div');
  node.className = options.error ? 'toast danger-toast' : 'toast';
  if (options.error) {
    node.setAttribute('role','alert');
    node.insertAdjacentHTML('afterbegin',icon('danger'));
  }
  const text = document.createElement('span');
  text.textContent = message;
  node.append(text);
  if (options.action) {
    const button = document.createElement('button');
    button.textContent = options.label;
    button.onclick = () => { node.remove(); Promise.resolve(options.action()).catch(report); };
    node.append(button);
  }
  const close = document.createElement('button');
  close.className = 'icon-button tiny';
  close.setAttribute('aria-label','Dismiss notification');
  close.innerHTML = icon('close');
  close.onclick = () => node.remove();
  node.append(close);
  el('#toasts').append(node);
  if (!options.error) window.setTimeout(() => node.remove(), options.duration || (options.action ? 10000 : 6200));
}

// Answers from scanned or handwritten pages (read with OCR) carry no page links. Say why once per chat, briefly.
function ocrNotice(chatId) {
  let seen = [];
  try { seen = JSON.parse(sessionStorage.getItem('folio-ocr-noticed') || '[]'); } catch {}
  if (seen.includes(chatId)) return;
  seen.push(chatId);
  try { sessionStorage.setItem('folio-ocr-noticed', JSON.stringify(seen)); } catch {}
  toast('Parts of this PDF are scanned or handwritten pages read with OCR, so answers from them have no page links. Check the PDF for exact wording.', {duration:9000});
}
function report(error, options={}) {
  const message=options.message || (error instanceof FolioError ? error.message :
    'Folio could not connect. Check that the local app is running and try again.');
  toast(message,{error:true,...options});
}

let refreshId = 0;
async function refresh(paint=true) {
  const id = ++refreshId;
  const data = await api('/api/state');
  if (id !== refreshId) return;
  const working = state.files.some(inProgress);
  const changed = JSON.stringify({chats:data.chats,files:data.files}) !== JSON.stringify({chats:state.chats,files:state.files});
  // Say "Upload complete" the moment a PDF this page saw being read becomes ready to chat.
  const wasReading = new Set(state.files.filter((file)=>PENDING.has(file.status)).map((file)=>file.id));
  const finished = data.files.filter((file)=>wasReading.has(file.id) && file.status === 'Ready');
  Object.assign(state,data);
  if (finished.length) toast(finished.length === 1 ? `Upload complete: ${finished[0].name} is ready to chat` : `Upload complete: ${finished.length} PDFs are ready to chat`);
  // Start reading the open chat's PDFs into the model now, so its first answer (often "summarise this") doesn't wait.
  if (finished.length && state.screen === 'chat' && state.active) warmChat(state.active);
  state.fetchedAt = Date.now();
  if (paint && (changed || working)) render();
}

async function reloadChat(id=state.active) {
  if (!id) return;
  const data = await api(chatPath(id));
  if (id !== state.active) return;
  state.chat = data;
  if (!state.viewer?.file || !latest(state.viewer.file)) {
    const initial = activeFiles()[0];
    state.viewer = initial ? {file:initial.id,page:1,zoom:100,quote:''} : null;
  }
}

async function navigate(screen, id, updateHash=true) {
  if (document.fullscreenElement) await document.exitFullscreen();
  state.screen = screen;
  state.active = screen === 'chat' ? id : null;
  state.menu=state.rename=null;
  state.showPdf=true;
  state.mobileViewer=state.mobileNav=state.libraryView=false;
  state.viewer=null;
  state.resetPage=state.resetView=state.scrollChat=true;
  if (updateHash) history.pushState(null,'',`#${screen}${id?`/${id}`:''}`);
  if (screen === 'chat') {
    state.chat = null;
    await reloadChat(id);
    warmChat(id);
  }
  render();
}

async function startChat(files=[], draft='') {
  const {id} = await api('/api/chats',{method:'POST',data:{files}});
  state.draft[id]=draft;
  if (draft) state.focus='question';
  await refresh(false);
  await navigate('chat',id);
}

function browse(target) {
  state.uploadTarget = target;
  if (state.menu) {
    state.menu=null;
    render();
  }
  el('#upload').click();
}

let paintQueued = false;
function paintSoon() {
  if (paintQueued) return;
  paintQueued = true;
  requestAnimationFrame(()=>{paintQueued=false;render();});
}

// Each PDF goes up in its own request, so every row shows its own byte count and can be cancelled alone.
async function upload(files, target, chatId=target==='chat'?state.active:null) {
  const list = [...files];
  if (!list.length) return;
  if (list.length>10) {report(null,{message:'Choose up to 10 PDFs per upload.'});return;}
  state.menu=null;
  const entries = list.map((file)=>({key:crypto.randomUUID(),name:file.name,size:file.size,loaded:0,file,target,chatId,state:'queued'}));
  state.uploads.push(...entries);
  if (target==='home' && (state.screen==='home' || state.screen==='processing')) {
    state.batch = entries.map((entry)=>`up:${entry.key}`);
    await navigate('processing');
  } else render();
  const added = [];
  for (const entry of entries) {
    if (entry.cancelled) continue;
    entry.state = 'uploading';
    paintSoon();
    let result;
    try {
      result = await submitFiles([entry.file],chatId,'ask',entry);
      for (const duplicate of result.duplicates || []) {
        const policy = await chooseDuplicate(duplicate);
        if (policy) result.files.push(...(await submitFiles([entry.file],chatId,policy,entry)).files);
      }
    } catch (error) {
      if (!entry.cancelled) {
        const reason=error instanceof FolioError && error.status<500 && error.status>0 ? ` ${error.message}` : '';
        report(error,{message:`The upload did not complete for “${entry.name}”.${reason}`,label:'Retry',action:()=>upload([entry.file],target,chatId)});
      }
      result = {files:[],errors:[]};
    }
    for (const error of result.errors || []) report(null,{message:error});
    state.uploads = state.uploads.filter((other)=>other!==entry);
    const ids = result.files.map((file)=>file.id);
    added.push(...result.files);
    state.batch = state.batch.flatMap((id)=>id===`up:${entry.key}` ? ids : [id]);
    sessionStorage.setItem('folio-batch',JSON.stringify(state.batch.filter((id)=>!id.startsWith('up:'))));
    await refresh(false);
    if (chatId && chatId===state.active && ids.length) {
      await reloadChat(chatId);
      const chips=state.addedChips[chatId] ??= new Set();
      for (const id of ids) chips.add(id);
      if (!state.viewer) state.viewer={file:ids[0],page:1,zoom:100,quote:''};
    }
    render();
  }
  if (added.length && target!=='home') {
    const names = added.length===1 ? added[0].name : `${added.length} PDFs`;
    toast(`Added ${names} to your Library`,{label:'View in Library',action:()=>navigate('library')});
  }
}

function submitFiles(files, chatId, duplicate='ask', entry=null) {
  const form=new FormData();
  for (const file of files) form.append('files',file);
  if (chatId) form.append('chat',chatId);
  form.append('duplicate',duplicate);
  return new Promise((resolve,reject)=>{
    const request=new XMLHttpRequest();
    request.open('POST','/api/files');
    request.upload.onprogress=(event)=>{
      if (entry && event.lengthComputable) {entry.loaded=Math.min(entry.size,entry.size*event.loaded/event.total);paintSoon();}
    };
    request.onload=()=>{
      let result;
      try {result=JSON.parse(request.responseText);} catch {return reject(new FolioError('Folio could not complete the request. Try again.',request.status));}
      if (request.status>=400) reject(new FolioError(result.error || 'Folio could not complete the request. Try again.',request.status));
      else resolve(result);
    };
    request.onerror=()=>reject(new FolioError('Folio could not connect. Check that the local app is running and try again.',0));
    request.onabort=()=>reject(new FolioError('Upload cancelled.',-1));
    if (entry) entry.request=request;
    request.send(form);
  });
}

function cancelUpload(key) {
  const entry=state.uploads.find((item)=>item.key===key);
  if (!entry) return;
  entry.cancelled=true;
  entry.request?.abort();
  state.uploads=state.uploads.filter((item)=>item!==entry);
  state.batch=state.batch.filter((id)=>id!==`up:${key}`);
  render();
}

function chooseDuplicate({name,existing}) {
  const dialog=el('#duplicate');
  el('#duplicate-message').textContent=`“${name}” matches “${existing.name}”.`;
  dialog.returnValue='';
  return new Promise((resolve)=>{
    dialog.addEventListener('close',()=>resolve(['keep','reuse'].includes(dialog.returnValue) ? dialog.returnValue : null),{once:true});
    dialog.showModal();
  });
}

async function saveFileName(form) {
  await api(filePath(form.dataset.file),{method:'PATCH',data:{name:form.querySelector('input').value}});
  state.fileRename=null;
  await refresh(false);
  render();
}

function confirmAction(title, message, label='Delete') {
  const dialog = el('#confirm');
  el('#confirm-title').textContent=title;
  el('#confirm-message').textContent=message;
  dialog.querySelector('[value=yes]').textContent=label;
  dialog.returnValue='';
  return new Promise((resolve)=>{
    dialog.addEventListener('close',()=>resolve(dialog.returnValue==='yes'),{once:true});
    dialog.showModal();
  });
}

async function deleteFiles(files, pending=false) {
  await api(`/api/files${pending?'?pending=true':''}`,{method:'DELETE',data:{files}});
  for (const file of files) passwordDrafts.delete(file);
  await refresh(false);
  if (state.chat) await reloadChat();
  if (state.viewer && !latest(state.viewer.file)) {
    state.viewer=null;
    state.libraryView=false;
  }
  render();
}

async function fix(id, actionName, options={}) {
  if (state.fixing.has(id)) return;
  const form = new FormData();
  form.append('action',actionName);
  if (options.file) form.append('file',options.file);
  if (options.password) form.append('password',options.password);
  state.fixing.add(id);
  render();
  try {
    await api(filePath(id,'/fix'),{method:'POST',form});
    passwordDrafts.delete(id);
    await refresh(false);
  } finally {
    state.fixing.delete(id);
    render();
  }
}

function chooseViewer(id, page=1, quote='', mobile=true) {
  if (!latest(id)) return;
  state.viewer={file:id,page,zoom:state.viewer?.zoom || 100,quote,citedPage:page,explicit:true,jumpToProof:Boolean(quote)};
  state.showPdf=true;
  state.mobileViewer=mobile;
  state.resetView=true;
  render();
}

function mountPages(oldPages, scroll) {
  const container = el('.pdf-pages');
  if (!container) {pageObserver?.disconnect(); return;}
  const view = state.viewer;
  const file = latest(view.file);
  const key = JSON.stringify([file.id,file.revision]);
  const viewport = container.parentElement;
  if (!pageLayouts.has(key)) {
    pageLayouts.set(key,null);
    api(filePath(file.id,'/pages')).then(({sizes}) => {
      pageLayouts.set(key,sizes);
      if (state.viewer?.file===file.id) render();
    }).catch(() => {
      pageLayouts.delete(key);
      if (state.viewer?.file===file.id && el('.pdf-pages')) {
        el('.pdf-pages').textContent='The page previews could not be opened. Use Download PDF to read the original.';
      }
    });
  }
  const sizes = pageLayouts.get(key);
  if (!sizes) return;
  const preserve=oldPages?.dataset.pdf===key && oldPages.dataset.zoom===String(view.zoom);
  if (preserve) {
    container.replaceWith(oldPages);
  } else {
    container.dataset.pdf=key;
    container.dataset.zoom=view.zoom;
    container.innerHTML=sizes.map(([width,height],i)=>`<section class="pdf-sheet" data-sheet="${i+1}">
      <div class="page-divider">Page ${i+1} of ${sizes.length}</div>
      <div class="paper-image" style="width:${view.zoom}%;aspect-ratio:${width}/${height}">
        <img data-src="${filePath(file.id,`/page/${i+1}?v=${file.revision || 0}`)}" alt="Original PDF page ${i+1}">
      </div></section>`).join('');
  }
  const sheets=[...viewport.querySelectorAll('.pdf-sheet')];
  const updatePage=()=>{
    if (!viewport.isConnected || state.viewer!==view) return;
    const position=viewport.scrollTop+Math.min(viewport.clientHeight/3,180);
    let low=0, high=sheets.length-1;
    while (low<high) {
      const middle=Math.ceil((low+high)/2);
      if (sheets[middle].offsetTop<=position) low=middle;
      else high=middle-1;
    }
    view.page=viewport.scrollTop > 0 && viewport.scrollTop+viewport.clientHeight>=viewport.scrollHeight-2 ? sizes.length : low+1;
    el('#viewer-page-number').textContent=`Page ${view.page} of ${sizes.length}`;
  };
  const jumping=state.resetView || !preserve || view.jumpToProof;
  const target=sheets[(view.jumpToProof ? view.citedPage : view.page)-1];
  // An explicit jump must work even while a browser is throttling intersection
  // notifications. The other pages still wait until they enter the viewport.
  const openingPage=target?.querySelector('img');
  if (jumping && openingPage && !openingPage.hasAttribute('src')) {
    openingPage.src=openingPage.dataset.src;
  }
  pageObserver?.disconnect();
  pageObserver=new IntersectionObserver((items)=>{
    for (const {target,isIntersecting} of items) {
      const img=target.querySelector('img');
      if (isIntersecting && !img.hasAttribute('src')) img.src=img.dataset.src;
      if (!isIntersecting && !(view.quote && Number(target.dataset.sheet)===view.citedPage)) img.removeAttribute('src');
    }
    updatePage();
  },{root:viewport,rootMargin:'350px 0px'});
  for (const sheet of sheets) pageObserver.observe(sheet);
  if (jumping) viewport.scrollTop=target ? target.offsetTop : 0;
  else viewport.scrollTop=scroll;
  viewport.addEventListener('scroll',updatePage,{passive:true});
  updatePage();
}

function locateCitation() {
  const view=state.viewer;
  if (!view?.quote || !el('.pdf-pages')) return;
  const key=highlightKey(view);
  if (highlights.has(key)) return;
  highlights.set(key,null);
  api(filePath(view.file,`/page/${view.citedPage}/highlights`),{method:'POST',data:{quote:view.quote}}).then(({boxes,exact})=>{
    const safe=boxes.filter((box)=>Array.isArray(box)&&box.length===4&&box.every(Number.isFinite));
    highlights.set(key,{boxes:safe,exact});
    if (state.viewer?.quote && key===highlightKey(state.viewer)) drawCitation();
  }).catch(()=>{
    highlights.set(key,{boxes:[],exact:false});
    if (state.viewer?.quote && key===highlightKey(state.viewer)) drawCitation();
  });
}

function drawCitation() {
  const container=el('.pdf-pages');
  if (!container) return;
  for (const element of container.querySelectorAll('.highlight,.viewer-note')) element.remove();
  const view=state.viewer;
  const sheet=container.querySelector(`[data-sheet="${view.citedPage}"]`);
  const proof=view.quote && highlights.get(highlightKey(view));
  if (!proof || !sheet) return;
  const paper=sheet.querySelector('.paper-image');
  paper.insertAdjacentHTML('beforeend',proof.boxes.map(([x,y,w,h])=>
    `<span class="highlight" style="left:${100*x}%;top:${100*y}%;width:${100*w}%;height:${100*h}%"></span>`).join(''));
  if (!proof.exact) {
    const note=proof.boxes.length ? 'Closest matching passage. The exact wording could not be located.' :
      'The exact passage could not be located on this page.';
    sheet.insertAdjacentHTML('beforeend',`<p class="viewer-note">${note} ${esc(view.quote)}</p>`);
  }
  if (view.jumpToProof) {
    const viewport=container.closest('.viewer-view');
    const mark=paper.querySelector('.highlight');
    viewport.scrollTop=sheet.offsetTop+(mark ? Math.max(0,mark.offsetTop-viewport.clientHeight/4) : 0);
    view.jumpToProof=false;
    viewport.dispatchEvent(new Event('scroll'));
  }
}

async function pin(id, value) {
  await api(chatPath(id),{method:'PATCH',data:{pinned:value}});
  state.menu=null;
  await refresh(false);
  render();
}

function paintStream(id) {
  if (id !== state.active) return;
  const pending = state.pending[id];
  const node = el('.message.streaming');
  if (!node || !pending) return;
  const scroller = el('.chat-scroll');
  const pinned = scroller && scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
  node.innerHTML = answerHTML(pending.text, pending.sources || []);
  if (el('.stage-label')) el('.stage-label').textContent = pending.text ? 'Writing…' : pending.stage;
  if (pinned) scroller.scrollTop = scroller.scrollHeight;
}

function warmChat(id) {
  // Ask the server to load this chat's PDFs into the model cache so the first answer starts quickly.
  if (id) fetch(chatPath(id,'/warm'),{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).catch(()=>{});
}

async function send(choice=null) {
  const id=state.active, question=(state.draft[id] || '').trim();
  if ((!question && choice===null) || state.pending[id] || !activeFiles().length) return;
  const token=crypto.randomUUID();
  const label=state.chat?.messages?.at(-1)?.metadata?.choices?.find((item)=>item.id===choice)?.label;
  const pending={question,token,label,stage:'Thinking',text:'',sources:[]};
  state.pending[id]=pending;
  state.addedChips[id]?.clear();
  if (choice===null) state.draft[id]='';
  state.menu=null;
  state.scrollChat=true;
  render();
  let stopped=false, finished=false;
  const finish=async()=>{
    if (finished) return;
    finished=true;
    if (id===state.active) {await reloadChat(id).catch(()=>{});state.scrollChat=true;}
    delete state.pending[id];
    render();
  };
  try {
    const response = await fetch(chatPath(id,'/ask'),{method:'POST',cache:'no-store',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      question,job:token,choice,viewer:state.showPdf && state.viewer?.explicit ? state.viewer.file : null,
    })});
    if (!response.ok) {
      let result = {};
      try { result = await response.json(); } catch { /* keep the default message */ }
      throw new FolioError(result.error || 'Folio could not complete the request. Try again.', response.status);
    }
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream:true});
      let end;
      while ((end = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, end); buffer = buffer.slice(end + 1);
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.error) throw new FolioError(event.error, 503);
        if (event.stopped) stopped = true;
        if (event.stage) pending.stage = event.stage;
        if (event.delta) { pending.text += event.delta; pending.sources = event.sources || pending.sources; }
        if (event.notice==='ocr') { ocrNotice(id); continue; }
        if (event.title) {
          const row=state.chats.find((item)=>item.id===id);
          if (row) {row.title=event.title;render();}
          continue;
        }
        if (event.done) {await finish();continue;}
        paintStream(id);
      }
    }
    if (stopped && !pending.text && !state.draft[id]) state.draft[id]=question;
    await finish();
  } catch (error) {
    if (finished) return;
    if (!state.draft[id] && !pending.text) state.draft[id]=question;
    if (pending.text && id===state.active) await reloadChat(id).catch(()=>{});
    if (error.status===503) report(error,{label:'Rephrase',action:()=>el('#question')?.focus()});
    else report(error);
  } finally {
    if (!finished) {delete state.pending[id];render();}
  }
}

async function stopAnswer() {
  const id=state.active, pending=state.pending[id];
  if (!pending || pending.stopping) return;
  pending.stopping=true;
  pending.stage='Stopping';
  render();
  try {
    await api(chatPath(id,`/ask?job=${pending.token}`),{method:'DELETE'});
  } catch (error) {
    pending.stopping=false;
    report(error,{label:'Retry',action:stopAnswer});
    render();
  }
}

async function handle(actionName, id, button) {
  switch (actionName) {
  case 'stop': return stopAnswer();
  case 'rename-file': state.fileRename=id;state.focus='rename-file';render();return el('#rename-file')?.select();
  case 'clarify': return send(id);
  case 'navigate': return navigate(id);
  case 'mobile-nav': state.mobileNav=!state.mobileNav; return render();
  case 'new-chat': return startChat();
  case 'open-chat': return navigate('chat',id);
  case 'chat-menu': state.menu=state.menu===`chat:${id}`?null:`chat:${id}`; return render();
  case 'rename': state.menu=null;state.rename=id;state.renameDraft=state.chats.find((chat)=>chat.id===id)?.title || '';state.focus='rename';render();return el('#rename')?.select();
  case 'pin': {
    const row=state.chats.find((chat)=>chat.id===id);
    if (!row) return;
    const was=!!row.pinned;
    await pin(id,!was);
    return toast(`${was?'Unpinned':'Pinned'} ${row.title}`,{label:'Undo',action:()=>pin(id,was)});
  }
  case 'delete-chat': {
    const row=state.chats.find((chat)=>chat.id===id);
    if (!row || !await confirmAction('Delete chat?',`“${row.title}” and its conversation will be deleted. Its PDFs will stay in the Library.`)) return;
    await api(chatPath(id),{method:'DELETE'});
    await refresh(false);
    if (state.active===id) await navigate('home');
    else {state.menu=null;render();}
    return toast('Deleted chat');
  }
  case 'browse': return browse(id);
  case 'chat-ready': return startChat(state.batch.map(latest).filter((file)=>file?.status==='Ready').map((file)=>file.id),consumePrompt());
  case 'cancel-uploads':
    for (const key of state.batch.filter((item)=>item.startsWith('up:'))) cancelUpload(key.slice(3));
    return deleteFiles(state.batch.filter((item)=>!item.startsWith('up:')),true);
  case 'cancel-upload': return cancelUpload(id);
  case 'cancel-file': return deleteFiles([id],true);
  case 'retry-file': return fix(id,'retry');
  case 'remove-file': if (await confirmAction('Remove file?',`Remove “${latest(id)?.name || 'this PDF'}” from the Library and its chats?`,'Remove file')) return deleteFiles([id]); return;
  case 'ocr': return fix(id,'ocr');
  case 'replace': state.replacement=id;return el('#replacement').click();
  case 'toggle-error': state.fixOpen.has(id)?state.fixOpen.delete(id):state.fixOpen.add(id);return render();
  case 'filter': state.libraryFilter=id;return render();
  case 'focus-fix':
  case 'open-file':
    if (state.screen!=='library') await navigate('library');
    state.libraryView=true;return chooseViewer(id);
  case 'close-library-view': if (document.fullscreenElement) await document.exitFullscreen();state.libraryView=false;state.viewer=null;return render();
  case 'chat-fix': return chooseViewer(id);
  case 'citation': return chooseViewer(id,Number(button.dataset.page),button.dataset.quote);
  case 'viewer-file': return chooseViewer(id);
  case 'toggle-viewer':
    if (window.matchMedia('(max-width:690px)').matches) {state.showPdf=true;state.mobileViewer=!state.mobileViewer;}
    else state.showPdf=!state.showPdf;
    return render();
  case 'zoom-out': state.resetView=true;state.viewer.zoom=Math.max(50,state.viewer.zoom-25);return render();
  case 'zoom-in': state.resetView=true;state.viewer.zoom=Math.min(225,state.viewer.zoom+25);return render();
  case 'fullscreen': return document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
  case 'picker':
    if (state.menu==='picker') state.menu=null;
    else {state.menu='picker';state.pickerSearch='';state.pickerSelected=new Set(activeFiles().filter((file)=>file.status==='Ready').map((file)=>file.id));state.focus='picker-search';}
    return render();
  case 'select-all': state.pickerSelected=new Set(state.files.filter((file)=>file.status==='Ready').map((file)=>file.id));return render();
  case 'picker-done': {
    const chatId=state.active;
    const files=await api(chatPath(chatId,'/files'),{method:'PUT',data:{files:[...state.pickerSelected]}});
    warmChat(chatId);
    if (state.active!==chatId) return;
    state.chat.files=files;
    state.menu=null;return render();
  }
  case 'add-menu': state.menu=state.menu==='add'?null:'add';return render();
  case 'add-library': {
    const file=latest(id);
    const chatId=state.active;
    const files=await api(chatPath(chatId,'/files'),{method:'POST',data:{file:id}});
    (state.addedChips[chatId] ??= new Set()).add(id);
    warmChat(chatId);
    if (state.active!==chatId) return;
    state.chat.files=files;
    if (!state.viewer) state.viewer={file:id,page:1,zoom:100,quote:''};
    state.menu=null;render();return toast(`Added ${file.name} to this chat`);
  }
  case 'remove-from-chat': {
    const chatId=state.active;
    const files=await api(chatPath(chatId,'/files'),{method:'DELETE',data:{file:id}});
    warmChat(chatId);
    if (state.active!==chatId) return;
    state.chat.files=files;
    if (state.viewer?.file===id) {
      const next=activeFiles()[0];
      state.viewer=next?{file:next.id,page:1,zoom:100,quote:''}:null;
      state.resetView=true;
    }
    return render();
  }
  case 'suggest': {
    if (state.screen==='chat') {state.draft[state.active]=id;state.focus='question';return render();}
    const ready=state.files.filter((file)=>file.status==='Ready').map((file)=>file.id);
    if (ready.length) return startChat(ready,id);
    state.queuedPrompt=id;return browse('home');
  }
  }
}

function consumePrompt() {const prompt=state.queuedPrompt;state.queuedPrompt='';return prompt;}

el('#app').addEventListener('click',(event)=>{
  if (state.viewer?.quote && !event.target.closest('.citation,.viewer-controls')) {
    state.viewer.quote='';
    for (const button of document.querySelectorAll('.citation.active')) button.classList.remove('active');
    drawCitation();
  }
  const button=event.target.closest('[data-action]');
  if (button && !button.disabled && !['send','unlock','save-file-name'].includes(button.dataset.action)) {
    handle(button.dataset.action,button.dataset.id,button).catch(report);
  } else if (!button && state.menu && !event.target.closest('.popover,.chat-row')) {state.menu=null;render();}
});

el('#app').addEventListener('input',(event)=>{
  const target=event.target;
  if (target.id==='question') {
    state.draft[state.active]=target.value;
    const sendButton=el('[data-action=send]');
    sendButton.disabled=!target.value.trim()||!activeFiles().length||!!state.pending[state.active];
  } else if (target.id==='rename') state.renameDraft=target.value;
  else if (target.id==='library-search') {state.librarySearch=target.value;render();}
  else if (target.id==='picker-search') {state.pickerSearch=target.value;render();}
  else if (target.id.startsWith('password-')) passwordDrafts.set(target.id.slice(9),target.value);
});

el('#app').addEventListener('change',(event)=>{
  const target=event.target;
  const selection=target.dataset.pick?state.pickerSelected:null;
  if (selection) {
    const id=target.dataset.pick;
    target.checked?selection.add(id):selection.delete(id);
    render();
  }
});

el('#app').addEventListener('submit',(event)=>{
  event.preventDefault();
  if (event.target.id==='composer-form') send().catch(report);
  else if (event.target.matches('.unlock-form')) fix(event.target.dataset.file,'unlock',{password:event.target.querySelector('input').value}).catch(report);
  else if (event.target.matches('.rename-file')) saveFileName(event.target).catch(report);
  else if (event.target.matches('.rename')) saveName(event.target.dataset.chat,event.target.querySelector('input').value).catch(report);
});

async function saveName(id,title) {
  await api(chatPath(id),{method:'PATCH',data:{title:title.trim()}});
  state.rename=null;
  await refresh(false);
  render();
  toast('Renamed chat');
}

document.addEventListener('keydown',(event)=>{
  if (event.key==='Escape' && state.fileRename) {state.fileRename=null;render();}
  if (event.key==='Escape' && (state.menu||state.rename||state.mobileNav)) {
    state.menu=state.rename=null;state.mobileNav=false;render();
  }
  if (event.target.id==='question'&&event.key==='Enter'&&!event.shiftKey&&!event.isComposing) {
    event.preventDefault();send().catch(report);
  }
});

el('#upload').addEventListener('change',(event)=>{upload(event.target.files,state.uploadTarget).catch(report);event.target.value='';});
el('#replacement').addEventListener('change',(event)=>{
  if (event.target.files[0]) fix(state.replacement,'replace',{file:event.target.files[0]}).catch(report);
  event.target.value='';
});

document.addEventListener('dragover',(event)=>{
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  const target=event.target.closest('[data-drop]') || (state.screen==='chat'?el('.chat-main'):null);
  target?.classList.add('dragging');
});
document.addEventListener('dragleave',(event)=>{if (!event.relatedTarget) document.querySelectorAll('.dragging').forEach((element)=>element.classList.remove('dragging'));});
document.addEventListener('drop',(event)=>{
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  document.querySelectorAll('.dragging').forEach((element)=>element.classList.remove('dragging'));
  upload(event.dataTransfer.files,state.screen==='chat'?'chat':state.screen==='library'?'library':'home').catch(report);
});

async function followHash() {
  const [screen,id]=location.hash.slice(1).split('/');
  if (screen==='chat' && state.chats.some((chat)=>chat.id===id)) return navigate('chat',id,false);
  return navigate(['library','processing'].includes(screen)?screen:'home',null,false);
}

document.addEventListener('fullscreenchange',()=>{document.body.classList.toggle('viewer-immersive',Boolean(document.fullscreenElement));render();});
try {const saved=JSON.parse(sessionStorage.getItem('folio-batch') || '[]');if (Array.isArray(saved)) state.batch=saved;} catch {state.batch=[];}
render();
refresh(false).then(followHash).catch(report);
window.addEventListener('popstate',()=>followHash().catch(report));
window.setInterval(()=>{if (state.uploads.length || state.files.some(inProgress)) refresh().catch(()=>{});},1000);
