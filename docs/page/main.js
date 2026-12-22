(function () {
  'use strict';

  // Browsers ignore the download attribute on cross-origin links.
  const csv = document.querySelector('a[download]');
  if (csv) csv.addEventListener('click', async event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    try {
      const response = await fetch(csv.href);
      if (!response.ok) throw new Error(response.statusText);
      const link = document.createElement('a');
      link.href = URL.createObjectURL(await response.blob());
      link.download = csv.download;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    } catch {
      location.assign(csv.href);
    }
  });

  /* ── Math (KaTeX auto-render) ─────────────────────────────────── */
  if (typeof window.renderMathInElement === 'function') {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true }
      ],
      throwOnError: false,
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option']
    });
  }

  // Keep a single copy of each result. Small screens can switch the columns
  // in place, including the larger and smaller baselines in the streaming table.
  document.querySelectorAll('.bench-block .lov2-table').forEach(function (table) {
    const scroller = table.parentElement;
    const headers = [...table.tHead.rows[0].cells];
    const controls = document.createElement('div');
    controls.className = 'seg bench-switch';
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', 'Model size for ' + table.getAttribute('aria-label'));
    const groups = ['9B group', '4B group', 'All models'];
    const columns = headers.map((th, index) => {
      if (index < 2) return '';
      const name = th.textContent;
      const split = name.lastIndexOf('-');
      const size = document.createElement('span');
      size.className = 'bench-size';
      size.textContent = name.slice(split + 1);
      const dash = document.createElement('span');
      dash.className = 'bench-dash';
      dash.textContent = '-';
      th.replaceChildren(name.slice(0, split), dash, size);
      return name.endsWith('-4B') ? 'small' : 'large';
    });
    for (const row of table.rows) {
      for (const cell of row.cells) {
        const group = columns[cell.cellIndex];
        if (group) cell.classList.add('model-' + group);
      }
      if (row.parentElement === table.tHead) continue;
      const group = document.createElement('span');
      group.className = 'bench-group';
      group.textContent = row.cells[1].textContent;
      row.cells[0].appendChild(group);
    }
    function choose(i) {
      scroller.dataset.models = ['large', 'small', 'all'][i];
      scroller.scrollLeft = 0;
      [...controls.children].forEach((b, j) => b.setAttribute('aria-pressed', i === j));
    }
    groups.forEach((label, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = label;
      button.addEventListener('click', () => choose(i));
      controls.appendChild(button);
    });
    scroller.before(controls);
    choose(0);
  });

  /* ── References: BibTeX toggle and copy ───────────────────────── */
  document.querySelectorAll('.ref-btn[aria-controls]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var pre = document.getElementById(btn.getAttribute('aria-controls'));
      if (!pre) return;
      var open = btn.getAttribute('aria-expanded') === 'true';
      btn.setAttribute('aria-expanded', open ? 'false' : 'true');
      pre.hidden = open;
    });
  });
  document.querySelectorAll('.ref-btn[data-copy]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var pre = document.getElementById(btn.getAttribute('data-copy'));
      if (!pre) return;
      var text = pre.textContent;
      var done = function (ok) {
        var old = btn.getAttribute('data-label') || btn.textContent;
        btn.setAttribute('data-label', old);
        btn.textContent = ok ? 'Copied' : 'Copy manually';
        btn.classList.toggle('is-copied', ok);
        window.setTimeout(function () { btn.textContent = old; btn.classList.remove('is-copied'); }, 1500);
      };
      var legacyCopy = function () {
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.top = '-1000px';
        document.body.appendChild(ta);
        ta.select();
        var ok = false;
        try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
        document.body.removeChild(ta);
        return ok;
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(
          function () { done(true); },
          function () { done(legacyCopy()); }
        );
      } else {
        done(legacyCopy());
      }
    });
  });
})();

// A single animated image keeps the four rows moving in embedded phone browsers
// without fullscreen video players or permission to autoplay.
(() => {
  const ribbon = document.querySelector('.ribbon');
  if (!ribbon) return;
  const template = ribbon.querySelector('template');
  let rows = [];
  const toggle = document.querySelector('.codec-toggle');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const mobile = matchMedia('(max-width: 760px), (max-width: 1024px) and (pointer: coarse)');
  const wechat = /MicroMessenger/i.test(navigator.userAgent);
  let enabled = !reduced.matches;
  let visible = !('IntersectionObserver' in window);
  let useImage;
  let blocked = false;
  let revision = 0;

  function sync() {
    const request = ++revision;
    const run = enabled && visible && !document.hidden;
    const image = wechat || mobile.matches || blocked;
    toggle.hidden = false;
    toggle.textContent = enabled ? 'Ⅱ' : '▶';
    toggle.title = enabled ? 'Pause header animation' : 'Play header animation';
    toggle.setAttribute('aria-label', toggle.title);
    if (useImage !== image) {
      useImage = image;
      rows.forEach(row => row.pause());
      rows = image ? [] : [...document.importNode(template.content, true).children];
      ribbon.textContent = '';
      for (const row of rows) ribbon.appendChild(row);
      ribbon.classList.toggle('is-image', image);
    }
    ribbon.classList.toggle('is-moving', image && run);
    if (image) return;
    if (!run) {
      rows.forEach(row => row.pause());
      return;
    }

    // Keep healthy rows playing if only one decoder fails.
    let failed = 0;
    for (const row of rows) {
      row.muted = true;
      const attempt = row.play();
      if (attempt) attempt.catch(error => {
        if (request !== revision || error.name === 'AbortError') return;
        if (++failed === rows.length) {
          blocked = true;
          sync();
        }
      });
    }
  }

  toggle.addEventListener('click', () => { enabled = !enabled; sync(); });
  for (const query of [mobile, reduced]) {
    const onChange = () => {
      if (query === reduced) enabled = !reduced.matches;
      sync();
    };
    if (query.addEventListener) query.addEventListener('change', onChange);
    else query.addListener(onChange);
  }
  document.addEventListener('visibilitychange', sync);
  window.addEventListener('pageshow', sync);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    }).observe(ribbon);
  }
  sync();
})();
