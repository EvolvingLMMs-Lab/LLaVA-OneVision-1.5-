/* Figure 2 · Adaptive Peak-Canvas. The photo atlas contains the nine timeline
   thumbnails above the three full-resolution source frames from the paper. */
(function () {
  'use strict';

  var fallback = document.querySelector('#apc-figure noscript');
  if (!fallback) return;
  var root = document.createElement('div');
  root.className = 'fig-frame apc-diagram';

  var segments = [
    { name: 'Approach', weight: 1, bars: [11, 14, 16, 17, 14, 17, 19, 15, 18, 19] },
    { name: 'Takeoff', weight: 5, bars: [59, 66, 78, 94, 100, 98, 91, 83, 73, 65] },
    { name: 'Landing', weight: 2, bars: [51, 43, 39, 34, 32, 31, 28, 24, 21, 19] }
  ];

  // Figure 2 publishes the heatmap colors and winners, but numerical scores
  // only for location 5. Keep the other cells qualitative.
  var heat = [
    ['eeebe0', 'edb04c', 'e8eff6', 'f1ead5', 'be5c2e', '92381e', 'f3c878', 'f6d594', 'db7f3c', 'f6d594', 'e8eff6', 'e8eff6'],
    ['e8eff6', 'db7f3c', 'e8eff6', 'eeebe0', 'a44725', '92381e', '9a3f21', 'eeb34d', 'df8b40', 'd87639', 'f8e5bc', 'e8eff6'],
    ['e8eff6', 'e8eff6', 'f1bf63', 'ecede8', 'd16b35', '9a3e21', '92381e', 'bc5b2e', 'f9e5ba', 'e08c41', 'e29343', 'e8eff6']
  ];
  var example = 4; // zero-based source position
  var scores = ['0.84', '0.93', '0.77'];
  var topK = [0, 1, 0, 0, 3, 3, 2, 1, 1, 1, 0, 0];
  var peak = [1, 2, 3, 1, 2, 1, 3, 3, 1, 2, 3, 1];
  var source = peak.map(function (_, q) { return q; });
  var packed = source.slice().sort(function (a, b) { return peak[a] - peak[b] || a - b; });
  var arrow = '<svg class="apc-arrow" viewBox="0 0 20 12" aria-hidden="true"><path d="M1 6h17m-5-5 5 5-5 5"/></svg>';

  function crop(x, y, width, height) {
    return '<svg class="apc-crop" aria-hidden="true" preserveAspectRatio="none" viewBox="' +
      [x, y, width, height].join(' ') + '"><use href="#apc-atlas"/></svg>';
  }

  function timeline() {
    // Allocate the four P-windows with the paper's offline priority w / (m + 1).
    var windows = [0, 0, 0];
    for (var n = 0; n < 4; n++) {
      var best = 0;
      segments.forEach(function (s, i) {
        if (s.weight / (windows[i] + 1) > segments[best].weight / (windows[best] + 1)) best = i;
      });
      windows[best]++;
    }

    var out = ['<div class="apc-time"><b class="apc-axis">Video frames</b>'];
    segments.forEach(function (_, i) {
      out.push('<div class="apc-strip">');
      for (var j = 0; j < 3; j++) out.push('<span>' + crop((i * 3 + j) * 240, 0, 240, 160) + '</span>');
      out.push('</div>');
    });
    out.push('<b class="apc-axis">Coding cost</b>');
    segments.forEach(function (s) {
      out.push('<svg class="apc-bars" viewBox="0 0 300 100" preserveAspectRatio="none" aria-hidden="true">');
      s.bars.forEach(function (height, i) {
        var color = ['#f4d391', '#efb454', '#e79740', '#d57334', '#b14e24'][Math.ceil(height / 20) - 1];
        out.push('<rect x="' + (i * 30 + 1) + '" y="' + (100 - height) + '" width="28" height="' + height + '" rx="2" ry="5" fill="' + color + '"/>');
      });
      out.push('</svg>');
    });
    out.push('<b class="apc-axis">Window allocation</b>');
    segments.forEach(function (s, i) {
      var sub = '<sub>' + (i + 1) + '</sub>';
      out.push('<div class="apc-phase"><b>' + s.name + '</b><span><i>w</i>' + sub + '=' + s.weight +
        ' → <i>m</i>' + sub + '=' + windows[i] + '</span></div>');
    });
    out.push('<b class="apc-method">Readiness <span>5 / 7</span></b>',
      '<div class="apc-track apc-old"><b>I</b><span>P</span><span>P</span><b>I</b><span>P</span></div>',
      '<b class="apc-method apc-new">APC <span>7 / 7</span></b>');
    windows.forEach(function (count, i) {
      out.push('<div class="apc-track"><b>I<sub>' + (i + 1) + '</sub></b>');
      if (!count) out.push('<span class="apc-empty">Anchor only</span>');
      for (var j = 1; j <= count; j++) {
        out.push('<span' + (i === 1 && j === 1 ? ' class="apc-window"' : '') + '>W<sub>' + (i + 1) + ',' + j + '</sub></span>');
      }
      out.push('</div>');
    });
    return out.join('') + '</div>';
  }

  function block(q, t) {
    return crop((t - 1) * 720 + q % 4 * 180, 160 + Math.floor(q / 4) * 160, 180, 160);
  }

  function candidates(row, i) {
    var t = i + 1;
    var photos = [], costs = [], winners = [];
    row.forEach(function (color, q) {
      var attr = ' data-q="' + q + '"';
      var photo = '<span' + attr + '>' + block(q, t) + '</span>';
      photos.push(photo);
      costs.push('<span' + attr + ' style="background:#' + color + '">' + (q === example ? scores[i] : '') + '</span>');
      winners.push(peak[q] === t ? photo : '<span></span>');
    });
    return '<div class="apc-row apc-t' + t + '"><b>t<sub>' + t + '</sub></b>' +
      '<div class="apc-grid apc-photo">' + photos.join('') + '</div>' + arrow +
      '<div class="apc-grid apc-heat">' + costs.join('') + '</div>' + arrow +
      '<div class="apc-grid apc-mask">' + winners.join('') + '</div></div>';
  }

  function mosaic(order, label) {
    return '<div class="apc-grid apc-mosaic" role="group" aria-label="' + label + '">' + order.map(function (q) {
      var name = 'Source position ' + (q + 1) + ', peak frame t' + peak[q] + ', slot ' + (packed.indexOf(q) + 1);
      return '<button type="button" class="apc-t' + peak[q] + '" data-q="' + q + '" aria-label="' + name + '">' + block(q, peak[q]) + '</button>';
    }).join('') + '</div>';
  }

  function coverage(label, counts) {
    return '<div class="apc-coverage"><div class="apc-grid" aria-hidden="true">' + counts.map(function (count) {
      return '<span class="apc-count-' + count + '">' + (count || '') + '</span>';
    }).join('') + '</div><div><b>' + label + '</b><br>' + counts.filter(Boolean).length + '/12 covered</div></div>';
  }

  function select(q) {
    root.querySelectorAll('[data-q]').forEach(function (cell) {
      var active = Number(cell.dataset.q) === q;
      cell.classList.toggle('is-selected', active);
      if (cell.tagName === 'BUTTON') {
        cell.setAttribute('aria-pressed', String(active));
        cell.tabIndex = active ? 0 : -1;
      }
    });
    root.querySelector('.apc-trace').innerHTML = '<span>Source <b>' + (q + 1) + '</b></span>' + arrow +
      '<span>Peak frame <b class="apc-t' + peak[q] + '">t<sub>' + peak[q] + '</sub></b></span>' + arrow +
      '<span>Slot <b>' + (packed.indexOf(q) + 1) + '</b></span>';
  }

  function replay() {
    var grids = root.querySelectorAll('.apc-mosaic');
    var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    packed.forEach(function (q, slot) {
      var tile = grids[1].children[slot];
      tile.getAnimations().forEach(function (animation) { animation.cancel(); });
      var from = grids[0].children[q].getBoundingClientRect();
      var to = tile.getBoundingClientRect();
      var offset = 'translate(' + (from.left - to.left) + 'px,' + (from.top - to.top) + 'px)';
      tile.animate([reduce ? { opacity: 0.25 } : { transform: offset }, { transform: 'none', opacity: 1 }],
        { duration: 500, delay: slot * 65, easing: 'ease-in-out', fill: 'backwards' });
    });
  }

  function render() {
    root.innerHTML = [
      '<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>',
      '<image id="apc-atlas" width="2160" height="640" href="' + atlas.getAttribute('src') + '"/></defs></svg>',
      '<div class="apc-head"><strong><b>1</b>Adaptive temporal allocation</strong>',
      '<span class="apc-budget"><b>3 I-anchors</b> + <b>4 P-canvases</b> = 7 canvases</span></div>',
      timeline(),
      '<div class="apc-panels"><div class="apc-selection">',
      '<div class="apc-head"><strong><b>2</b>Peak frame per location</strong><span>Takeoff window <b class="apc-window">W<sub>2,1</sub></b></span></div>',
      '<div class="apc-row apc-labels"><span></span><span>Source frames</span><span></span><span>Block scores</span><span></span><span>Selected blocks</span></div>',
      '<div aria-hidden="true">', heat.map(candidates).join(''), '</div></div>',
      '<div class="apc-packing"><div class="apc-head"><strong><b>3</b>P-canvas packing</strong>',
      '<button type="button" class="apc-replay"><svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 1L11 6 2 11Z"/></svg>Show packing</button></div>',
      '<div class="apc-sort apc-labels"><span>Source grid</span><span></span><span>P-canvas</span></div>',
      '<div class="apc-sort">', mosaic(source, 'Blocks in their original positions'),
      '<div class="apc-order">Sort by<br>(t, r, c)' + arrow + '</div>', mosaic(packed, 'Blocks packed by time, row, and column'), '</div>',
      '<div class="apc-trace" aria-live="polite"></div>',
      '<div class="apc-compare"><span>Selections per location</span>',
      coverage('Global top-K', topK), coverage('APC', source.map(function () { return 1; })), '</div></div></div>',
      '<div class="apc-foot"><span>Select a block to trace its source and slot.</span><span>ViT · 3D RoPE <span>(t<sub>src</sub>, r<sub>p</sub>, c<sub>p</sub>)</span>',
      ' → LLM · M-RoPE <span>(t′<sub>src</sub>, r<sub>q</sub>, c<sub>q</sub>)</span></span></div>'
    ].join('');
    select(example);
    root.addEventListener('click', function (e) {
      var cell = e.target.closest('[data-q]');
      if (cell) select(Number(cell.dataset.q));
    });
    root.addEventListener('keydown', function (e) {
      var step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -4, ArrowDown: 4 }[e.key];
      if (!step || !e.target.matches('button[data-q]')) return;
      e.preventDefault();
      var tiles = e.target.parentElement.children;
      var next = tiles[Array.prototype.indexOf.call(tiles, e.target) + step];
      if (next) {
        select(Number(next.dataset.q));
        next.focus();
      }
    });
    var play = root.querySelector('.apc-replay');
    if (play.animate && play.getAnimations) play.addEventListener('click', replay);
    else play.remove();
    fallback.replaceWith(root);
  }

  // Only load the full paper SVG if scripting is disabled or the atlas fails.
  var atlas = new Image();
  atlas.onload = render;
  atlas.onerror = function () { fallback.outerHTML = fallback.textContent; };
  atlas.src = 'https://raw.githubusercontent.com/anxiangsir/asset/44729f52d147cc392fa4c6b72e580aa2e1bd1342/OneVision/OV2.5/assets/figures/apc-frames.webp';
})();
