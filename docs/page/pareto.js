/* Three.js rendering of the token-efficiency Pareto panels (Figure 1, headline result).
   Ten orthographic 2D panels: log-x mean visual tokens vs. score, frontier
   lines, a vertex-alpha gain fill, matched-budget arrows, and canvas-texture
   labels. A shared HTML overlay handles point inspection on both renderers. */
(function initPareto() {
  'use strict';

  var DATA = window.OV25_PARETO;
  var canvas = document.getElementById('pareto-canvas');
  var stage = document.getElementById('pareto-stage');
  var tip = document.getElementById('pareto-tip');
  var fallback = document.getElementById('pareto-fallback');
  var THREE = window.THREE;
  if (!DATA || !canvas || !stage) return;

  const mobile = document.querySelector('.pareto-mobile');
  if (mobile.hidden) bindMobile(mobile);
  const narrow = window.matchMedia('(max-width: 895px)');
  if (narrow.matches) {
    // Avoid allocating the WebGL scene on phones. Initialise it once if widened.
    narrow.addEventListener('change', initPareto, { once: true });
    return;
  }

  function bindMobile(view) {
    const nav = view.querySelector('.pm-nav');
    const picker = nav.querySelector('select');
    const svg = view.querySelector('svg');
    const output = view.querySelector('output');
    const controls = view.querySelector('.pm-data');
    DATA.forEach((panel, i) => picker.add(new Option(`${i+1} / ${DATA.length} · ${panel.title}`, i)));
    let points = [], selected = -1, start, cursor;

    function readPoint(index) {
      selected = (index + points.length) % points.length;
      const { x, y, model, values: [tokens, score, config] } = points[selected];
      cursor.setAttribute('cx', x);
      cursor.setAttribute('cy', y);
      cursor.setAttribute('stroke', model === 'ov' ? '#0b63ce' : '#b35f00');
      const name = model === 'ov' ? 'OV2.5-9B' : 'Qwen3.5-9B';
      output.innerHTML = `<b class="pm-${model}">${name} · Score ${score.toFixed(2)}</b><br>${tokens.toLocaleString('en-US')} tokens · ${config}`;
    }

    function draw() {
      const w = svg.clientWidth;
      if (!w) return;
      const panel = DATA[picker.selectedIndex];
      const { ov, qw, match, xlim, ylim } = panel;
      const left = 33, right = w - 20, bottom = Math.round(Math.min(w * .65, 252));
      const X = n => left + Math.log(n / xlim[0]) / Math.log(xlim[1] / xlim[0]) * (right-left);
      const Y = n => bottom - (n-ylim[0]) / (ylim[1]-ylim[0]) * (bottom-30);
      const ratio = (match.ge ? '≥' : '') + match.ratio.toFixed(1) + '×';
      svg.setAttribute('viewBox', `0 0 ${w} ${bottom+47}`);
      svg.setAttribute('aria-label', `${panel.title}. Baseline to OV2.5 token budget ratio ${ratio}. Tap a point for details.`);
      const parts = [
        `<text x="3" y="15">Score</text>`,
        `<text x="${right}" y="15" text-anchor="end" class="pm-ov">Budget ratio ${ratio}</text>`,
        `<path d="M${left} 30V${bottom}H${right}" stroke="#aeb8c3" fill="none"/>`,
        `<text x="${w/2}" y="${bottom+41}" text-anchor="middle">Mean visual tokens per video (log scale)</text>`
      ];
      for (const t of panel.xticks) {
        parts.push(`<text x="${X(t)}" y="${bottom+16}" text-anchor="middle">${fmtK(t)}</text>`);
      }
      for (const t of panel.yticks) {
        parts.push(`<path d="M${left} ${Y(t)}H${right}" stroke="#dbe3ec" stroke-dasharray="3 3"/>`,
          `<text x="${left-7}" y="${Y(t)+4}" text-anchor="end">${t}</text>`);
      }
      // Use both series' actual breakpoints within their shared budget range.
      const lo = Math.max(ov[0][0], qw[0][0]);
      const hi = Math.min(ov[ov.length-1][0], qw[qw.length-1][0]);
      const xs = ov.concat(qw).map(p => p[0]).filter(x => x >= lo && x <= hi).sort((a,b) => a-b);
      const edge = series => xs.map(x => `${X(x)},${Y(interpLog(series,x))}`);
      const fill = edge(ov).concat(edge(qw).reverse());
      parts.push(`<polygon points="${fill.join(' ')}" fill="#1783ff" opacity=".12"/>`);
      const a = X(match.x), b = X(match.qx), y = Y(match.qy);
      parts.push(`<path d="M${a} ${Y(match.y)}V${y}" stroke="#334155" stroke-dasharray="3 3"/>`,
        `<path d="M${b} ${y}H${a}m6 -4l-6 4 6 4" fill="none" stroke="#334155" stroke-width="1.3"/>`);
      points = [];
      for (const model of ['ov','qw']) {
        const color = model === 'ov' ? '#1783ff' : '#e8890c';
        const series = panel[model].map(values => ({ model, values, x:X(values[0]), y:Y(values[1]) }));
        points.push(...series);
        const coords = series.map(p => `${p.x},${p.y}`).join(' ');
        parts.push(`<polyline points="${coords}" fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round"/>`);
        for (const p of series) {
          parts.push(model === 'ov'
            ? `<rect x="${p.x-4}" y="${p.y-4}" width="8" height="8" rx="1" stroke="white" fill="${color}"/>`
            : `<circle cx="${p.x}" cy="${p.y}" r="4.5" stroke="white" fill="${color}"/>`);
        }
        const peak = series[series.length-1];
        const dy = model === 'ov' ? -10 : 18;
        parts.push(`<text x="${peak.x}" y="${peak.y+dy}" text-anchor="middle" class="pm-${model}">${peak.values[1].toFixed(2)}</text>`);
      }
      svg.innerHTML = parts.join('') + '<circle r="8" fill="none" stroke-width="2"/>';
      cursor = svg.lastElementChild;
      if (selected >= 0) readPoint(selected);
      else output.innerHTML = 'Tap a point for details<br>Swipe to switch benchmarks';
    }

    function change(index) {
      picker.selectedIndex = (index + DATA.length) % DATA.length;
      selected = -1;
      draw();
    }
    picker.addEventListener('change', () => change(picker.selectedIndex));
    nav.firstElementChild.onclick = () => change(picker.selectedIndex - 1);
    nav.lastElementChild.onclick = () => change(picker.selectedIndex + 1);
    controls.firstElementChild.onclick = () => readPoint(selected < 0 ? points.length-1 : selected-1);
    controls.lastElementChild.onclick = () => readPoint(selected+1);
    svg.addEventListener('pointerdown', e => {
      if (!e.isPrimary) return;
      start = e;
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener('pointercancel', () => { start = null; });
    svg.addEventListener('pointerup', e => {
      if (!start || e.pointerId !== start.pointerId) return;
      const dx = e.clientX - start.clientX, dy = e.clientY - start.clientY;
      start = null;
      if (Math.abs(dx) > 34 && Math.abs(dx) > Math.abs(dy)) {
        return change(picker.selectedIndex + (dx < 0 ? 1 : -1));
      }
      if (Math.hypot(dx, dy) > 14) return;
      const r = svg.getBoundingClientRect();
      const distances = points.map(p => Math.hypot(e.clientX-r.left-p.x, e.clientY-r.top-p.y));
      const nearest = Math.min(...distances);
      if (nearest < 26) readPoint(distances.indexOf(nearest));
    });
    view.hidden = false;
    new ResizeObserver(draw).observe(view);
    draw();
  }

  function showFallback() {
    var scroll = document.getElementById('pareto-scroll');
    var wrap = document.getElementById('pareto-fallback-wrap');
    if (scroll) scroll.style.display = 'none';
    if (wrap) wrap.hidden = false;
    var legend = document.querySelector('.pareto-legend');
    if (legend) legend.style.display = 'none';

    // The original SVG has its own margins and axis limits. In its 504 × 212.4
    // viewBox each panel fits the two series' extrema to the same inner box.
    var points = [];
    DATA.forEach(function (panel, i) {
      var left = 31.0565 + (i % 5) * 98.499;
      var bottom = 88.7733 + Math.floor(i / 5) * 94.393;
      var all = panel.ov.concat(panel.qw);
      var tokens = all.map(function (p) { return p[0]; });
      var scores = all.map(function (p) { return p[1]; });
      var x0 = Math.min.apply(null, tokens), x1 = Math.max.apply(null, tokens);
      var y0 = Math.min.apply(null, scores), y1 = Math.max.apply(null, scores);
      ['ov', 'qw'].forEach(function (model) {
        panel[model].forEach(function (p) {
          points.push({
            px: left + 60.1778 * Math.log(p[0] / x0) / Math.log(x1 / x0),
            py: bottom - 53.3414 * (p[1] - y0) / (y1 - y0),
            panel: panel, model: model, tokens: p[0], score: p[1], cfg: p[2]
          });
        });
      });
    });
    bindPoints(fallback, points, 504, 212.4, { ov: '#118573', qw: '#5078b1' });
  }
  if (!THREE) {
    // The mobile plot is native SVG and does not need the desktop renderer.
    const vendor = document.createElement('script');
    vendor.src = 'https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js';
    vendor.integrity = 'sha384-CI3ELBVUz9XQO+97x6nwMDPosPR5XvsxW2ua7N1Xeygeh1IxtgqtCkGfQY9WWdHu';
    vendor.crossOrigin = 'anonymous';
    vendor.onload = () => window.THREE ? initPareto() : showFallback();
    vendor.onerror = showFallback;
    document.head.appendChild(vendor);
    return;
  }

  /* Logical design canvas (1 unit = 1 CSS px at desktop column width). */
  var W = 928, H = 334;
  var OUTER_L = 30, OUTER_R = 4, TOP = 4, BOTTOM = 26, GAP_X = 4, GAP_Y = 7;
  var COLS = 5, ROWS = 2;
  var CELL_W = (W - OUTER_L - OUTER_R - GAP_X * (COLS - 1)) / COLS;
  var CELL_H = (H - TOP - BOTTOM - GAP_Y * (ROWS - 1)) / ROWS;
  var PAD_L = 23, PAD_R = 18, PAD_T = 22, PAD_B = 19;
  var TEX_SCALE = 2;

  var PAL = {
    ov: 0x1783ff,
    qw: 0xe8890c,
    arrow: 0x27303f,
    ovText: '#0b63ce',
    qwText: '#c26a00',
    ink: '#111827',
    tick: '#5b6470',
    axisTitle: '#374151',
    muted: '#4b5563'
  };
  var FONT_STACK = '-apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, Roboto, "Helvetica Neue", Arial, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif';

  var renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
  } catch (err) {
    showFallback();
    return;
  }
  var useMips = !!(renderer.capabilities && renderer.capabilities.isWebGL2);
  renderer.setClearColor(0xffffff, 1);

  var scene = new THREE.Scene();
  var camera = new THREE.OrthographicCamera(0, W, H, 0, -100, 100);
  camera.position.z = 10;

  var ribbonAnims = [];
  var popAnims = [];
  var fillMats = [];
  var pickables = [];

  /* ── helpers ──────────────────────────────────────────────────── */
  function makeText(text, o) {
    var size = o.size || 11;
    var weight = o.weight || 400;
    var fontPx = size * TEX_SCALE;
    var font = weight + ' ' + fontPx + 'px ' + FONT_STACK;
    var c = document.createElement('canvas');
    var g = c.getContext('2d');
    g.font = font;
    var tw = g.measureText(text).width;
    var padX = Math.ceil(fontPx * 0.12);
    var padY = Math.ceil(fontPx * 0.12);
    c.width = Math.max(2, Math.ceil(tw + padX * 2));
    c.height = Math.max(2, Math.ceil(fontPx * 1.14 + padY * 2));
    g = c.getContext('2d');
    g.font = font;
    g.fillStyle = o.color || PAL.ink;
    g.textBaseline = 'middle';
    g.textAlign = 'left';
    g.fillText(text, padX, c.height / 2);
    var tex = new THREE.CanvasTexture(c);
    tex.magFilter = THREE.LinearFilter;
    if (useMips) {
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
    } else {
      tex.generateMipmaps = false;
      tex.minFilter = THREE.LinearFilter;
    }
    var w = c.width / TEX_SCALE, h = c.height / TEX_SCALE;
    var mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false });
    var mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.renderOrder = 20;
    if (o.rot) {
      mesh.position.set(o.x, H - o.y, 0);
      mesh.rotation.z = o.rot;
    } else {
      var dx = o.ax === 'left' ? w / 2 : o.ax === 'right' ? -w / 2 : 0;
      var dy = o.ay === 'top' ? -h / 2 : o.ay === 'bottom' ? h / 2 : 0;
      mesh.position.set(o.x + dx, H - o.y + dy, 0);
    }
    return mesh;
  }

  function ribbonGeometry(pts, width) {
    /* pts: [{x, y}] in design coordinates (y down). Returns indexed strip. */
    var P = pts.map(function (p) { return new THREE.Vector2(p.x, H - p.y); });
    var n = P.length, half = width / 2;
    var pos = [], idx = [];
    for (var i = 0; i < n; i++) {
      var prev = i > 0 ? P[i].clone().sub(P[i - 1]).normalize() : null;
      var next = i < n - 1 ? P[i + 1].clone().sub(P[i]).normalize() : null;
      var n1 = prev ? new THREE.Vector2(-prev.y, prev.x) : null;
      var n2 = next ? new THREE.Vector2(-next.y, next.x) : null;
      var nrm;
      if (n1 && n2) {
        nrm = n1.clone().add(n2).normalize();
        var dot = Math.max(0.35, nrm.dot(n1));
        nrm.multiplyScalar(1 / dot);
      } else {
        nrm = (n2 || n1).clone();
      }
      var a = P[i].clone().addScaledVector(nrm, half);
      var b = P[i].clone().addScaledVector(nrm, -half);
      pos.push(a.x, a.y, 0, b.x, b.y, 0);
      if (i < n - 1) {
        var o = i * 2;
        idx.push(o, o + 1, o + 2, o + 1, o + 3, o + 2);
      }
    }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setIndex(idx);
    return geo;
  }

  function dashedGeometry(x1, y1, x2, y2, dash, gap, width) {
    var dx = x2 - x1, dy = y2 - y1, len = Math.sqrt(dx * dx + dy * dy);
    if (len < 1e-3) return null;
    var ux = dx / len, uy = dy / len, nx = -uy, ny = ux, h = width / 2;
    var pos = [];
    for (var d = 0; d < len; d += dash + gap) {
      var e = Math.min(len, d + dash);
      var ax = x1 + ux * d, ay = y1 + uy * d, bx = x1 + ux * e, by = y1 + uy * e;
      var quad = [
        [ax + nx * h, ay + ny * h], [ax - nx * h, ay - ny * h], [bx - nx * h, by - ny * h],
        [ax + nx * h, ay + ny * h], [bx - nx * h, by - ny * h], [bx + nx * h, by + ny * h]
      ];
      for (var k = 0; k < quad.length; k++) pos.push(quad[k][0], H - quad[k][1], 0);
    }
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    return g;
  }

  function interpLog(pts, x) {
    var lx = Math.log10(x);
    if (lx <= Math.log10(pts[0][0])) return pts[0][1];
    for (var i = 1; i < pts.length; i++) {
      var a = Math.log10(pts[i - 1][0]), b = Math.log10(pts[i][0]);
      if (lx <= b) {
        var t = (b === a) ? 1 : (lx - a) / (b - a);
        return pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1]);
      }
    }
    return pts[pts.length - 1][1];
  }

  function fmtK(v) {
    return v >= 1000 ? (v / 1000) + 'k' : String(v);
  }
  function round1(v) {
    return (Math.round((v + 1e-9) * 10) / 10).toFixed(1);
  }

  /* ── build the ten panels ─────────────────────────────────────── */
  DATA.forEach(function (panel, idx) {
    var col = idx % COLS, row = Math.floor(idx / COLS);
    var cellX = OUTER_L + col * (CELL_W + GAP_X);
    var cellY = TOP + row * (CELL_H + GAP_Y);
    var plot = {
      l: cellX + PAD_L,
      r: cellX + CELL_W - PAD_R,
      t: cellY + PAD_T,
      b: cellY + CELL_H - PAD_B
    };
    plot.w = plot.r - plot.l;
    plot.h = plot.b - plot.t;

    function X(v) {
      return plot.l + ((Math.log10(v) - Math.log10(panel.xlim[0])) / (Math.log10(panel.xlim[1]) - Math.log10(panel.xlim[0]))) * plot.w;
    }
    function Y(v) {
      return plot.t + (1 - (v - panel.ylim[0]) / (panel.ylim[1] - panel.ylim[0])) * plot.h;
    }

    /* Title */
    scene.add(makeText('(' + panel.letter + ') ' + panel.title, {
      size: 12.5, weight: 600, color: PAL.ink, ax: 'left', ay: 'top', x: cellX, y: cellY - 1
    }));

    /* Horizontal dotted grid + y tick labels */
    panel.yticks.forEach(function (t) {
      var yy = Y(t);
      var gg = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(plot.l, H - yy, 0), new THREE.Vector3(plot.r, H - yy, 0)
      ]);
      var gl = new THREE.Line(gg, new THREE.LineDashedMaterial({ color: 0xdfe3e8, dashSize: 2, gapSize: 2.6, depthTest: false, transparent: true }));
      gl.computeLineDistances();
      gl.renderOrder = 2;
      scene.add(gl);
      scene.add(makeText(String(t), {
        size: 10.2, weight: 400, color: PAL.tick, ax: 'right', ay: 'middle', x: plot.l - 6, y: yy
      }));
    });

    /* Spines + tick marks */
    var spines = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(plot.l, H - plot.t, 0), new THREE.Vector3(plot.l, H - plot.b, 0),
      new THREE.Vector3(plot.l, H - plot.b, 0), new THREE.Vector3(plot.r, H - plot.b, 0)
    ]);
    var spineMesh = new THREE.LineSegments(spines, new THREE.LineBasicMaterial({ color: 0xb6bdc6, depthTest: false, transparent: true }));
    spineMesh.renderOrder = 3;
    scene.add(spineMesh);

    var tickPts = [];
    panel.yticks.forEach(function (t) {
      var yy = H - Y(t);
      tickPts.push(new THREE.Vector3(plot.l - 3, yy, 0), new THREE.Vector3(plot.l, yy, 0));
    });
    panel.xticks.forEach(function (t) {
      var xx = X(t);
      tickPts.push(new THREE.Vector3(xx, H - plot.b, 0), new THREE.Vector3(xx, H - (plot.b + 3), 0));
      scene.add(makeText(fmtK(t), {
        size: 10.2, weight: 400, color: PAL.tick, ax: 'center', ay: 'top', x: xx, y: plot.b + 4.5
      }));
    });
    var tickGeo = new THREE.BufferGeometry().setFromPoints(tickPts);
    var tickMesh = new THREE.LineSegments(tickGeo, new THREE.LineBasicMaterial({ color: 0xb6bdc6, depthTest: false, transparent: true }));
    tickMesh.renderOrder = 3;
    scene.add(tickMesh);

    /* Gain fill between the two frontiers (vertex alpha gradient). */
    var ovf = panel.ov, qwf = panel.qw;
    var lo = Math.max(ovf[0][0], qwf[0][0]);
    var hi = Math.min(ovf[ovf.length - 1][0], qwf[qwf.length - 1][0]);
    if (hi > lo) {
      var l0 = Math.log10(lo), l1 = Math.log10(hi), N = 64;
      var fpos = [], falpha = [];
      var prev = null;
      var topA = 0.21, botA = 0.025;
      for (var s = 0; s <= N; s++) {
        var xv = Math.pow(10, l0 + (l1 - l0) * s / N);
        var yo = interpLog(ovf, xv), yq = interpLog(qwf, xv);
        var cur = { x: X(xv), yt: Y(yo), yb: Y(yq), ok: yo >= yq };
        if (prev && prev.ok && cur.ok) {
          /* tri 1: prev top, prev bottom, cur top */
          fpos.push(prev.x, H - prev.yt, 0, prev.x, H - prev.yb, 0, cur.x, H - cur.yt, 0);
          falpha.push(topA, botA, topA);
          /* tri 2: cur top, prev bottom, cur bottom */
          fpos.push(cur.x, H - cur.yt, 0, prev.x, H - prev.yb, 0, cur.x, H - cur.yb, 0);
          falpha.push(topA, botA, botA);
        }
        prev = cur;
      }
      if (fpos.length) {
        var fg = new THREE.BufferGeometry();
        fg.setAttribute('position', new THREE.Float32BufferAttribute(fpos, 3));
        fg.setAttribute('aAlpha', new THREE.Float32BufferAttribute(falpha, 1));
        var fm = new THREE.ShaderMaterial({
          transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
          uniforms: { uColor: { value: new THREE.Color(PAL.ov) }, uOpacity: { value: 1 } },
          vertexShader: 'attribute float aAlpha; uniform float uOpacity; varying float vA; void main(){ vA = aAlpha * uOpacity; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
          fragmentShader: 'uniform vec3 uColor; varying float vA; void main(){ gl_FragColor = vec4(uColor, vA); }'
        });
        var fmesh = new THREE.Mesh(fg, fm);
        fmesh.renderOrder = 1;
        scene.add(fmesh);
        fillMats.push(fm);
      }
    }

    /* Frontier ribbons */
    function addFrontier(pts, width, color) {
      var design = pts.map(function (p) { return { x: X(p[0]), y: Y(p[1]) }; });
      var geo = ribbonGeometry(design, width);
      var mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: color, side: THREE.DoubleSide, depthTest: false, transparent: true }));
      mesh.renderOrder = 6;
      scene.add(mesh);
      ribbonAnims.push({ geo: geo, total: geo.index.count, d: idx * 0.04 });
    }
    addFrontier(qwf, 1.7, PAL.qw);
    addFrontier(ovf, 2.4, PAL.ov);

    /* Frontier markers */
    function addPoint(px, py, model, p, order) {
      var grp = new THREE.Group();
      grp.position.set(px, H - py, 0);
      var haloGeo, dotGeo, dotColor;
      if (model === 'ov') {
        haloGeo = new THREE.PlaneGeometry(8.6, 8.6);
        dotGeo = new THREE.PlaneGeometry(5.8, 5.8);
        dotColor = PAL.ov;
      } else {
        haloGeo = new THREE.CircleGeometry(4.2, 18);
        dotGeo = new THREE.CircleGeometry(2.9, 18);
        dotColor = PAL.qw;
      }
      var halo = new THREE.Mesh(haloGeo, new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true, opacity: 0.96 }));
      halo.renderOrder = 7;
      var dot = new THREE.Mesh(dotGeo, new THREE.MeshBasicMaterial({ color: dotColor, depthTest: false, transparent: true }));
      dot.renderOrder = 8;
      grp.add(halo);
      grp.add(dot);
      scene.add(grp);
      popAnims.push({ g: grp, d: idx * 0.04 + 0.18 + order * 0.022 });
      pickables.push({ px: px, py: py, panel: panel, model: model, tokens: p[0], score: p[1], cfg: p[2] });
    }
    ovf.forEach(function (p, i) { addPoint(X(p[0]), Y(p[1]), 'ov', p, i); });
    qwf.forEach(function (p, i) { addPoint(X(p[0]), Y(p[1]), 'qw', p, i); });

    /* Matched-budget arrow + dotted drop line */
    var m = panel.match;
    var xm = X(m.x), xq = X(m.qx), yArrow = Y(m.qy), ym = Y(m.y);
    var dg = dashedGeometry(xm, yArrow, xm, ym, 2.3, 2.4, 1.0);
    if (dg) {
      var dm = new THREE.Mesh(dg, new THREE.MeshBasicMaterial({ color: PAL.arrow, transparent: true, opacity: 0.7, side: THREE.DoubleSide, depthTest: false }));
      dm.renderOrder = 4;
      scene.add(dm);
    }
    var head = 6.2, halfW = 3.0;
    var xStart = xq - 3.5, xEnd = xm + head;
    if (xStart > xEnd + 1) {
      var ag = ribbonGeometry([{ x: xEnd, y: yArrow }, { x: xStart, y: yArrow }], 1.15);
      var am = new THREE.Mesh(ag, new THREE.MeshBasicMaterial({ color: PAL.arrow, side: THREE.DoubleSide, depthTest: false, transparent: true }));
      am.renderOrder = 5;
      scene.add(am);
    }
    var tri = new THREE.BufferGeometry();
    tri.setAttribute('position', new THREE.Float32BufferAttribute([
      xm, H - yArrow, 0,
      xm + head, H - (yArrow - halfW), 0,
      xm + head, H - (yArrow + halfW), 0
    ], 3));
    var tm = new THREE.Mesh(tri, new THREE.MeshBasicMaterial({ color: PAL.arrow, side: THREE.DoubleSide, depthTest: false, transparent: true }));
    tm.renderOrder = 5;
    scene.add(tm);

    /* Peak score labels */
    var ovLast = ovf[ovf.length - 1], qwLast = qwf[qwf.length - 1];
    scene.add(makeText(round1(ovLast[1]), {
      size: 11.5, weight: 700, color: PAL.ovText, ax: 'right', ay: 'bottom', x: X(ovLast[0]) + 2.5, y: Y(ovLast[1]) - 6.5
    }));
    scene.add(makeText(round1(qwLast[1]), {
      size: 10.8, weight: 700, color: PAL.qwText, ax: 'left', ay: 'middle', x: X(qwLast[0]) + 5.5, y: Y(qwLast[1])
    }));

    /* Token-ratio callout */
    var ratioTxt = (m.ge ? '\u2265' : '') + m.ratio.toFixed(1) + '\u00d7';
    scene.add(makeText(ratioTxt, {
      size: 16, weight: 700, color: PAL.ovText, ax: 'right', ay: 'bottom', x: plot.r - 1, y: plot.b - 10.8
    }));
    scene.add(makeText('fewer visual tokens', {
      size: 9.2, weight: 500, color: PAL.muted, ax: 'right', ay: 'bottom', x: plot.r - 1, y: plot.b - 1.2
    }));

    /* Shared axis titles */
    if (col === 0) {
      scene.add(makeText('Score', {
        size: 11.5, weight: 600, color: PAL.axisTitle, rot: Math.PI / 2, x: 10, y: (plot.t + plot.b) / 2
      }));
    }
  });

  scene.add(makeText('Mean visual tokens per video (log scale)', {
    size: 11.5, weight: 500, color: PAL.axisTitle, ax: 'center', ay: 'bottom', x: W / 2, y: H - 4
  }));

  /* ── render / animation ───────────────────────────────────────── */
  var reduceMotion = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var started = false, animating = false, revealed = false;

  function render() {
    renderer.render(scene, camera);
  }

  function applyFinal() {
    ribbonAnims.forEach(function (r) { r.geo.setDrawRange(0, r.total); });
    popAnims.forEach(function (p) { p.g.scale.setScalar(1); });
    fillMats.forEach(function (m) { m.uniforms.uOpacity.value = 1; });
    revealed = true;
  }

  function applyProgress(t) {
    ribbonAnims.forEach(function (r) {
      var local = Math.max(0, Math.min(1, (t - r.d) / 0.55));
      var e = 1 - Math.pow(1 - local, 3);
      r.geo.setDrawRange(0, Math.floor(r.total / 6 * e) * 6);
    });
    popAnims.forEach(function (p) {
      var local = Math.max(0, Math.min(1, (t - p.d) / 0.3));
      var e = 1 - Math.pow(1 - local, 3);
      p.g.scale.setScalar(Math.max(0.001, e));
    });
    fillMats.forEach(function (m) {
      m.uniforms.uOpacity.value = Math.max(0, Math.min(1, (t - 0.25) / 0.55));
    });
  }

  function runReveal() {
    if (reduceMotion) {
      applyFinal();
      render();
      return;
    }
    animating = true;
    ribbonAnims.forEach(function (r) { r.geo.setDrawRange(0, 0); });
    popAnims.forEach(function (p) { p.g.scale.setScalar(0.001); });
    fillMats.forEach(function (m) { m.uniforms.uOpacity.value = 0; });
    var t0 = null, duration = 1150;
    function frame(now) {
      if (t0 === null) t0 = now;
      var t = Math.min(1, (now - t0) / duration);
      applyProgress(t);
      render();
      if (t < 1) {
        window.requestAnimationFrame(frame);
      } else {
        animating = false;
        applyFinal();
        render();
      }
    }
    window.requestAnimationFrame(frame);
  }

  function start() {
    if (started) return;
    started = true;
    runReveal();
  }

  if (reduceMotion || !('IntersectionObserver' in window)) {
    start();
  } else {
    var io = new IntersectionObserver(function (entries) {
      for (var i = 0; i < entries.length; i++) {
        if (entries[i].isIntersecting) { start(); io.disconnect(); break; }
      }
    }, { threshold: 0.15 });
    io.observe(stage);
  }

  function resize() {
    var cw = stage.clientWidth, ch = stage.clientHeight;
    if (!cw || !ch) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(cw, ch, false);
    if (started && !animating) render();
  }
  if ('ResizeObserver' in window) {
    new ResizeObserver(resize).observe(stage);
  } else {
    window.addEventListener('resize', resize);
  }
  resize();

  var detachPoints = bindPoints(canvas, pickables, W, H, { ov: '#1783ff', qw: '#e8890c' });
  canvas.addEventListener('webglcontextlost', function (e) {
    e.preventDefault();
    detachPoints();
    showFallback();
  }, { once: true });

  function fillTip(p, color) {
    if (!tip || !p) return;
    tip.textContent = '';
    var head = document.createElement('div');
    head.className = 'tip-head';
    var sw = document.createElement('i');
    sw.style.background = color;
    if (p.model === 'qw') sw.style.borderRadius = '50%';
    head.appendChild(sw);
    head.appendChild(document.createTextNode(p.model === 'ov' ? 'OV2.5-9B · codec input' : 'Qwen3.5-9B · uniform frames'));
    var sub = document.createElement('div');
    sub.className = 'tip-sub';
    sub.textContent = '(' + p.panel.letter + ') ' + p.panel.title + ' · ' + p.cfg;
    tip.appendChild(head);
    tip.appendChild(sub);
    function row(label, value) {
      var r = document.createElement('div');
      r.className = 'tip-row';
      var l = document.createElement('span'); l.textContent = label;
      var v = document.createElement('b'); v.textContent = value;
      r.appendChild(l); r.appendChild(v);
      tip.appendChild(r);
    }
    row('Visual tokens per video', p.tokens.toLocaleString('en-US'));
    row('Score', p.score.toFixed(2));
  }

  // Use the nearest point in CSS pixels, even during reveal or after zoom.
  // The highlight and tooltip stay anchored until a different point is hit.
  function bindPoints(surface, points, width, height, colors) {
    var parent = surface.parentElement;
    var scroller = surface === canvas ? parent.parentElement : parent;
    var marker = document.createElement('div');
    marker.className = 'pareto-focus';
    marker.hidden = true;
    parent.appendChild(marker);
    parent.appendChild(tip);
    var current = null;

    function clear() {
      if (!current) return;
      current = null;
      marker.hidden = tip.hidden = true;
      surface.style.cursor = '';
    }

    function inspect(e) {
      if (e.type === 'pointermove' && e.pointerType === 'touch') return;
      var rect = surface.getBoundingClientRect();
      var sx = rect.width / width, sy = rect.height / height;
      var best = null, distance = e.pointerType === 'touch' ? 18 : 12;
      for (var i = 0; i < points.length; i++) {
        var p = points[i];
        var d = Math.hypot(rect.left + p.px * sx - e.clientX, rect.top + p.py * sy - e.clientY);
        if (d < distance) { best = p; distance = d; }
      }
      if (best === current) return;
      if (!best) { clear(); return; }
      current = best;
      var x = best.px * sx, y = best.py * sy;
      marker.style.left = x + 'px';
      marker.style.top = y + 'px';
      marker.style.color = colors[best.model];
      marker.style.borderRadius = best.model === 'ov' ? '2px' : '50%';
      fillTip(best, colors[best.model]);
      marker.hidden = tip.hidden = false;
      surface.style.cursor = 'pointer';

      // Keep the tooltip inside the visible part of a horizontally scrolled chart.
      var left = scroller.scrollLeft + 4;
      var right = left + scroller.clientWidth - tip.offsetWidth - 8;
      var top = rect.height - tip.offsetHeight - 4;
      var tx = x + 16 <= right ? x + 16 : x - tip.offsetWidth - 16;
      var ty = y - tip.offsetHeight / 2;
      if (tx < left) ty = y > rect.height / 2 ? y - tip.offsetHeight - 14 : y + 14;
      tip.style.left = Math.max(left, Math.min(right, tx)) + 'px';
      tip.style.top = Math.max(4, Math.min(top, ty)) + 'px';
    }

    var events = new AbortController();
    var options = { signal: events.signal };
    surface.addEventListener('pointermove', inspect, options);
    surface.addEventListener('pointerdown', inspect, options);
    surface.addEventListener('pointerleave', function (e) {
      if (e.pointerType !== 'touch') clear();
    }, options);
    scroller.addEventListener('scroll', clear, options);
    window.addEventListener('resize', clear, options);
    window.addEventListener('blur', clear, options);
    document.addEventListener('pointerdown', function (e) {
      if (e.target !== surface) clear();
    }, options);
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') clear();
    }, options);
    return function () {
      events.abort();
      clear();
      marker.remove();
    };
  }
})();
