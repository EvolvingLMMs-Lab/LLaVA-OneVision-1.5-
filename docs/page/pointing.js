/* Figure 6. Source: paper p.16, Fig.7. Images are embedded assets extracted
   verbatim from pointing-gesture.svg. Tile offsets follow the PDF clip paths. */
(function () {
  'use strict';

  const figure = document.querySelector('#pointing-figure .gesture');
  if (!figure) return;
  const folder = 'https://raw.githubusercontent.com/anxiangsir/asset/44729f52d147cc392fa4c6b72e580aa2e1bd1342/OneVision/OV2.5/assets/figures/pointing/';
  const grids = [...figure.querySelectorAll('.gest-grid')];
  // In source-grid order, indices into the packed 11 × 6 canvas (-1 = no tile).
  const readiness = [
    41, 42,  0, -1, -1, -1, -1, 43, 44, 45, 46,
    47, 48, 49, 50, -1, -1, 28, 51, 52, 53, 54,
    55, 56, -1, -1, -1, -1, -1, 57, 58, 59, 60,
    -1, 61, -1, -1, -1, -1, -1, -1, -1, 62, 63,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, 40, -1, -1, -1
  ];
  const apc = [
     4,  5,  6, 37, 38, 55, 25, 39,  7,  8, 34,
     9, 10, 40, 41, 11, 26, 12, 42, 43,  0,  2,
    56, 44, 27, 13, 28, 45, 14, 46, 29, 30,  3,
    47, 48, 15, 49, 31, 57, 60, 16, 17, 50, 51,
    18, 52, 19, 20, 21, 53, 58, 61, 62, 63, 36,
     1, 35, 54, 59, 32, 22, 33, 23, 24, 64, 65
  ];
  const counts = { 0: 3, 7: 4, 13: 2, 32: 3, 62: 2 };
  const files = ['reference.png', 'readiness.jpg', 'apc.jpg',
    ...Array.from({length: 13}, (_, i) => 'leaf-' + (i + 1) + '.png')];
  const assets = files.map(file => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = folder + file;
    return img;
  });

  function position(el, index) {
    el.style.left = (index % 11 * 100 / 11) + '%';
    el.style.top = (Math.floor(index / 11) * 100 / 6) + '%';
  }

  function drawGrid(grid, image, map) {
    const canvas = document.createElement('canvas');
    canvas.width = 528;
    canvas.height = 288;
    const ctx = canvas.getContext('2d');
    if (map) {
      map.forEach((tile, i) => {
        if (tile < 0) return;
        ctx.drawImage(image, tile % 11 * 48, Math.floor(tile / 11) * 48, 48, 48,
          i % 11 * 48, Math.floor(i / 11) * 48, 48, 48);
      });
    } else {
      ctx.drawImage(image, 0, 0);
    }
    grid.appendChild(canvas);
    grid.insertAdjacentHTML('beforeend', '<i class="gest-hand"></i><i class="gest-leaf"></i><i class="gest-highlight"></i>');
    if (map === readiness) {
      for (const [i, n] of Object.entries(counts)) {
        const tag = document.createElement('span');
        tag.textContent = '×' + n;
        position(tag, Number(i));
        grid.appendChild(tag);
      }
    }
  }

  function linkGrids() {
    const readout = figure.querySelector('.gest-cells');
    const reset = figure.querySelector('.gest-reset');
    const hint = 'Hover over or tap a cell to compare coverage at that location.';
    let current = 39, pinned = false;
    function show(i) {
      current = i;
      const row = Math.floor(i / 11), col = i % 11;
      const region = i === 32 ? ' · leaves' : (row === 3 || row === 4) && col >= 5 && col <= 7 ? ' · pointing hand' : '';
      const label = `Row ${row + 1}, column ${col + 1}${region}`;
      const status = readiness[i] < 0 ? 'skipped it' : counts[i] ? `selected it ${counts[i]} times` : 'selected it';
      readout.innerHTML = `<strong>${label}</strong><span class="gest-ready">Readiness ${status}</span><span class="gest-apc">APC selected it once</span>`;
      reset.hidden = !pinned;
      grids.forEach(grid => {
        position(grid.querySelector('.gest-highlight'), i);
        grid.classList.add('inspecting');
        grid.setAttribute('aria-valuenow', i + 1);
        grid.setAttribute('aria-valuetext', label + ', Readiness ' + status + ', APC selected it once');
      });
    }
    function clear() {
      pinned = false;
      reset.hidden = true;
      readout.textContent = hint;
      grids.forEach(grid => grid.classList.remove('inspecting'));
    }
    function cell(grid, e) {
      const r = grid.getBoundingClientRect();
      const index = (v, n) => Math.max(0, Math.min(n - 1, Math.floor(v * n)));
      return index((e.clientY-r.top)/r.height, 6) * 11 + index((e.clientX-r.left)/r.width, 11);
    }
    grids.forEach(grid => {
      grid.tabIndex = 0;
      grid.setAttribute('role', 'slider');
      grid.setAttribute('aria-valuemin', 1);
      grid.setAttribute('aria-valuemax', 66);
      grid.setAttribute('aria-valuenow', current + 1);
      grid.addEventListener('pointermove', e => {
        if (pinned || e.pointerType === 'touch') return;
        const i = cell(grid, e);
        if (current !== i || !grid.classList.contains('inspecting')) show(i);
      });
      grid.addEventListener('pointerleave', () => { if (!pinned) clear(); });
      grid.addEventListener('click', e => {
        const i = cell(grid, e);
        if (pinned && i === current) return clear();
        pinned = true;
        show(i);
      });
      grid.addEventListener('focus', () => { if (grid.matches(':focus-visible')) show(current); });
      grid.addEventListener('blur', () => { if (!pinned) clear(); });
      grid.addEventListener('keydown', e => {
        const offset = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -11, ArrowDown: 11 }[e.key];
        if (e.key === 'Escape') return clear();
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          pinned = !pinned;
          return show(current);
        }
        if (offset === undefined) return;
        e.preventDefault();
        show(Math.min(65, Math.max(0, current + offset)));
      });
    });
    reset.addEventListener('click', clear);
    clear();
  }

  function timeline() {
    const tracks = figure.querySelector('.gest-tracks');
    const slider = tracks.querySelector('input');
    const moment = figure.querySelector('.gest-moment');
    const lines = [...tracks.querySelectorAll('.gest-line')];
    const intervals = [[59, 66], [100, 102], [60, 66]];
    const percent = t => (t - 55) * 2 + '%';
    lines.forEach((line, i) => {
      const [a,b] = intervals[i];
      line.style.setProperty('--from', percent(a));
      line.style.setProperty('--to', percent(b));
    });
    function update() {
      const t = slider.valueAsNumber;
      tracks.style.setProperty('--time', percent(t));
      const active = intervals.map(([a, b]) => t >= a && t <= b);
      lines.forEach((line, i) => line.classList.toggle('active', active[i]));
      const status = active[2] ? 'APC prediction overlaps the annotation' : active[0] ? 'Annotation only' :
        active[1] ? 'Readiness prediction only' : 'Outside all intervals';
      moment.innerHTML = `<strong>${t.toFixed(2)} s</strong> ${status}`;
      slider.setAttribute('aria-valuetext', moment.textContent);
    }
    slider.addEventListener('input', update);
    update();
  }

  function replay() {
    const strip = figure.querySelector('.gest-strip');
    const play = figure.querySelector('.gest-play');
    const [prev, next] = figure.querySelectorAll('.gest-current button');
    const preview = figure.querySelector('.gest-current img');
    const info = figure.querySelector('.gest-current output');
    let frame = 1, timer = null, paused = false;
    const buttons = assets.slice(3).map((img, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.setAttribute('aria-label', `Frame ${i+1}, ${i === 1 ? '61.63 s, selected by Top-K and APC' : 'selected by Top-K only'}`);
      img.alt = '';
      button.append(img);
      button.addEventListener('click', () => { stop(); select(i); });
      button.addEventListener('pointerenter', e => {
        if (e.pointerType === 'mouse' && !timer && !paused) select(i);
      });
      strip.appendChild(button);
      return button;
    });
    function select(i) {
      frame = (i + buttons.length) % buttons.length;
      buttons.forEach((btn, j) => {
        btn.setAttribute('aria-pressed', frame === j);
        btn.tabIndex = frame === j ? 0 : -1;
      });
      preview.src = assets[frame+3].src;
      info.innerHTML = `<strong>Frame ${frame+1}${frame === 1 ? ' · 61.63 s' : ''}</strong><br>` +
        (frame === 1 ? 'Selected by Top-K and APC' : 'Selected by Top-K only');
    }
    function stop(pause = false) {
      clearInterval(timer);
      timer = null;
      paused = pause;
      play.classList.remove('playing');
      play.textContent = paused ? 'Resume' : 'Play 13 frames';
    }
    strip.addEventListener('keydown', e => {
      if (!['ArrowLeft','ArrowRight'].includes(e.key)) return;
      e.preventDefault();
      stop();
      select(frame + (e.key === 'ArrowLeft' ? -1 : 1));
      buttons[frame].focus();
    });
    prev.addEventListener('click', () => { stop(); select(frame - 1); });
    next.addEventListener('click', () => { stop(); select(frame + 1); });
    play.addEventListener('click', () => {
      if (timer) return stop(true);
      if (!paused) select(0);
      paused = false;
      play.classList.add('playing');
      play.textContent = 'Pause';
      timer = setInterval(() => {
        select(frame+1);
        if (frame === 12) stop();
      }, 550);
    });
    document.addEventListener('visibilitychange', () => { if (document.hidden && timer) stop(true); });
    select(frame);
  }

  Promise.all(assets.map(img => img.decode())).then(() => {
    grids.forEach((grid, i) => drawGrid(grid, assets[i], [null, readiness, apc][i]));
    linkGrids();
    timeline();
    replay();
    document.getElementById('pointing-original').hidden = true;
    figure.hidden = false;
  }).catch(err => console.warn('Using original Figure 6', err));
})();
