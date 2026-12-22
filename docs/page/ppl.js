/* Figure 5. Recovered from the paths in the paper, p.15, Fig.6.
   Embedded plot values match the downloadable Figure 5 CSV. */
(function () {
  'use strict';

  const plot = document.getElementById('ppl-plot');
  if (!plot) return;
  const svg = plot.querySelector('svg');
  const tip = plot.querySelector('.ppl-tip');
  const original = document.getElementById('ppl-original');
  const interactive = document.getElementById('ppl-interactive');
  const stepper = interactive.querySelector('.ppl-stepper');
  const [prev, reset, next] = stepper.querySelectorAll('button');
  // Step, Readiness-trained ΔPPL, APC-trained ΔPPL. Step 0 is shared.
  const rows = [
    [0, -0.013815, -0.013815],
    [64, -0.009427, -0.017463],
    [128, -0.005137, -0.010624],
    [192, -0.008329, -0.007742],
    [256, -0.007861, -0.010366],
    [320, -0.003183, -0.008584],
    [384, -0.000504, -0.010427],
    [448, -0.003172, -0.012970],
    [512, -0.000725, -0.014918],
    [576, -0.004894, -0.007834],
    [640, -0.006663, -0.010628],
    [704, -0.005480, -0.009695],
    [768, -0.006480, -0.014801],
    [832, -0.004583, -0.015254],
    [896, -0.005421, -0.014070],
    [960, -0.005897, -0.016415],
    [1024, -0.002100, -0.014213],
    [1088, -0.002291, -0.013704],
    [1152, -0.004913, -0.013214],
    [1216, -0.007560, -0.019176],
    [1280, -0.004817, -0.014318],
    [1344, -0.004095, -0.016378],
    [1408, -0.007544, -0.015863],
    [1472, -0.004598, -0.013424],
    [1536, -0.008434, -0.016951],
    [1600, -0.003208, -0.015320],
    [1664, -0.003761, -0.014543],
    [1728, -0.004719, -0.017739],
    [1792, -0.006377, -0.014763],
    [1856, -0.005202, -0.018101],
    [1920, -0.004329, -0.014942],
    [1984, -0.002060, -0.011645],
    [2048, -0.001035, -0.010272],
    [2112, -0.001314, -0.014632],
    [2176, -0.001186, -0.016412],
    [2240, -0.002656, -0.015621],
    [2304, -0.004110, -0.016102],
    [2368, -0.002627, -0.015943],
    [2432, -0.003515, -0.019433],
    [2496, -0.005051, -0.017601],
    [2560, -0.004399, -0.016172],
    [2624, -0.003721, -0.017960],
    [2688, -0.004515, -0.017551],
    [2752, -0.004173, -0.020785],
    [2816, -0.003863, -0.018260],
    [2880, -0.005171, -0.018356],
    [2944, -0.005973, -0.018546],
    [3008, -0.005041, -0.018670],
    [3072, -0.005766, -0.019622],
    [3136, -0.005338, -0.018272],
    [3200, -0.004431, -0.018648],
    [3264, -0.003954, -0.018117],
    [3328, -0.003958, -0.019313],
    [3392, -0.004378, -0.017451],
    [3456, -0.005250, -0.019626],
    [3520, -0.005035, -0.020726],
    [3584, -0.005798, -0.020751],
    [3648, -0.005329, -0.020102],
    [3712, -0.004769, -0.020258],
    [3776, -0.004832, -0.019058],
    [3840, -0.004654, -0.019429],
    [3904, -0.004240, -0.020077],
    [3968, -0.004821, -0.019405],
    [4032, -0.005075, -0.020334],
    [4096, -0.004418, -0.019977],
    [4160, -0.004788, -0.020423],
    [4224, -0.004647, -0.019719],
    [4288, -0.004669, -0.019909],
    [4352, -0.004978, -0.019972],
    [4416, -0.005557, -0.020471],
    [4480, -0.005889, -0.019761],
    [4497, -0.005438, -0.019878]
  ];
  const last = rows.length - 1;
  const end = rows[last][0];
  const stepText = step => step.toLocaleString('en-US');
  const valueText = v => v.toFixed(6).replace('-', '−');
  const series = [
    { label: 'Readiness-trained', key: 'ready', col: 1 },
    { label: 'APC-trained', key: 'apc', col: 2 }
  ];
  const shared = [{ label: 'Shared warmup', key: 'shared', col: 1 }];
  let width, height, left, right, overlay;
  let selected = last;

  function x(step) {
    return left + (right - left) * step / end;
  }
  function y(delta) {
    return 36 - delta / 0.0225 * (height - 80);
  }
  function text(x, y, label, anchor = 'middle', fill = '#526174', weight = 400) {
    return `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${fill}" font-weight="${weight}">${label}</text>`;
  }
  function point(px, py, key, radius) {
    const color = key === 'shared' ? 'var(--warm)' : `var(--${key})`;
    const shape = key === 'apc'
      ? `<circle r="${radius}"/>`
      : `<rect x="${-radius}" y="${-radius}" width="${2 * radius}" height="${2 * radius}"/>`;
    return `<g transform="translate(${px} ${py}) rotate(${key === 'shared' ? 45 : 0})" fill="white" stroke="${color}" stroke-width="1.6">${shape}</g>`;
  }

  function draw() {
    width = plot.clientWidth;
    if (!width) return;
    const narrow = width < 560;
    tip.classList.toggle('compact', narrow);
    if (narrow) {
      tip.style.removeProperty('left');
      tip.style.removeProperty('top');
    }
    height = Math.max(288, Math.min(372, Math.round(width * 0.5)));
    left = narrow ? 52 : 62;
    right = width - (narrow ? 22 : 84);
    const bottom = height - 44;
    const ticks = narrow ? [0, 1024, 2048, 3072, end] : [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, end];
    svg.setAttribute('height', height);
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const parts = [
      text(left - 4, 16, 'ΔPPL', 'start', '#334155', 600),
      text(right + 3, 16, narrow ? '143/143 below zero' : 'All 143 checkpoints below zero', 'end', '#007566', 600),
      `<rect x="${left}" y="${y(0)}" width="${right-left}" height="${bottom-y(0)}" fill="#f6fbfa"/>`
    ];
    ticks.forEach(step => {
      parts.push(`<path d="M${x(step)} 36V${bottom}" stroke="#e3edeb"/>`,
        text(x(step), bottom + 18, stepText(step)));
    });
    for (const v of [0, -0.005, -0.010, -0.015, -0.020]) {
      const stroke = v ? 'stroke="#dce8e6"' : 'stroke="#64748b" stroke-dasharray="5 4"';
      parts.push(`<path d="M${left} ${y(v)}H${right}" ${stroke}/>`,
        text(left - 9, y(v) + 4, v ? v.toFixed(3).replace('-', '−') : '0', 'end'));
    }
    parts.push(text((left + right) / 2, height - 3, 'Training step'));
    for (const { key, col } of series) {
      const coords = rows.map(row => `${x(row[0])},${y(row[col])}`).join(' ');
      parts.push(`<polyline points="${coords}" fill="none" stroke="var(--${key})" stroke-width="${narrow ? 1.6 : 2.1}" stroke-linejoin="round" stroke-linecap="round"/>`);
      rows.forEach((row, i) => {
        if (i && (i % (narrow ? 12 : 6) === 0 || i === last)) {
          parts.push(point(x(row[0]), y(row[col]), key, narrow ? 2.2 : 3));
        }
      });
      const final = rows[last][col];
      if (!narrow) parts.push(text(right + 10, y(final) + 4, valueText(final), 'start', key === 'ready' ? '#ad540e' : '#007566', 600));
    }
    parts.push(point(left, y(rows[0][1]), 'shared', 3.8), '<g class="ppl-selection"></g>');
    svg.innerHTML = parts.join('');
    overlay = svg.lastElementChild;
    select(selected, !tip.hidden);
  }

  function select(index, show = true) {
    selected = index;
    prev.disabled = index === 0;
    next.disabled = index === last;
    reset.textContent = show ? 'Hide values' : 'Final step';
    const row = rows[index];
    const step = `Step ${stepText(row[0])}`;
    const items = index ? series : shared;
    plot.setAttribute('aria-valuenow', row[0]);
    plot.setAttribute('aria-valuetext', step + items.map(s => `, ${s.label} ΔPPL ${valueText(row[s.col])}`).join(''));
    if (!show) return;
    const px = x(row[0]);
    overlay.innerHTML = `<path d="M${px} 36V${height-44}" stroke="#64748b" stroke-dasharray="3 3"/>` +
      items.map(s => point(px, y(row[s.col]), s.key, 4.5)).join('');
    tip.innerHTML = `<div><strong>${step}</strong><span>ΔPPL</span></div>` +
      items.map(s => `<div><span><i class="ppl-${s.key}"></i>${s.label}</span><strong>${valueText(row[s.col])}</strong></div>`).join('');
    tip.hidden = false;
    if (tip.classList.contains('compact')) return;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    const tx = px + 14 + w <= width ? px + 14 : px - w - 14;
    const ty = tx < 0 ? 0 : (y(row[1]) + y(row[2]) - h) / 2;
    tip.style.left = Math.max(0, tx) + 'px';
    tip.style.top = Math.max(0, Math.min(height - h, ty)) + 'px';
  }

  function inspect(event) {
    const px = event.clientX - plot.getBoundingClientRect().left;
    let nearest = 0;
    for (let i = 1; i <= last; i++) {
      if (px < (x(rows[i - 1][0]) + x(rows[i][0])) / 2) break;
      nearest = i;
    }
    if (nearest !== selected || tip.hidden) select(nearest);
  }
  function hide() {
    tip.hidden = true;
    reset.textContent = 'Final step';
    overlay.replaceChildren();
  }

  original.hidden = true;
  interactive.hidden = false;
  draw();
  new ResizeObserver(draw).observe(plot);
  plot.addEventListener('pointerdown', inspect);
  plot.addEventListener('pointermove', inspect);
  plot.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') hide(); });
  plot.addEventListener('pointercancel', hide);
  plot.addEventListener('focus', () => select(selected));
  prev.addEventListener('click', () => select(selected - 1));
  next.addEventListener('click', () => select(selected + 1));
  reset.addEventListener('click', () => tip.hidden ? select(last) : hide());
  plot.addEventListener('blur', e => { if (!stepper.contains(e.relatedTarget)) hide(); });
  document.addEventListener('pointerdown', e => { if (!tip.hidden && !interactive.contains(e.target)) hide(); });
  plot.addEventListener('keydown', e => {
    if (e.key === 'Escape') return hide();
    const target = { ArrowLeft: selected-1, ArrowDown: selected-1, ArrowRight: selected+1, ArrowUp: selected+1, Home: 0, End: last }[e.key];
    if (target === undefined) return;
    e.preventDefault();
    select(Math.min(last, Math.max(0, target)));
  });
})();
