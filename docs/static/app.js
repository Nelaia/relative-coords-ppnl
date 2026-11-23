(function () {
  const D = window.DATA, $ = s => document.querySelector(s);
  const CONDS = [['a', 'A'], ['rnum', 'R-num'], ['rnl', 'R-nl'], ['gnum', 'G-num'], ['gnl', 'G-nl']];
  const STAGES = [['zs', 'Zero-shot'], ['fs', 'Few-shot'], ['ft', 'Fine-tuned']];
  const MODEL = { zs: ['Qwen2.5-3B', 'base · zero-shot'], fs: ['Qwen2.5-3B', 'base · few-shot'], ft: ['Qwen2.5-3B', 'QLoRA fine-tuned'] };

  /* theme */
  const store = { get: k => { try { return localStorage.getItem(k); } catch (e) { return null; } },
                  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} } };
  let theme = document.documentElement.dataset.theme || 'light';
  const boards = [];
  const applyTheme = t => {
    theme = t; document.documentElement.dataset.theme = t; store.set('theme', t);
    $('#themeBtn').textContent = t === 'dark' ? 'Light mode' : 'Dark mode';
    boards.forEach(b => b.setTheme(t));
  };
  $('#themeBtn').onclick = () => applyTheme(theme === 'dark' ? 'light' : 'dark');
  applyTheme(theme);

  /* prompt builders: conversion rules of Sect. 4 */
  const join = a => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
  const pt = ([r, c]) => `(${r},${c})`, sg = v => v > 0 ? '+' + v : String(v), spt = ([r, c]) => `(${sg(r)},${sg(c)})`;
  const cells = n => `${n} cell${n > 1 ? 's' : ''}`, sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
  const words = ([dr, dc], ref) => {
    const h = dc ? `${cells(Math.abs(dc))} to the ${dc > 0 ? 'right' : 'left'}` : '', v = dr ? `${cells(Math.abs(dr))} ${dr > 0 ? 'down' : 'up'}` : '';
    return [h, v].filter(Boolean).join(' and ') + (dr ? ' from the ' : ' of the ') + ref;
  };
  const W = 'You are in a 6 by 6 world. ';
  function prompt(q, k) {
    const s = q.start, g = q.goal, o = q.obs;
    if (k === 'a') return W + `There are obstacles that you have to avoid at: ${join(o.map(pt))}. Go from ${pt(s)} to ${pt(g)}`;
    if (k === 'rnum') return W + `All coordinates are relative to the robot. There are obstacles that you have to avoid at: ${join(o.map(x => spt(sub(x, s))))}. Go from (0,0) to ${spt(sub(g, s))}`;
    if (k === 'gnum') return W + `All coordinates are relative to the goal. There are obstacles that you have to avoid at: ${join(o.map(x => spt(sub(x, g))))}. Go from ${spt(sub(s, g))} to (0,0)`;
    const ref = k === 'rnl' ? 'robot' : 'goal', org = k === 'rnl' ? s : g;
    const head = k === 'rnl' ? `The goal is ${words(sub(g, s), 'robot')}. ` : `The robot is ${words(sub(s, g), 'goal')}. `;
    return W + head + 'There are obstacles that you have to avoid. ' + o.map((x, i) => `Obstacle ${i + 1} is ${words(sub(x, org), ref)}.`).join(' ') + ' Go from the robot to the goal.';
  }
  // failure classes as in Sect. 5: invalid path (collision, exit) vs. valid path that does not end at the goal
  const REASON = { goal: 'success', short: 'valid path that does not end at the goal', collision: 'invalid path: collision', exit: 'invalid path: exit from the grid' };
  const verdict = (res, ok) => ok ? 'Success' : 'Failure — ' + (res.status === 'goal' ? 'reaches the goal but longer than the reference' : REASON[res.status]);

  /* demo */
  const board = new Board($('#demoStage'), { theme, dof: false, scrolly: true });
  boards.push(board);
  const st = { set: 'g1', qi: 0, stage: 'ft', cond: 'rnl' };
  const q = () => D[st.set][st.qi];
  const btn = (html, on, active) => { const b = document.createElement('button'); b.type = 'button'; b.innerHTML = html;
    b.setAttribute('aria-pressed', active); b.onclick = on; return b; };
  const mark = ok => `<i class="${ok ? 'ok' : 'bad'}" role="img" aria-label="${ok ? 'success' : 'failure'}" title="${ok ? 'success' : 'failure'}"></i>`;

  const FRAME = { a: 'Absolute, numeric', rnum: 'Robot, signed numeric', rnl: 'Robot, natural language', gnum: 'Goal, signed numeric', gnl: 'Goal, natural language' };
  const ST = Object.fromEntries(STAGES);

  /* results matrix: rows = maps, columns = stage x input, built from the shortlist CSVs */
  function renderMatrix() {
    const rows = D[st.set], stages = STAGES.filter(([k]) => rows[0].res[k]);
    const head1 = `<tr><th rowspan="2" scope="col">Map</th>${stages.map(([, l]) => `<th colspan="5" scope="colgroup" class="sg">${l}</th>`).join('')}</tr>`;
    const head2 = `<tr>${stages.map(() => CONDS.map(([, l]) => `<th scope="col" class="cc"><span>${l}</span></th>`).join('')).join('')}</tr>`;
    const body = rows.map((y, i) => `<tr${i === st.qi ? ' class="cur"' : ''}><th scope="row"><button type="button" data-q="${i}" aria-pressed="${i === st.qi}">#${y.id}</button></th>` +
      stages.map(([s, sl]) => CONDS.map(([c, cl]) => {
        const ok = y.res[s][c].ok, on = i === st.qi && s === st.stage && c === st.cond;
        return `<td class="${CONDS[0][0] === c ? 'sg' : ''}"><button type="button" class="cell ${ok ? 'ok' : 'bad'}" data-q="${i}" data-s="${s}" data-c="${c}" aria-pressed="${on}" aria-label="Map #${y.id}, ${sl}, ${cl}: ${ok ? 'success' : 'failure'}"></button></td>`;
      }).join('')).join('') + '</tr>').join('');
    const foot = `<tr><th scope="row">Successes (of ${rows.length})</th>${stages.map(([s]) => CONDS.map(([c]) => `<td class="${CONDS[0][0] === c ? 'sg' : ''}">${rows.filter(y => y.res[s][c].ok).length}</td>`).join('')).join('')}</tr>`;
    $('#matrix').innerHTML = `<caption>Success per map (rows), stage and input (columns). Green: success, red: failure.</caption><thead>${head1}${head2}</thead><tbody>${body}</tbody><tfoot>${foot}</tfoot>`;
  }
  $('#matrix').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    const qi = +b.dataset.q, mapChanged = qi !== st.qi; st.qi = qi;
    if (b.dataset.s) { st.stage = b.dataset.s; st.cond = b.dataset.c; }
    renderAll(mapChanged);
  });

  /* the five inputs of one map side by side, with each output */
  function renderCompare() {
    const x = q();
    $('#mapTitle').textContent = `Map #${x.id} · ${x.obs.length} obstacles · ${ST[st.stage]}`;
    $('#refText').textContent = x.ans;
    $('#compare').innerHTML = CONDS.map(([c, l]) => {
      const r = x.res[st.stage][c], cut = r.path.length >= 70;
      return `<button type="button" class="cmp" data-c="${c}" aria-pressed="${c === st.cond}">
        <span class="cmphead"><b>${l}</b><span class="fr">${FRAME[c]}</span><span class="vd ${r.ok ? 'ok' : 'bad'}">${r.ok ? 'Success' : 'Failure'}</span></span>
        <code class="cmpin">${prompt(x, c)}</code>
        <span class="cmpout">Output: <code>${r.path}${cut ? ' … (truncated, repeating)' : ''}</code></span>
      </button>`;
    }).join('');
  }
  $('#compare').addEventListener('click', e => { const b = e.target.closest('.cmp'); if (!b) return; st.cond = b.dataset.c; renderAll(false); });

  function renderAll(newMap = true) {
    $('#setSeg').replaceChildren(...[['g1', 'Before vs. after fine-tuning'], ['g2', 'Fine-tuned, five inputs']].map(([k, l]) =>
      btn(l, () => { st.set = k; st.qi = 0; st.stage = 'ft'; renderAll(); }, st.set === k)));
    $('#setNote').textContent = st.set === 'g1'
      ? 'Twelve maps on which every input fails before fine-tuning (zero-shot and few-shot) and every input succeeds after QLoRA fine-tuning.'
      : 'Ten maps on which fine-tuned R-nl succeeds on every reachable query; the other four inputs fail on 0 to 4 of them.';
    renderMatrix(); renderCompare(); fill();
    if (newMap) board.setMap(q());
    if (live) run();
  }
  function fill() { $('#verdict').className = 'verdict'; $('#verdict').textContent = ''; }
  let runId = 0;
  async function run() {
    const id = ++runId, x = q(), r = x.res[st.stage][st.cond], p = prompt(x, st.cond);
    fill();
    const res = await board.run({ prompt: p, path: r.path, model: MODEL[st.stage], label: CONDS.find(c => c[0] === st.cond)[1], mapId: x.id });
    if (id !== runId || res.status === 'aborted') return;
    const v = verdict(res, r.ok);
    $('#verdict').className = 'verdict ' + (r.ok ? 'ok' : 'bad'); $('#verdict').textContent = v;
    board.ui.result.textContent = v; board.ui.result.className = 'result ' + (r.ok ? 'ok' : 'bad');
  }
  $('#replay').onclick = run;
  let live = false;
  renderAll();

  /* one pinned board for hero and demo: scroll progress drives camera, overlays and when the demo runs */
  const scrolly = $('.scrolly'), hero = $('.herotext'), ui = $('.demoui'), pipe = $('.pipe'), meta = $('.pin .meta');
  const clamp = v => Math.min(1, Math.max(0, v));
  function layout() {
    const w = innerWidth, narrow = w < 960;
    board.shift = narrow ? [0, innerHeight * (w / innerHeight < 0.6 ? 0.21 : 0.16)] : [ui.offsetWidth / 2 + 16, 0];
    // hero: board to the right of the text column (desktop) or below it (phone)
    measureBand();
  }
  // the hero board fits the measured gap between the title block and the byline
  function measureBand() {
    const tb = $('.herotext .titleblock').getBoundingClientRect(), bl = $('.herotext .byline').getBoundingClientRect();
    if (Math.abs(scrollY) < 2) board.heroBand = { top: tb.bottom + 12, bottom: bl.top - 12 };
  }
  addEventListener('resize', layout); layout();
  if (document.fonts) document.fonts.ready.then(measureBand);
  function onScroll() {
    const pin = scrolly.firstElementChild; pin.scrollLeft = 0; pin.scrollTop = 0; // older browsers without overflow:clip
    const y = -scrolly.getBoundingClientRect().top, vh = innerHeight;
    const p = clamp(y / (vh * 1.3));           // hero -> full board
    board.p = p;
    const h = clamp(p / 0.45);                  // title leaves first
    hero.style.opacity = 1 - h; hero.style.transform = `translateY(${-h * 18}vh)`; hero.style.visibility = h >= 1 ? 'hidden' : '';
    const d = clamp((p - 0.6) / 0.4);           // then the demo panel slides in
    ui.style.opacity = d; ui.style.transform = innerWidth < 960 ? `translateY(${(1 - d) * 30}vh)` : `translateX(${(1 - d) * 12}vw)`;
    ui.style.visibility = d <= 0 ? 'hidden' : 'visible'; pipe.style.opacity = d;
    // on narrow screens the top row gives way to the step bar and the SLM block
    meta.style.opacity = innerWidth < 960 ? 1 - h : 1 - h * 0.6; meta.style.visibility = innerWidth < 960 && h >= 1 ? 'hidden' : '';
    if (p >= 0.98 && !live) { live = true; renderAll(); }
    if (p < 0.6 && live) { live = false; runId++; board.setMap(q()); fill(); }
  }
  addEventListener('scroll', () => requestAnimationFrame(onScroll), { passive: true }); onScroll();

  /* Table 4 bars: fine-tuned OOD avg SR */
  const ood = [['A', 78.8, 'abs'], ['R-num', 84.8, 'robot'], ['R-nl', 88.2, 'robot'], ['G-num', 83.9, 'goal'], ['G-nl', 86.1, 'goal']];
  $('#bars').innerHTML = ood.map(([k, v, c]) =>
    `<div class="bar"><span>${k}</span><div class="track"><div class="fill ${c}" style="--w:${v}%"></div></div><b>${v}%</b></div>`).join('');
})();
