/* Scroll-only story: every scene is reached by scrolling, nothing needs a click. */
(function () {
  const D = window.DATA, $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
  const CONDS = [['a', 'A', 'Absolute, numeric'], ['rnum', 'R-num', 'Robot, signed numeric'], ['rnl', 'R-nl', 'Robot, natural language'],
                 ['gnum', 'G-num', 'Goal, signed numeric'], ['gnl', 'G-nl', 'Goal, natural language']];
  const M1 = D.g1.find(q => q.id === 3342), M2 = D.g2.find(q => q.id === 2979);
  const ss = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
  const clamp = x => Math.min(1, Math.max(0, x));

  /* theme */
  const store = { get: k => { try { return localStorage.getItem(k); } catch (e) { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} } };
  let theme = document.documentElement.dataset.theme || 'light';
  let wh = null;
  const applyTheme = t => { theme = t; document.documentElement.dataset.theme = t; store.set('theme', t);
    $('#themeBtn').textContent = t === 'dark' ? 'Light mode' : 'Dark mode'; if (wh) wh.setTheme(t); };
  $('#themeBtn').onclick = () => applyTheme(theme === 'dark' ? 'light' : 'dark');
  applyTheme(theme);

  /* prompts, built with the conversion rules of Sect. 4 of the paper */
  const join = a => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
  const pt = ([r, c]) => `(${r},${c})`, sg = v => v > 0 ? '+' + v : String(v), spt = ([r, c]) => `(${sg(r)},${sg(c)})`;
  const cells = n => `${n} cell${n > 1 ? 's' : ''}`, sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
  const words = ([dr, dc], ref) => { const h = dc ? `${cells(Math.abs(dc))} to the ${dc > 0 ? 'right' : 'left'}` : '', v = dr ? `${cells(Math.abs(dr))} ${dr > 0 ? 'down' : 'up'}` : '';
    return [h, v].filter(Boolean).join(' and ') + (dr ? ' from the ' : ' of the ') + ref; };
  const W0 = 'You are in a 6 by 6 world. ';
  function prompt(q, k) {
    const s = q.start, g = q.goal, o = q.obs;
    if (k === 'a') return W0 + `There are obstacles that you have to avoid at: ${join(o.map(pt))}. Go from ${pt(s)} to ${pt(g)}`;
    if (k === 'rnum') return W0 + `All coordinates are relative to the robot. There are obstacles that you have to avoid at: ${join(o.map(x => spt(sub(x, s))))}. Go from (0,0) to ${spt(sub(g, s))}`;
    if (k === 'gnum') return W0 + `All coordinates are relative to the goal. There are obstacles that you have to avoid at: ${join(o.map(x => spt(sub(x, g))))}. Go from ${spt(sub(s, g))} to (0,0)`;
    const ref = k === 'rnl' ? 'robot' : 'goal', org = k === 'rnl' ? s : g;
    const head = k === 'rnl' ? `The goal is ${words(sub(g, s), 'robot')}. ` : `The robot is ${words(sub(s, g), 'goal')}. `;
    return W0 + head + 'There are obstacles that you have to avoid. ' + o.map((x, i) => `Obstacle ${i + 1} is ${words(sub(x, org), ref)}.`).join(' ') + ' Go from the robot to the goal.';
  }
  const esc = t => t.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

  /* scene definitions: weight = scroll length in screens */
  const RUN = (q, stage, cond) => ({ q, stage, cond, plan: planRun(q, q.res[stage][cond].path), ok: q.res[stage][cond].ok });
  const scenes = [
    { id: 'hero', w: 1.1, q: M1, shot: 'hero', loop: [RUN(M1, 'ft', 'rnl')] },
    { id: 'task', w: 1.2, q: M1, shot: 'grid' },
    { id: 'inputs', w: 1.8, q: M1, shot: 'grid' },
    { id: 'before', w: 2, q: M1, shot: 'grid', runs: [RUN(M1, 'fs', 'a')], stage: 'fs' },
    { id: 'after', w: 2, q: M1, shot: 'grid', runs: [RUN(M1, 'ft', 'a')], stage: 'ft' },
    { id: 'matters', w: 3, q: M2, shot: 'grid', runs: [RUN(M2, 'ft', 'a'), RUN(M2, 'ft', 'rnl')], stage: 'ft' },
    { id: 'results', w: 1.4, q: M2, shot: 'top', hold: RUN(M2, 'ft', 'rnl') }
  ];

  /* fill the panels with real data */
  $('#inputsList').innerHTML = CONDS.map(([k, l, f]) => `<li data-k="${k}"><b>${l}</b><span>${f}</span><code>${esc(prompt(M1, k).replace(W0, ''))}</code></li>`).join('');
  const dots = (q, stage) => CONDS.map(([k, l]) => `<span class="dot ${q.res[stage][k].ok ? 'ok' : 'bad'}">${l}</span>`).join('');
  $$('.panel[data-scene]').forEach(p => {
    const sc = scenes.find(s => s.id === p.dataset.scene); if (!sc || !sc.runs) return;
    p.querySelector('.dots').innerHTML = dots(sc.q, sc.stage);
    p.querySelector('.player').innerHTML = `<button type="button" class="pp" aria-label="Pause the robot">Pause</button>
      <button type="button" class="rp" aria-label="Replay from the start">Replay</button>
      <span class="ctr" aria-live="polite"></span><span class="prog" aria-hidden="true"><i></i></span>`;
    p.querySelector('.runs').innerHTML = sc.runs.map((r, i) => {
      const lab = CONDS.find(c => c[0] === r.cond);
      return `<div class="run" data-i="${i}"><p class="io"><b>Input ${lab[1]}</b> <span>${lab[2]}</span></p>
        <div class="prbox"><code class="pr">${esc(prompt(r.q, r.cond).replace(W0, ''))}</code></div>
        <p class="io">Qwen2.5-3B, ${r.stage === 'ft' ? 'QLoRA fine-tuned' : 'base, few-shot'} answers:</p>
        <div class="chips">${r.plan.moves.slice(0, Math.max(r.plan.steps + (r.plan.outcome === 'hit' ? 1 : 0), 1)).map(m => `<span>${m}</span>`).join('')}</div>
        <p class="verdict ${r.plan.outcome === 'goal' ? 'ok' : 'bad'}">${r.plan.outcome === 'goal' ? `Reaches the goal in ${r.plan.steps} moves` : `Hits a crate after ${r.plan.steps} move${r.plan.steps === 1 ? '' : 's'}`}</p></div>`;
    }).join('');
  });

  /* scroll -> scene */
  const story = $('.story'), panels = Object.fromEntries($$('.panel[data-scene]').map(p => [p.dataset.scene, p]));
  const total = scenes.reduce((a, s) => a + s.w, 0);
  story.style.height = (total + 1) * 100 + 'vh';
  let starts = []; scenes.reduce((a, s) => (starts.push(a), a + s.w), 0);

  function rects() {
    const w = innerWidth, h = innerHeight, narrow = w < 900 || w / h < 0.9;
    // layout positions (offsetTop) ignore the scroll-driven slide of the hero text, so the band is right at any scroll position
    const tbEl = $('.herotext .titleblock'), blEl = $('.herotext .byline');
    const heroR = narrow ? { l: w * 0.1, r: w * 0.9, t: tbEl.offsetTop + tbEl.offsetHeight + 14, b: blEl.offsetTop - 14 }
                         : { l: w * 0.6, r: w * 0.97, t: h * 0.18, b: h * 0.7 }; // the robot holds the right half, the type the left
    const panel = $('.panels').getBoundingClientRect();
    const sideR = narrow ? { l: 12, r: w - 12, t: 64, b: h * 0.42 - 10 } : { l: panel.right + 40, r: w - 28, t: 84, b: h - 48 };
    return { heroR, sideR, narrow };
  }
  let R = null;
  const refit = () => { R = rects(); }; addEventListener('resize', refit); if (document.fonts) document.fonts.ready.then(refit);

  /* playback: the robot walks on its own; scrolling only moves between scenes */
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const T_PRE = 700, T_STEP = 560, T_POST = 1900;
  const runDur = r => (r.plan.steps + (r.plan.outcome === 'hit' || r.plan.outcome === 'exit' ? 0.42 : 0)) * T_STEP;
  const player = { scene: null, t0: 0, paused: false, at: 0 };
  const now = () => performance.now();
  const elapsed = () => player.paused ? player.at : now() - player.t0;
  function enter(sc) { player.scene = sc.id; player.t0 = now(); player.paused = reduced; player.at = reduced ? Infinity : 0; }
  function timeline(runs, e) {
    const slots = runs.map(r => T_PRE + runDur(r) + T_POST), tot = slots.reduce((a, b) => a + b, 0);
    if (!isFinite(e)) return { k: runs.length - 1, ru: 1, pos: 1 };
    let t = e % tot, k = 0; while (k < runs.length - 1 && t > slots[k]) { t -= slots[k]; k++; }
    return { k, ru: clamp((t - T_PRE) / runDur(runs[k])), pos: (e % tot) / tot };
  }
  $('.panels').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.classList.contains('pp')) {
      if (player.paused) { player.t0 = now() - (isFinite(player.at) ? player.at : 0); player.paused = false; }
      else { player.at = elapsed(); player.paused = true; }
    } else if (b.classList.contains('rp')) { player.t0 = now(); player.paused = false; player.at = 0; }
  });

  function frame() {
    if (!wh || !wh.W || !R) return;
    const vh = innerHeight, y = Math.max(0, -story.getBoundingClientRect().top) / vh;
    let i = scenes.length - 1; for (let k = 0; k < scenes.length; k++) if (y < starts[k] + scenes[k].w) { i = k; break; }
    const sc = scenes[i], u = clamp((y - starts[i]) / sc.w);
    wh.setMap(sc.q);
    if (player.scene !== sc.id) enter(sc);

    // camera: each scene has its own framing; the first quarter of a scene glides in from the previous one
    const shot = s => s.shot === 'hero' ? wh.shotHero(R.heroR) : wh.shotGrid(s.shot, R.sideR, s.shot === 'top' ? new THREE.Vector3(0.05, 1, 0.42) : new THREE.Vector3(0.28, 0.82, 0.78));
    const cur = shot(sc), prev = i > 0 ? shot(scenes[i - 1]) : cur;
    wh.applyShot(prev, cur, ss(0, 0.3, u));

    // robot: plays by itself on a loop while the scene is on screen
    const runs = sc.runs || sc.loop;
    if (runs) { const tl = timeline(runs, elapsed()); wh.setRun(runs[tl.k].plan, tl.ru); if (sc.runs) scRunUI(sc, tl); }
    else if (sc.hold) wh.setRun(sc.hold.plan, 1);
    else wh.setRun(null, 0);
    wh.follow = sc.shot === 'hero';
    // the hero is lit at night; the lights come up as the story begins
    wh.night = 1 - ss(0.55, 1.35, y);
    document.body.classList.toggle('at-hero', y < 0.9);
    if (sc.id === 'hero') heroLive(timeline(sc.loop, elapsed()), elapsed());

    // panels follow the scroll: in, hold, out
    for (const s of scenes) { const p = panels[s.id]; if (!p) continue;
      const k = scenes.indexOf(s), lu = k === i ? u : k < i ? 1.2 : -0.2;
      const a = (k === 0 ? 1 : ss(0, 0.12, lu)) * (k === scenes.length - 1 ? 1 : 1 - ss(0.88, 1, lu));
      p.style.opacity = a; p.style.transform = `translateY(${(1 - a) * (lu < 0.5 ? 28 : -28)}px)`; p.style.visibility = a < 0.01 ? 'hidden' : 'visible'; }
    $('.herotext').style.pointerEvents = i === 0 ? '' : 'none';
    for (const s of scenes) if (panels[s.id]) panels[s.id].classList.toggle('on', s === sc);
    if (sc.id === 'inputs') { const e = elapsed(); $$('#inputsList li').forEach((li, k) => li.classList.toggle('on', e > 250 + k * 550)); }
  }
  /* hero strip: the prompt types itself, then the model's moves light up as the robot walks them */
  const heroRun = scenes[0].loop[0], heroText = prompt(heroRun.q, 'rnl').replace(W0, '').split('. ')[0] + '. …';
  $('.live .moves').innerHTML = heroRun.plan.moves.slice(0, heroRun.plan.steps).map(m => `<span>${m}</span>`).join('');
  function heroLive(tl, e) {
    const slot = T_PRE + runDur(heroRun) + T_POST, t = isFinite(e) ? e % slot : slot;
    const n = Math.round(heroText.length * clamp(t / 900));
    const el = $('.live .typed'); if (el.textContent.length !== n) el.textContent = heroText.slice(0, n);
    $$('.live .moves span').forEach((c, j) => c.classList.toggle('done', tl.ru * heroRun.plan.steps > j + 0.5));
  }

  function scRunUI(sc, tl) {
    const { k, ru } = tl, p = panels[sc.id]; p.querySelectorAll('.run').forEach((el, j) => el.classList.toggle('on', j === k));
    const pp = p.querySelector('.pp'), lab = player.paused ? 'Play' : 'Pause';
    if (pp.textContent !== lab) { pp.textContent = lab; pp.setAttribute('aria-label', player.paused ? 'Play the robot' : 'Pause the robot'); }
    const ctr = `Run ${k + 1} of ${sc.runs.length}: input ${CONDS.find(c => c[0] === sc.runs[k].cond)[1]}`;
    const c = p.querySelector('.ctr'); if (c.textContent !== ctr) c.textContent = ctr;
    p.querySelector('.prog i').style.transform = `scaleX(${tl.pos})`;
    const run = p.querySelectorAll('.run')[k], plan = sc.runs[k].plan, total = plan.steps + (plan.outcome === 'hit' ? 0.42 : 0);
    run.querySelectorAll('.chips span').forEach((c, j) => { c.classList.toggle('done', ru * total > j + 0.5); c.classList.toggle('bad', plan.outcome === 'hit' && j === plan.steps && ru > 0.97); });
    run.querySelector('.verdict').classList.toggle('show', ru > 0.97);
  }

  wh = new Warehouse($("#stage"), theme);
  wh.onFrame = frame; refit();
  addEventListener('scroll', () => { /* frame() runs every animation frame */ }, { passive: true });

  /* results: mean OOD success rate after fine-tuning (Table 2 of the paper) */
  const bars = [['A', 82.8], ['R-num', 89.2], ['R-nl', 92.9], ['G-num', 88.1], ['G-nl', 90.6]];
  $('#bars').innerHTML = bars.map(([k, v]) => `<div class="bar"><span>${k}</span><div class="track"><div class="fill ${k === 'A' ? 'abs' : k === 'R-nl' ? 'best' : ''}" style="--w:${(v - 60) / 40 * 100}%"></div></div><b>${v}%</b></div>`).join('');
})();
