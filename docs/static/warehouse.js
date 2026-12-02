/* Warehouse scene: a 6x6 floor grid, crates and pallets as obstacles, racks around it, and a Unitree Go2
   assembled from its URDF. Everything is driven by scroll: the story sets a map, a run and a progress value.
   Needs THREE r128 + GLTFLoader. 1 unit = 1 metre = one grid cell. */
(function () {
  const N = 6;
  const MOVES = { up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1] };
  const cell = (r, c) => new THREE.Vector3(c - (N - 1) / 2, 0, r - (N - 1) / 2);
  const ss = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
  const THEMES = {
    light: { bg: 0xe9e8e4, floor: 0xc9c6bf, grid: '#f4f2ec', tape: '#e0b21e', crate: 0xc08f58, crate2: 0xa97a45, tapeOn: 0xd9c08a,
             pallet: 0x9a7650, upright: 0x2c5aa0, beam: 0xe2761b, goal: '#1f9d55', path: 0x1f6bff, bad: 0xd4372c,
             exposure: 0.82, key: 1.7, hemi: 0.45, fill: 0.35, body: 0x23272c },
    dark:  { bg: 0x0c0d0f, floor: 0x2b2b2d, grid: '#5b5a57', tape: '#a8861a', crate: 0x7d5c38, crate2: 0x6a4d2e, tapeOn: 0x8d7b58,
             pallet: 0x5e4831, upright: 0x23426f, beam: 0x9c5418, goal: '#2fae63', path: 0x5b8cff, bad: 0xe0554a,
             exposure: 0.85, key: 1.5, hemi: 0.3, fill: 0.25, body: 0xb3b7bd }
  };

  /* ---------- planning a run from a model output ---------- */
  function planRun(q, path) {
    const obs = new Set(q.obs.map(o => o + ''));
    const moves = path.trim().split(/\s+/).filter(m => MOVES[m]);
    const pts = [q.start.slice()]; let [r, c] = q.start, outcome = 'short', hit = null, dir = null;
    for (const m of moves) {
      const [dr, dc] = MOVES[m], nr = r + dr, nc = c + dc;
      if (nr < 0 || nc < 0 || nr >= N || nc >= N) { outcome = 'exit'; dir = [dr, dc]; break; }
      if (obs.has(nr + ',' + nc)) { outcome = 'hit'; hit = [nr, nc]; dir = [dr, dc]; break; }
      r = nr; c = nc; pts.push([r, c]);
    }
    if (outcome === 'short' && r === q.goal[0] && c === q.goal[1]) outcome = 'goal';
    return { pts, outcome, hit, dir, steps: pts.length - 1, moves };
  }

  /* ---------- Unitree Go2 from its URDF ---------- */
  const go2Ready = (async () => {
    if (!THREE.GLTFLoader) return null;
    const names = ['base', 'hip', 'thigh', 'thigh_mirror', 'calf', 'calf_mirror', 'foot'];
    const loader = new THREE.GLTFLoader(), meshes = {};
    await Promise.all(names.map(n => new Promise(res => loader.load(`static/models/go2/${n}.glb`, g => { meshes[n] = g.scene; res(); }, undefined, () => res()))));
    const spec = await fetch('static/models/go2/go2.json').then(r => r.json()).catch(() => null);
    return spec && meshes.base ? { meshes, spec } : null;
  })();

  function buildGo2(src) {
    const { meshes, spec } = src, links = {}, pivots = {}, bodyMats = [];
    const link = name => links[name] || (links[name] = new THREE.Group());
    for (const [name, v] of Object.entries(spec.links)) {
      const m = meshes[v.mesh]; if (!m) continue;
      const vis = m.clone(true); vis.position.set(...v.xyz); vis.rotation.set(v.rpy[0], v.rpy[1], v.rpy[2], 'ZYX');
      vis.traverse(o => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; const light = o.material.color.r + o.material.color.g + o.material.color.b > 1.5;
        o.material = o.material.clone(); o.material.roughness = 0.45; o.material.metalness = 0.1; o.material.envMapIntensity = 0.45; o.material.side = THREE.DoubleSide; o.material.flatShading = false; if (light) bodyMats.push(o.material); } });
      link(name).add(vis);
    }
    for (const j of spec.joints) {
      const frame = new THREE.Group(); frame.position.set(...j.xyz); frame.rotation.set(j.rpy[0], j.rpy[1], j.rpy[2], 'ZYX');
      const pivot = new THREE.Group(); frame.add(pivot); pivot.add(link(j.child)); link(j.parent).add(frame);
      if (j.type === 'revolute') pivots[j.name] = { pivot, axis: new THREE.Vector3(...j.axis).normalize() };
    }
    const upright = new THREE.Group(); upright.rotation.x = -Math.PI / 2; upright.add(link('base')); // URDF z-up -> three y-up
    const root = new THREE.Group(); root.add(upright); root.scale.setScalar(1.3); // a little larger than life so it reads at grid scale
    const set = (n, a) => { const p = pivots[n]; if (p) p.pivot.quaternion.setFromAxisAngle(p.axis, a); };
    return { root, upright, set, bodyMats };
  }

  class Warehouse {
    constructor(canvas, theme) {
      this.canvas = canvas; this.theme = theme; this.visible = true; this.fits = {};
      const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
      r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.outputEncoding = THREE.sRGBEncoding;
      r.toneMapping = THREE.ACESFilmicToneMapping; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
      this.scene = new THREE.Scene(); this.camera = new THREE.PerspectiveCamera(32, 1, 0.1, 120);
      this.mats = {}; ['floor', 'crate', 'crate2', 'tapeOn', 'pallet', 'upright', 'beam'].forEach(k => this.mats[k] = new THREE.MeshStandardMaterial({ roughness: 0.8 }));
      this.mats.path = new THREE.MeshBasicMaterial({ toneMapped: false });
      this.buildEnv(); this.buildLights(); this.buildFloor(); this.buildRacks();
      this.obsGroup = new THREE.Group(); this.trail = new THREE.Group(); this.scene.add(this.obsGroup, this.trail);
      this.robot = new THREE.Group(); this.scene.add(this.robot);
      go2Ready.then(src => { if (!src) return this.fallbackRobot(); this.go2 = buildGo2(src); this.go2.bodyMats.forEach(m => m.color.setHex(THEMES[this.theme].body)); this.robot.add(this.go2.root); this.pose(0, false); this.groundRobot(); });
      this.setTheme(theme);
      new ResizeObserver(() => this.resize()).observe(canvas); this.resize();
      new IntersectionObserver(e => { this.visible = e[0].isIntersecting; }).observe(canvas);
      const loop = t => { requestAnimationFrame(loop); if (this.visible) this.render(t / 1000); };
      requestAnimationFrame(loop);
    }

    buildEnv() {
      const pm = new THREE.PMREMGenerator(this.renderer), env = new THREE.Scene();
      env.add(new THREE.Mesh(new THREE.BoxGeometry(40, 20, 40), new THREE.MeshBasicMaterial({ color: 0x4a4a4a, side: THREE.BackSide })));
      for (let i = -2; i <= 2; i++) { const l = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 14), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }));
        l.position.set(i * 6, 9.5, 0); l.rotation.x = Math.PI / 2; env.add(l); } // rows of ceiling lights
      this.scene.environment = pm.fromScene(env, 0.04).texture;
    }
    buildLights() {
      this.hemi = new THREE.HemisphereLight(0xffffff, 0x3a3630, 0.6); this.scene.add(this.hemi);
      const k = this.key = new THREE.DirectionalLight(0xfff6ea, 2.2); k.position.set(-5, 12, 6); k.castShadow = true;
      k.shadow.mapSize.set(2048, 2048); k.shadow.bias = -0.0004; k.shadow.radius = 4;
      Object.assign(k.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 40 }); this.scene.add(k);
      this.fill = new THREE.DirectionalLight(0xdfe8ff, 0.5); this.fill.position.set(7, 5, -4); this.scene.add(this.fill);
      const sp = this.spot = new THREE.SpotLight(0xffc77a, 0, 14, 0.36, 0.75, 1.4); sp.castShadow = true;
      sp.shadow.mapSize.set(1024, 1024); sp.shadow.bias = -0.0004; this.scene.add(sp, sp.target);
      const beamGeo = new THREE.CylinderGeometry(0.06, 1.25, 4.4, 40, 1, true); beamGeo.translate(0, -2.2, 0);
      this.beam = new THREE.Mesh(beamGeo, new THREE.MeshBasicMaterial({ color: 0xffb860, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }));
      this.scene.add(this.beam);
      const c = document.createElement('canvas'); c.width = c.height = 256; const g = c.getContext('2d');
      const rg = g.createRadialGradient(128, 128, 0, 128, 128, 128); rg.addColorStop(0, 'rgba(255,190,110,0.55)'); rg.addColorStop(1, 'rgba(255,190,110,0)');
      g.fillStyle = rg; g.fillRect(0, 0, 256, 256);
      this.pool = new THREE.Mesh(new THREE.PlaneGeometry(2.8, 2.8), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false }));
      this.pool.rotation.x = -Math.PI / 2; this.pool.position.y = 0.011; this.scene.add(this.pool);
      this.night = 0; this.nightBg = new THREE.Color(0x07080b);
    }
    /* blend between the theme's daylight and the hero's night scene (n = 1 is full night) */
    applyNight() {
      const T = THEMES[this.theme], n = this.night, d = 1 - n;
      // dim reflected studio light with the night so the spotlight carries the scene
      if (n !== this._lastN) { this._lastN = n; const seen = new Set();
        this.scene.traverse(o => { const m = o.material; if (!m || seen.has(m) || m.envMapIntensity === undefined) return; seen.add(m);
          if (m.userData.env0 === undefined) m.userData.env0 = m.envMapIntensity; m.envMapIntensity = m.userData.env0 * (1 - 0.92 * n); }); }
      this.renderer.toneMappingExposure = T.exposure * d + 0.9 * n;
      this.key.intensity = T.key * d + 0.05 * n; this.hemi.intensity = T.hemi * d + 0.035 * n; this.fill.intensity = T.fill * d + 0.22 * n;
      this.spot.intensity = 16 * n; this.beam.material.opacity = 0.06 * n; this.pool.material.opacity = n;
      this.beam.visible = this.pool.visible = n > 0.01;
      const r = this.robot.position;
      this.spot.position.set(r.x + 0.4, 4.4, r.z + 0.3); this.spot.target.position.set(r.x, 0, r.z); this.spot.target.updateMatrixWorld();
      this.beam.position.copy(this.spot.position);
      this.pool.position.x = r.x; this.pool.position.z = r.z;
      if (this.scene.fog) this.scene.fog.color.copy(this._dayBg).lerp(this.nightBg, n);
      this.renderer.setClearColor(this.nightBg, n);
    }
    buildFloor() {
      const f = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), this.mats.floor); f.rotation.x = -Math.PI / 2; f.receiveShadow = true; this.scene.add(f);
      this.gridCanvas = document.createElement('canvas'); this.gridCanvas.width = this.gridCanvas.height = 1024;
      this.gridTex = new THREE.CanvasTexture(this.gridCanvas); this.gridTex.encoding = THREE.sRGBEncoding; this.gridTex.anisotropy = 8;
      const g = new THREE.Mesh(new THREE.PlaneGeometry(N + 0.6, N + 0.6), new THREE.MeshStandardMaterial({ map: this.gridTex, transparent: true, roughness: 0.9 }));
      g.rotation.x = -Math.PI / 2; g.position.y = 0.004; g.receiveShadow = true; this.scene.add(g);
      this.goalCanvas = document.createElement('canvas'); this.goalCanvas.width = this.goalCanvas.height = 256;
      this.goalTex = new THREE.CanvasTexture(this.goalCanvas); this.goalTex.encoding = THREE.sRGBEncoding;
      this.goal = new THREE.Mesh(new THREE.PlaneGeometry(0.92, 0.92), new THREE.MeshBasicMaterial({ map: this.goalTex, transparent: true, toneMapped: false }));
      this.goal.rotation.x = -Math.PI / 2; this.goal.position.y = 0.008; this.scene.add(this.goal);
    }
    drawFloorArt() {
      const T = THEMES[this.theme];
      const x = this.gridCanvas.getContext('2d'), S = 1024, pad = S * 0.3 / (N + 0.6), u = (S - 2 * pad) / N;
      x.clearRect(0, 0, S, S);
      x.strokeStyle = T.grid; x.lineWidth = 3; x.globalAlpha = 0.85;
      for (let i = 1; i < N; i++) { x.beginPath(); x.moveTo(pad + i * u, pad); x.lineTo(pad + i * u, S - pad); x.stroke(); x.beginPath(); x.moveTo(pad, pad + i * u); x.lineTo(S - pad, pad + i * u); x.stroke(); }
      x.globalAlpha = 1; x.strokeStyle = T.tape; x.lineWidth = 14; x.strokeRect(pad - 7, pad - 7, S - 2 * pad + 14, S - 2 * pad + 14); // yellow safety tape
      x.fillStyle = T.grid; x.font = '700 26px Archivo, Arial, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle';
      for (let i = 0; i < N; i++) { x.fillText(i, pad + (i + 0.5) * u, pad * 0.45); x.fillText(i, pad * 0.45, pad + (i + 0.5) * u); }
      this.gridTex.needsUpdate = true;
      const g = this.goalCanvas.getContext('2d'); g.clearRect(0, 0, 256, 256);
      g.strokeStyle = T.goal; g.lineWidth = 16; g.setLineDash([26, 14]); g.strokeRect(14, 14, 228, 228); g.setLineDash([]);
      g.fillStyle = T.goal; g.font = '900 56px Archivo, Arial Black, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('GOAL', 128, 132);
      this.goalTex.needsUpdate = true;
    }
    buildRacks() {
      // pallet racks around the grid sell the warehouse; they sit outside the 6x6 area and never block the view
      this.racks = new THREE.Group(); this.scene.add(this.racks);
      const rack = (len) => {
        const g = new THREE.Group(), up = new THREE.BoxGeometry(0.08, 2.6, 0.08), beam = new THREE.BoxGeometry(len, 0.1, 0.06);
        for (const x of [-len / 2, len / 2]) for (const z of [-0.45, 0.45]) { const m = new THREE.Mesh(up, this.mats.upright); m.position.set(x, 1.3, z); m.castShadow = true; g.add(m); }
        for (const y of [0.15, 1.05, 1.95]) for (const z of [-0.45, 0.45]) { const b = new THREE.Mesh(beam, this.mats.beam); b.position.set(0, y, z); b.castShadow = true; g.add(b); }
        for (const y of [0.2, 1.1, 2.0]) for (let i = 0; i < Math.floor(len / 0.9); i++) {
          if ((i * 7 + y * 10) % 3 > 1.6) continue;
          const s = 0.55 + ((i * 13 + y * 7) % 4) * 0.07, b = new THREE.Mesh(new THREE.BoxGeometry(s, s * 0.8, s), i % 2 ? this.mats.crate : this.mats.crate2);
          b.position.set(-len / 2 + 0.5 + i * 0.9, y + s * 0.4 + 0.05, 0); b.castShadow = b.receiveShadow = true; g.add(b);
        }
        return g;
      };
      [[0, -5.2, 0], [-5.4, 0, Math.PI / 2], [5.4, 0, Math.PI / 2]].forEach(([x, z, ry]) => { const k = rack(9); k.position.set(x, 0, z); k.rotation.y = ry; this.racks.add(k); });
    }

    /* obstacles: crates, stacked crates and loaded pallets, picked per cell so a map always looks the same */
    makeObstacle(r, c) {
      const g = new THREE.Group(), kind = (r * 5 + c * 3) % 3;
      const box = (s, h, y, m) => { const b = new THREE.Mesh(new THREE.BoxGeometry(s, h, s), m); b.position.y = y + h / 2; b.castShadow = b.receiveShadow = true; g.add(b);
        const t = new THREE.Mesh(new THREE.BoxGeometry(s + 0.004, 0.012, 0.12), this.mats.tapeOn); t.position.y = y + h + 0.002; g.add(t); return b; };
      if (kind === 0) box(0.82, 0.7, 0, this.mats.crate);
      else if (kind === 1) { box(0.8, 0.5, 0, this.mats.crate2); box(0.62, 0.42, 0.5, this.mats.crate).rotation.y = 0.2; }
      else { const p = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.13, 0.9), this.mats.pallet); p.position.y = 0.065; p.castShadow = p.receiveShadow = true; g.add(p);
        box(0.4, 0.36, 0.13, this.mats.crate).position.set(-0.2, 0.31, -0.2); box(0.4, 0.36, 0.13, this.mats.crate2).position.set(0.2, 0.31, 0.15); box(0.4, 0.3, 0.49, this.mats.crate).position.set(0, 0.64, 0); }
      g.position.copy(cell(r, c)); return g;
    }

    setTheme(name) {
      this.theme = name; const T = THEMES[name];
      ['floor', 'crate', 'crate2', 'tapeOn', 'pallet', 'upright', 'beam'].forEach(k => this.mats[k].color.setHex(T[k]));
      this.mats.path.color.setHex(T.path);
      this.renderer.toneMappingExposure = T.exposure; this.key.intensity = T.key; this.hemi.intensity = T.hemi; this.fill.intensity = T.fill;
      this.scene.fog = new THREE.Fog(T.bg, 45, 110); // far enough for the pulled-back phone camera
      this._dayBg = new THREE.Color(T.bg);
      if (this.go2) this.go2.bodyMats.forEach(m => m.color.setHex(T.body));
      this.drawFloorArt(); if (document.fonts) document.fonts.ready.then(() => this.drawFloorArt());
    }

    setMap(q) {
      if (this.q === q) return; this.q = q; this.obsGroup.clear(); this.obsByCell = {};
      for (const [r, c] of q.obs) { const o = this.makeObstacle(r, c); o.userData.base = o.position.clone(); o.scale.setScalar(0.001); o.userData.born = performance.now() + (r + c) * 40; this.obsGroup.add(o); this.obsByCell[r + ',' + c] = o; }
      this.goal.position.x = cell(...q.goal).x; this.goal.position.z = cell(...q.goal).z;
      this.runKey = null;
    }

    /* place the robot along a planned run at progress u in [0,1] */
    setRun(plan, u) {
      const key = plan ? plan.pts.join('|') + plan.outcome : 'idle';
      if (key !== this.runKey) { this.runKey = key; this.trail.clear(); this.arrows = []; this.bumped = null;
        if (plan) plan.pts.slice(0, -1).forEach((p, i) => { const n = plan.pts[i + 1]; this.arrows.push(this.arrow(p, [n[0] - p[0], n[1] - p[1]])); });
        if (plan && plan.outcome === 'hit') this.arrows.push(this.arrow(plan.pts[plan.pts.length - 1], plan.dir));
        this.arrows.forEach(a => this.trail.add(a)); }
      this.obsGroup.children.forEach(o => { o.position.copy(o.userData.base); o.rotation.set(0, 0, 0); });
      if (!plan) { this.placeRobot(cell(...this.q.start), 0, 0, false); this.arrows && this.arrows.forEach(a => { a.visible = false; }); this.status = null; return; }
      const steps = plan.steps, extra = plan.outcome === 'hit' || plan.outcome === 'exit' ? 0.42 : 0, total = steps + extra, d = u * total;
      const i = Math.min(steps, Math.floor(d)), f = d - i;
      let p, heading;
      if (i < steps) { const a = cell(...plan.pts[i]), b = cell(...plan.pts[i + 1]); p = a.lerp(b, f); heading = [plan.pts[i + 1][0] - plan.pts[i][0], plan.pts[i + 1][1] - plan.pts[i][1]]; }
      else { const a = cell(...plan.pts[steps]); heading = plan.dir || (steps ? [plan.pts[steps][0] - plan.pts[steps - 1][0], plan.pts[steps][1] - plan.pts[steps - 1][1]] : [0, 1]);
        p = a.clone().add(new THREE.Vector3(heading[1], 0, heading[0]).multiplyScalar(Math.min(f, extra))); }
      // turn smoothly: blend toward the next heading over the last quarter of each cell
      let yaw = Math.atan2(-heading[0], heading[1]);
      if (i < steps - 1 && f > 0.75) { const nx = [plan.pts[i + 2][0] - plan.pts[i + 1][0], plan.pts[i + 2][1] - plan.pts[i + 1][1]];
        const y2 = Math.atan2(-nx[0], nx[1]); let dy = y2 - yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); yaw += dy * ss(0.75, 1, f); }
      const walking = u > 0.001 && (i < steps || f < extra);
      const impact = plan.outcome === 'hit' ? ss(extra * 0.75, extra, i >= steps ? f : 0) : 0;
      if (impact > 0) { const o = this.obsByCell[plan.hit + '']; if (o) { const dv = new THREE.Vector3(plan.dir[1], 0, plan.dir[0]);
        o.position.addScaledVector(dv, 0.09 * impact); o.rotation.set(dv.z * 0.12 * impact, 0, -dv.x * 0.12 * impact); } }
      this.placeRobot(p, yaw, d, walking, impact);
      this.arrows.forEach((a, k) => { a.visible = d > k + 0.05; a.material = k >= steps ? this.badMat() : this.mats.path; });
      this.status = i >= steps ? (plan.outcome === 'goal' && u > 0.98 ? 'goal' : impact > 0.5 ? 'hit' : null) : null;
    }
    badMat() { if (!this._bad) this._bad = new THREE.MeshBasicMaterial({ toneMapped: false }); this._bad.color.setHex(THEMES[this.theme].bad); return this._bad; }
    arrow(p, [dr, dc]) {
      if (!this.arrowGeo) { const a = new THREE.Shape(); a.moveTo(-0.28, -0.05); a.lineTo(0.06, -0.05); a.lineTo(0.06, -0.14); a.lineTo(0.3, 0); a.lineTo(0.06, 0.14); a.lineTo(0.06, 0.05); a.lineTo(-0.28, 0.05); a.closePath();
        this.arrowGeo = new THREE.ExtrudeGeometry(a, { depth: 0.02, bevelEnabled: false }); this.arrowGeo.rotateX(-Math.PI / 2); }
      const m = new THREE.Mesh(this.arrowGeo, this.mats.path); m.position.copy(cell(...p)).setY(0.012); m.rotation.y = Math.atan2(-dr, dc);
      m.position.x += dc * 0.5; m.position.z += dr * 0.5; return m; // sits on the border between the two cells
    }

    placeRobot(p, yaw, dist, walking, impact = 0) {
      this.robot.position.set(p.x, 0, p.z); this.robot.rotation.set(0, yaw, 0);
      this.pose(dist, walking, impact);
    }
    pose(dist, walking, impact = 0) {
      if (!this.go2) return; const s = this.go2.set, ph = dist / 0.6 * Math.PI * 2; // stride 0.6 m per gait cycle so feet do not slide
      [['FL', 0], ['RR', 0], ['FR', Math.PI], ['RL', Math.PI]].forEach(([leg, o]) => {
        const q = ph + o, lift = walking ? Math.max(0, Math.sin(q)) : 0;
        s(leg + '_hip_joint', 0);
        s(leg + '_thigh_joint', 0.82 + (walking ? 0.28 * Math.cos(q) : 0) + impact * (leg[0] === 'F' ? -0.25 : 0.1));
        s(leg + '_calf_joint', -1.55 - 0.5 * lift);
      });
      this.go2.upright.rotation.y = impact * 0.12; // the body pitches back a little on impact
    }
    groundRobot() { // put the feet on the floor in the standing pose
      this.pose(0, false); this.robot.updateMatrixWorld(true);
      const b = new THREE.Box3().setFromObject(this.go2.root); this.go2.root.position.y = -b.min.y;
      this.robotSize = b.getSize(new THREE.Vector3());
    }
    fallbackRobot() { const m = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.3, 0.3), new THREE.MeshStandardMaterial({ color: 0xdddddd })); m.position.y = 0.35; m.castShadow = true; this.robot.add(m); }

    /* camera that keeps a set of points inside a screen rectangle (px); converges over a few frames */
    fitCam(id, dir, target, points, rect) {
      const st = this.fits[id] || (this.fits[id] = { dist: 14, ox: 0, oy: 0 }), cam = this.camera, w = this.W, h = this.H;
      cam.position.copy(target).addScaledVector(dir, st.dist); cam.lookAt(target);
      cam.setViewOffset(w, h, st.ox, st.oy, w, h); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
      let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      for (const v0 of points) { const v = v0.clone().project(cam), px = (v.x + 1) / 2 * w, py = (1 - v.y) / 2 * h;
        x0 = Math.min(x0, px); x1 = Math.max(x1, px); y0 = Math.min(y0, py); y1 = Math.max(y1, py); }
      const s = Math.min((rect.r - rect.l) / (x1 - x0), (rect.b - rect.t) / (y1 - y0));
      if (isFinite(s) && Math.abs(1 - s) > 0.005) st.dist = Math.min(60, Math.max(1.2, st.dist * Math.pow(1 / s, 0.5)));
      st.ox += ((x0 + x1) / 2 - (rect.l + rect.r) / 2) * 0.5; st.oy += ((y0 + y1) / 2 - (rect.t + rect.b) / 2) * 0.5;
      return { pos: cam.position.clone(), target: target.clone(), ox: st.ox, oy: st.oy };
    }
    shotHero(rect) {
      // seen from the open side of the start cell (outside the grid), so no crate stands between camera and robot
      // high three-quarter view down onto the robot and its neighbouring cells: nothing stands between camera and robot
      // follows the robot while it walks in the hero
      const p = this.follow ? this.robot.position.clone() : cell(...this.q.start), t = p.clone().setY(0.2);
      const pts = [-0.7, 0.7].flatMap(x => [-0.6, 0.6].flatMap(z => [0, 0.62].map(y => new THREE.Vector3(p.x + x, y, p.z + z))));
      return this.fitCam('hero', new THREE.Vector3(0.95, 0.5, 0.75).normalize(), t, pts, rect);
    }
    shotGrid(id, rect, dir) {
      const pts = [-3.3, 3.3].flatMap(x => [-3.3, 3.3].flatMap(z => [0, 0.9].map(y => new THREE.Vector3(x, y, z))));
      return this.fitCam(id, dir.clone().normalize(), new THREE.Vector3(0, 0.2, 0), pts, rect);
    }
    applyShot(a, b, t) {
      const cam = this.camera, e = ss(0, 1, t);
      cam.position.lerpVectors(a.pos, b.pos, e); cam.lookAt(new THREE.Vector3().lerpVectors(a.target, b.target, e));
      cam.setViewOffset(this.W, this.H, a.ox + (b.ox - a.ox) * e, a.oy + (b.oy - a.oy) * e, this.W, this.H); cam.updateProjectionMatrix();
    }

    resize() {
      const w = this.canvas.clientWidth, h = this.canvas.clientHeight; if (!w || !h) return;
      this.W = w; this.H = h; this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    }
    render(t) {
      const now = performance.now();
      this.obsGroup.children.forEach(o => { const k = Math.min(1, Math.max(0, (now - o.userData.born) / 380)); o.scale.setScalar(0.001 + 0.999 * (1 - Math.pow(1 - k, 3))); });
      if (this.onFrame) this.onFrame(t);
      this.applyNight();
      this.renderer.render(this.scene, this.camera);
    }
  }
  window.Warehouse = Warehouse; window.planRun = planRun;
})();
