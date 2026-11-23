/* 3D stage. King = robot (glTF model), spike traps = obstacles, block = the SLM.
   One run plays the whole pipeline: read the map -> write the prompt -> SLM -> output tokens -> execute. Needs THREE r128 + GLTFLoader. */
(function () {
  const MOVES = { up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1] };
  const N = 6, FLOOR = 16;
  const THEMES = {
    light: { bg: 0xe7e6e2, tl: 0xf6f5f1, td: 0x0f0f0f, ol: 0xe3e2dd, od: 0x161616, spike: 0x2b2b2b, plate: 0x3a3936,
             goal: 0xea7a12, trail: 0x1f6bff, bad: 0xd4372c, block: 0x141414, ink: '#f1f0ec', king: 'King_B',
             exposure: 1.15, spot: 2.1, rim: 0.8, kick: 0.45, hemi: 0.35, paper: '#f6f4ee', label: '#b9b7b1', kingCol: 0x141414 },
    dark:  { bg: 0x0b0b0b, tl: 0x6b6862, td: 0x121212, ol: 0x4a4945, od: 0x1d1c1b, spike: 0x7d7a73, plate: 0x2c2b29,
             goal: 0xd98a3a, trail: 0x5b8cff, bad: 0xe0554a, block: 0x262524, ink: '#ddd9cf', king: 'King_W',
             exposure: 0.82, spot: 1.35, rim: 0.45, kick: 0.25, hemi: 0.18, paper: '#bfbab0', label: '#7d7a73', kingCol: 0xa8a296 }
  };
  const pos = (r, c) => new THREE.Vector3(c - (N - 1) / 2, 0, r - (N - 1) / 2);
  const ease = t => t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

  let kingModels = null;
  const kingReady = new Promise(res => {
    if (!THREE.GLTFLoader) return res(null);
    new THREE.GLTFLoader().load('static/models/king.gltf', g => { kingModels = g.scene; res(g.scene); }, undefined, () => res(null));
  });

  class Board {
    constructor(stage, opts = {}) {
      this.stage = stage; this.canvas = stage.querySelector('canvas'); this.theme = opts.theme || 'light';
      this.dof = !!opts.dof && !!THREE.BokehPass;
      this.scrolly = !!opts.scrolly; this.p = 0; this.shift = [0, 0]; this.heroShift = [0, 0]; this.blockY = 7.8; this.aperture = 0.0026; this.camTarget = new THREE.Vector3();
      this.token = 0; this.visible = true; this.particles = []; this.scanRow = -9;
      const r = this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true });
      r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.outputEncoding = THREE.sRGBEncoding;
      r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.15;
      r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap; r.localClippingEnabled = true;
      const s = this.scene = new THREE.Scene();
      this.camera = new THREE.PerspectiveCamera(opts.fov || 30, 1, 0.1, 80);
      this.camera.position.set(...(opts.cam || [0, 6.4, 11]));
      this.target = new THREE.Vector3(0, 0.55, -0.9); this.camera.lookAt(this.target);
      if (opts.controls && THREE.OrbitControls) {
        const c = this.controls = new THREE.OrbitControls(this.camera, this.canvas);
        c.target.copy(this.target); c.enablePan = false; c.enableDamping = true; c.enableZoom = false;
        c.maxPolarAngle = 1.3; c.minPolarAngle = 0.5; c.minAzimuthAngle = -0.9; c.maxAzimuthAngle = 0.9; c.update();
      }
      this.buildEnv(); this.buildLights(); this.buildFloor(); this.buildBlock(); this.buildFx(); this.buildPrinter();
      this.obsGroup = new THREE.Group(); this.trail = new THREE.Group(); this.labels = new THREE.Group();
      s.add(this.obsGroup, this.trail, this.labels);
      this.kingHolder = new THREE.Group(); s.add(this.kingHolder);
      this.setTheme(this.theme);
      kingReady.then(() => this.mountKing());

      // overlays
      this.ui = { steps: stage.querySelectorAll('[data-step]'), bubble: stage.querySelector('.bubble'),
                  tokens: stage.querySelector('.tokens'), typed: stage.querySelector('.typed'), result: stage.querySelector('.result') };

      new ResizeObserver(() => this.resize()).observe(this.canvas); this.resize();
      new IntersectionObserver(e => { this.visible = e[0].isIntersecting; }).observe(this.canvas);
      const loop = t => { requestAnimationFrame(loop); if (this.visible) this.tick(t / 1000); };
      requestAnimationFrame(loop);
    }

    buildEnv() {
      const pm = new THREE.PMREMGenerator(this.renderer), env = new THREE.Scene();
      env.add(new THREE.Mesh(new THREE.BoxGeometry(30, 30, 30), new THREE.MeshBasicMaterial({ color: 0x5a5a5a, side: THREE.BackSide })));
      const panel = (x, y, z, w, h, c) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide }));
        m.position.set(x, y, z); m.lookAt(0, 0, 0); env.add(m); };
      panel(0, 14, 2, 14, 10, 0xffffff); panel(-12, 5, 6, 6, 10, 0xdddddd); panel(12, 4, -4, 5, 8, 0x999999);
      this.scene.environment = pm.fromScene(env, 0.04).texture;
    }

    buildLights() {
      this.hemi = new THREE.HemisphereLight(0xffffff, 0x303030, 0.35); this.scene.add(this.hemi);
      const spot = this.spot = new THREE.SpotLight(0xffffff, 2.1, 40, 0.42, 0.75, 1.2);
      spot.position.set(-1.5, 13, 5); spot.target.position.set(0, 0, -0.3);
      spot.castShadow = true; spot.shadow.mapSize.set(2048, 2048); spot.shadow.bias = -0.0004; spot.shadow.radius = 5;
      this.scene.add(spot, spot.target);
      const rim = this.rim = new THREE.DirectionalLight(0xffffff, 0.8); rim.position.set(4, 5, -9); this.scene.add(rim);
      const kick = this.kick = new THREE.DirectionalLight(0xffffff, 0.45); kick.position.set(-8, 3, 2); this.scene.add(kick);
      // soft contact shadow far below the floating board
      const c = document.createElement('canvas'); c.width = c.height = 256; const g = c.getContext('2d');
      const rg = g.createRadialGradient(128, 128, 10, 128, 128, 128); rg.addColorStop(0, 'rgba(0,0,0,0.38)'); rg.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = rg; g.fillRect(0, 0, 256, 256);
      const sh = new THREE.Mesh(new THREE.PlaneGeometry(11, 11), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
      sh.rotation.x = -Math.PI / 2; sh.position.y = -1.6; this.scene.add(sh);
    }

    buildFloor() {
      this.mats = { tl: new THREE.MeshPhysicalMaterial({ roughness: 0.3, clearcoat: 0.6, clearcoatRoughness: 0.2 }), td: new THREE.MeshPhysicalMaterial({ roughness: 0.25, clearcoat: 0.7, clearcoatRoughness: 0.15 }),
                    ol: new THREE.MeshStandardMaterial({ roughness: 0.5 }), od: new THREE.MeshStandardMaterial({ roughness: 0.45 }),
                    spike: new THREE.MeshStandardMaterial({ roughness: 0.25, metalness: 0.85 }),
                    plate: new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0.4, emissiveIntensity: 0 }),
                    goal: new THREE.MeshStandardMaterial({ emissiveIntensity: 0.9 }),
                    trail: new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.9, emissiveIntensity: 0.5 }),
                    block: new THREE.MeshStandardMaterial({ roughness: 0.22, metalness: 0.3, emissiveIntensity: 0 }),
                    fx: new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9 }) };
      // a single board floating in space: 6x6 tiles on a thick base, nothing underneath
      const geo = new THREE.BoxGeometry(1, 0.1, 1);
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        const m = new THREE.Mesh(geo, (r + c) % 2 ? this.mats.td : this.mats.tl);
        m.position.set(c - 2.5, -0.02, r - 2.5); m.receiveShadow = true; this.scene.add(m);
      }
      const base = new THREE.Mesh(new THREE.BoxGeometry(N + 0.9, 0.42, N + 0.9), this.mats.od);
      base.position.y = -0.28; base.castShadow = base.receiveShadow = true; this.scene.add(base);
    }

    mountKing() {
      this.kingHolder.clear();
      const src = kingModels && kingModels.getObjectByName(THEMES[this.theme].king);
      let k;
      if (src) {
        k = src.clone(); k.position.set(0, 0, 0);
        k.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
        const box = new THREE.Box3().setFromObject(k), size = box.getSize(new THREE.Vector3());
        const sc = 1.45 / size.y; k.scale.multiplyScalar(sc);
        const b2 = new THREE.Box3().setFromObject(k), ctr = b2.getCenter(new THREE.Vector3());
        k.position.set(-ctr.x, -b2.min.y, -ctr.z);
      } else { // fallback if the model cannot load
        k = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.32, 1.3, 32), new THREE.MeshStandardMaterial({ color: this.theme === 'dark' ? 0xeeeeee : 0x111111 }));
        k.position.y = 0.65; k.castShadow = true;
      }
      this.kingMesh = k; this.kingHolder.add(k);
      this.kingMats = []; k.traverse(o => { if (o.isMesh) { o.material = new THREE.MeshStandardMaterial({ color: THEMES[this.theme].kingCol, roughness: 0.32, metalness: 0, normalMap: o.material.normalMap || null, envMapIntensity: this.theme === 'dark' ? 0.6 : 0.55 }); this.kingMats.push(o.material); } });
    }
    tintKing(hex) { (this.kingMats || []).forEach(m => { m.emissive = new THREE.Color(hex || 0); m.emissiveIntensity = hex ? 0.55 : 0; }); }

    makeSpikes() {
      const g = new THREE.Group();
      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.06, 0.86), this.mats.plate); plate.position.y = 0.03;
      plate.receiveShadow = plate.castShadow = true; g.add(plate);
      const cone = new THREE.ConeGeometry(0.07, 0.3, 12);
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
        const s = new THREE.Mesh(cone, this.mats.spike); s.position.set(i * 0.25, 0.21, j * 0.25); s.castShadow = true; g.add(s);
      }
      return g;
    }

    buildBlock() {
      const w = 2.4, h = 1.1, rad = 0.26, s = new THREE.Shape();
      s.moveTo(-w / 2 + rad, -h / 2); s.lineTo(w / 2 - rad, -h / 2); s.quadraticCurveTo(w / 2, -h / 2, w / 2, -h / 2 + rad);
      s.lineTo(w / 2, h / 2 - rad); s.quadraticCurveTo(w / 2, h / 2, w / 2 - rad, h / 2); s.lineTo(-w / 2 + rad, h / 2);
      s.quadraticCurveTo(-w / 2, h / 2, -w / 2, h / 2 - rad); s.lineTo(-w / 2, -h / 2 + rad); s.quadraticCurveTo(-w / 2, -h / 2, -w / 2 + rad, -h / 2);
      const geo = new THREE.ExtrudeGeometry(s, { depth: 0.5, bevelEnabled: true, bevelSize: 0.07, bevelThickness: 0.07, bevelSegments: 5, curveSegments: 18 });
      geo.translate(0, 0, -0.25);
      const blk = this.block = new THREE.Group(), body = new THREE.Mesh(geo, this.mats.block);
      body.castShadow = true; blk.add(body);
      this.lc = document.createElement('canvas'); this.lc.width = 1024; this.lc.height = 460;
      this.ltex = new THREE.CanvasTexture(this.lc); this.ltex.encoding = THREE.sRGBEncoding; this.ltex.anisotropy = 4;
      const face = new THREE.Mesh(new THREE.PlaneGeometry(w - 0.1, h - 0.1), new THREE.MeshBasicMaterial({ map: this.ltex, transparent: true, toneMapped: false }));
      face.position.z = 0.33; blk.add(face);
      this.blockLed = new THREE.Mesh(new THREE.SphereGeometry(0.06, 14, 14), new THREE.MeshBasicMaterial({ color: 0x222222, toneMapped: false }));
      this.blockLed.position.set(w / 2 - 0.2, h / 2 - 0.18, 0.34); blk.add(this.blockLed);
      blk.position.set(0, 1.8, -4.1); blk.rotation.x = -0.1;
      this.scene.add(blk); this.blockLines = ['Qwen2.5-3B', 'QLoRA'];
    }
    drawLabel() {
      const x = this.lc.getContext('2d'), W = 1024, H = 460;
      x.clearRect(0, 0, W, H); x.fillStyle = THEMES[this.theme].ink; x.textAlign = 'center';
      x.font = '900 132px Archivo, "Arial Black", sans-serif'; x.fillText(this.blockLines[0], W / 2, 230);
      x.globalAlpha = 0.7; x.font = '600 66px Archivo, Arial, sans-serif'; x.fillText(this.blockLines[1], W / 2, 350); x.globalAlpha = 1;
      this.ltex.needsUpdate = true;
    }
    setModel(l1, l2) { this.blockLines = [l1, l2]; this.drawLabel(); }

    buildPrinter() {
      // a receipt printer bolted to the left side of the board base
      const g = this.printer = new THREE.Group(), m = this.mats.block;
      const body = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.75, 0.9), m); body.position.y = 0.375 - 0.45; body.castShadow = true; g.add(body);
      const lip = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.06, 0.25), m); lip.position.set(0, 0.33, 0.33); g.add(lip);
      this.led = new THREE.Mesh(new THREE.SphereGeometry(0.05, 12, 12), new THREE.MeshBasicMaterial({ color: 0x222222, toneMapped: false }));
      this.led.position.set(0.4, 0.33, 0.46); g.add(this.led);
      g.position.set(-3.7, 0.3, -4.5); g.rotation.y = 0.3; this.scene.add(g);
      this.tc = document.createElement('canvas'); this.tc.width = 512; this.tc.height = 720;
      this.ttex = new THREE.CanvasTexture(this.tc); this.ttex.encoding = THREE.sRGBEncoding; this.ttex.anisotropy = 4;
      const geo = new THREE.PlaneGeometry(0.95, 1.34); geo.translate(0, 0.67, 0);
      this.ticket = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: this.ttex, side: THREE.DoubleSide, toneMapped: false }));
      // while printing, everything below the paper slot is cut away so the ticket seems to feed out
      this.slot = [new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.6)];
      this.ticket.visible = false; this.scene.add(this.ticket);
      // cable from the board base to the printer
      this.cable = new THREE.CatmullRomCurve3([[-3.47, -0.3, 1.5], [-3.9, -0.8, 1.1], [-4.25, -1.0, -0.8], [-4.3, -0.95, -2.8], [-4.15, -0.6, -4.2], [-3.75, -0.12, -4.45]].map(v => new THREE.Vector3(...v)));
      const tube = new THREE.Mesh(new THREE.TubeGeometry(this.cable, 80, 0.04, 10, false), this.mats.block); tube.castShadow = true; this.scene.add(tube);
      this.packets = [];
      // the side slot of the SLM block: the ticket is cut away as it slides in
      this.sideSlot = [new THREE.Plane(new THREE.Vector3(-1, 0, 0), -1.27)];
    }
    makeTag(text) {
      const c = document.createElement('canvas'), g = c.getContext('2d'); c.width = 256; c.height = 64;
      g.fillStyle = '#111'; g.fillRect(0, 0, 256, 64); g.fillStyle = '#f2f0ea'; g.font = '700 30px Archivo, Arial, sans-serif';
      g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 128, 34);
      const tex = new THREE.CanvasTexture(c); tex.encoding = THREE.sRGBEncoding;
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, toneMapped: false }));
      sp.scale.set(1.2, 0.3, 1); sp.visible = false; sp.renderOrder = 5; return sp;
    }
    drawTicket(job) {
      const x = this.tc.getContext('2d'), W = 512, H = 720, pad = 34;
      x.fillStyle = THEMES[this.theme].paper; x.fillRect(0, 0, W, H); x.fillStyle = '#111';
      x.font = '900 46px Archivo, "Arial Black", sans-serif'; x.fillText('PROMPT', pad, 74);
      x.font = '700 26px Archivo, Arial, sans-serif'; x.fillText(`${job.label || ''} · map #${job.mapId || ''}`, pad, 114);
      x.fillRect(pad, 132, W - pad * 2, 4);
      x.font = '20px ui-monospace, Consolas, monospace';
      const words = job.prompt.split(' '); let line = '', y = 170;
      for (const w of words) {
        if (x.measureText(line + w).width > W - pad * 2) { x.fillText(line, pad, y); line = ''; y += 25; if (y > H - 90) break; }
        line += w + ' ';
      }
      if (y <= H - 90) x.fillText(line, pad, y);
      x.setLineDash([10, 8]); x.lineWidth = 3; x.beginPath(); x.moveTo(pad, H - 62); x.lineTo(W - pad, H - 62); x.stroke(); x.setLineDash([]);
      x.font = '700 22px Archivo, Arial, sans-serif'; x.fillText('to Qwen2.5-3B', pad, H - 26);
      this.ttex.needsUpdate = true;
    }

    buildFx() {
      this.goalRing = new THREE.Mesh(new THREE.TorusGeometry(0.34, 0.045, 16, 56), this.mats.goal);
      this.goalRing.rotation.x = -Math.PI / 2; this.scene.add(this.goalRing);
      this.scan = new THREE.Mesh(new THREE.BoxGeometry(N, 0.02, 0.18), this.mats.fx); this.scan.visible = false; this.scene.add(this.scan);
      const sg = new THREE.SphereGeometry(0.045, 10, 10);
      for (let i = 0; i < 46; i++) { const p = new THREE.Mesh(sg, this.mats.fx); p.visible = false; this.scene.add(p); this.particles.push(p); }
    }

    drawCoords() {
      this.labels.clear();
      const col = THEMES[this.theme].label;
      const mk = (txt, x, z) => {
        const c = document.createElement('canvas'); c.width = c.height = 64;
        const g = c.getContext('2d'); g.fillStyle = col; g.font = '700 38px Archivo, sans-serif';
        g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(txt, 32, 34);
        const tex = new THREE.CanvasTexture(c); tex.encoding = THREE.sRGBEncoding;
        const p = new THREE.Mesh(new THREE.PlaneGeometry(0.32, 0.32), new THREE.MeshBasicMaterial({ map: tex, transparent: true }));
        p.rotation.x = -Math.PI / 2; p.position.set(x, -0.065, z); this.labels.add(p);
      };
      for (let i = 0; i < N; i++) { mk(String(i), i - 2.5, 3.22); mk(String(i), -3.22, i - 2.5); }
    }

    setTheme(name) {
      this.theme = name; const T = THEMES[name];
      ['tl', 'td', 'ol', 'od', 'spike', 'plate', 'block'].forEach(k => this.mats[k].color.setHex(T[k]));
      this.mats.goal.color.setHex(T.goal); this.mats.goal.emissive.setHex(T.goal);
      this.mats.trail.color.setHex(T.trail); this.mats.trail.emissive.setHex(T.trail);
      this.mats.fx.color.setHex(T.trail); this.mats.block.emissive.setHex(T.trail); this.mats.plate.emissive.setHex(T.bad);
      const r = this.renderer; r.toneMappingExposure = T.exposure;
      this.spot.intensity = T.spot; this.rim.intensity = T.rim; this.kick.intensity = T.kick; this.hemi.intensity = T.hemi;
      this.scene.fog = null; // the board floats in clear space: no haze, no blur
      if (this.dof) this.scene.background = new THREE.Color(T.bg);
      this.drawLabel(); this.drawCoords();
      if (document.fonts) document.fonts.ready.then(() => { this.drawLabel(); this.drawCoords(); });
      if (kingModels !== null || this.kingMesh) this.mountKing();
      this.tintKing(0);
    }

    resize() {
      const w = this.canvas.clientWidth, h = this.canvas.clientHeight; if (!w || !h) return;
      this.renderer.setSize(w, h, false); this.camera.aspect = w / h;
      if (this.composer) this.composer.setSize(w, h);
      this.camera.zoom = this.scrolly ? 1 : Math.min(1, (w / h) / 1.15); this.camera.updateProjectionMatrix();
    }

    setMap(q) {
      this.token++; this.q = q; this.obsSet = new Set(q.obs.map(([r, c]) => r + ',' + c));
      this.obsGroup.clear();
      for (const [r, c] of q.obs) { const k = this.makeSpikes(); k.position.copy(pos(r, c)); k.userData.row = r; this.obsGroup.add(k); }
      this.goalRing.position.copy(pos(...q.goal)).setY(0.05);
      this.reset();
    }
    reset() {
      this.trail.clear(); this.tintKing(0); this.flashObs = -1;
      this.kingHolder.position.copy(pos(...this.q.start)); this.kingHolder.rotation.set(0, 0, 0);
      this.particles.forEach(p => { p.visible = false; }); this.scan.visible = false; if (this.ticket) this.ticket.visible = false; (this.packets || []).forEach(p => { p.visible = false; });
      this.step(''); if (this.ui.tokens) this.ui.tokens.innerHTML = ''; if (this.ui.typed) this.ui.typed.textContent = '';
      if (this.ui.result) { this.ui.result.textContent = ''; this.ui.result.className = 'result'; }
    }
    step(name) { this.ui.steps.forEach(e => e.classList.toggle('on', e.dataset.step === name)); this.curStep = name; }

    addArrow(r, c, dr, dc) { // flat arrow on the cell the king leaves, pointing where it goes
      if (!this.arrowGeo) {
        const a = new THREE.Shape(); a.moveTo(-0.3, -0.05); a.lineTo(0.06, -0.05); a.lineTo(0.06, -0.14); a.lineTo(0.3, 0);
        a.lineTo(0.06, 0.14); a.lineTo(0.06, 0.05); a.lineTo(-0.3, 0.05); a.closePath();
        this.arrowGeo = new THREE.ExtrudeGeometry(a, { depth: 0.05, bevelEnabled: false }); this.arrowGeo.rotateX(-Math.PI / 2);
        // solid, unlit-bright arrows so they read on both black and white tiles
        this.arrowMat = new THREE.MeshBasicMaterial({ color: THEMES[this.theme].trail, toneMapped: false });
      }
      this.arrowMat.color.setHex(THEMES[this.theme].trail);
      const m = new THREE.Mesh(this.arrowGeo, this.arrowMat); m.scale.setScalar(1.25);
      m.position.copy(pos(r, c)).setY(0.04); m.rotation.y = Math.atan2(-dr, dc); this.trail.add(m);
    }

    tween(ms, fn, tok) {
      if (reduced) ms = Math.min(ms, 60);
      return new Promise(res => {
        const t0 = performance.now();
        const f = now => { if (tok !== this.token) return res(false);
          const t = Math.min(1, (now - t0) / ms); fn(t); t < 1 ? requestAnimationFrame(f) : res(true); };
        requestAnimationFrame(f);
      });
    }
    wait(ms, tok) { return this.tween(ms, () => {}, tok); }

    /* Full pipeline. job = {prompt, path, model:[l1,l2]}. Returns {status, steps}. */
    async run(job, speed = 1) {
      const tok = ++this.token; this.reset(); this.setModel(...job.model);
      const S = ms => ms / speed, ok = () => tok === this.token;
      const raw = job.path.trim().split(/\s+/), moves = raw.filter(m => MOVES[m]);
      const looped = job.path.length >= 70;

      // 1. map: short facts about the map run along the cable into the printer
      this.step('map'); this.drawTicket(job);
      const facts = [`start (${this.q.start})`, `goal (${this.q.goal})`, ...this.q.obs.slice(0, 5).map(o => `obstacle (${o})`)];
      this.packets.forEach(p => this.scene.remove(p));
      this.packets = facts.map(f => { const sp = this.makeTag(f); this.scene.add(sp); return sp; });
      await this.tween(S(2000), t => {
        this.packets.forEach((sp, i) => { const u = Math.min(1, Math.max(0, (t - i * 0.08) / 0.5)); sp.visible = u > 0 && u < 1;
          sp.position.copy(this.cable.getPointAt(u)).add(new THREE.Vector3(0, 0.22, 0)); });
        this.led.material.color.setHex(Math.sin(t * 40) > 0 ? 0xff5a2a : 0x331a10);
      }, tok);
      this.packets.forEach(p => { p.visible = false; });
      if (!ok()) return { status: 'aborted' };

      // 2. prompt: the printer prints the prompt on a ticket
      this.step('prompt'); const T = this.ticket, P = this.printer.position;
      T.visible = true; T.rotation.set(0, 0.25, 0); T.scale.setScalar(1); T.material.clippingPlanes = this.slot; T.material.needsUpdate = true;
      T.position.set(P.x, P.y - 1.45, P.z);
      await this.tween(S(1400), t => { T.position.y = P.y - 1.45 + ease(t) * 1.45; this.led.material.color.setHex(Math.sin(t * 30) > 0 ? 0x5cff8a : 0x10331a); }, tok);
      if (!ok()) return { status: 'aborted' };
      await this.wait(S(300), tok);

      // the ticket is fed into the side of the SLM block
      this.step('slm'); T.material.clippingPlanes = []; T.material.needsUpdate = true;
      const by = this.block.position.y, bz = this.block.position.z;
      const from = T.position.clone(), door = new THREE.Vector3(-2.05, by - 0.47, bz + 0.02);
      const ctl = new THREE.Vector3((from.x + door.x) / 2 - 0.4, Math.max(from.y + 1.4, by + 0.6), (from.z + door.z) / 2 + 0.6);
      await this.tween(S(800), t => { const u = ease(t);
        T.position.set(0, 0, 0).addScaledVector(from, (1 - u) ** 2).addScaledVector(ctl, 2 * u * (1 - u)).addScaledVector(door, u * u);
        T.rotation.set(0, 0.25 * (1 - u), 0); T.scale.setScalar(1 - 0.3 * u); }, tok);
      T.material.clippingPlanes = this.sideSlot; T.material.needsUpdate = true;
      await this.tween(S(700), t => { T.position.x = door.x + ease(t) * 1.6; }, tok);
      T.visible = false; T.material.clippingPlanes = []; this.led.material.color.setHex(0x222222);
      if (!ok()) return { status: 'aborted' };

      // 3. SLM thinks
      this.thinking = true; await this.wait(S(700), tok); this.thinking = false;
      if (!ok()) return { status: 'aborted' };

      // 4. output tokens stream out of the block
      this.step('output');
      const chips = moves.map(m => { const e = document.createElement('span'); e.textContent = m; return e; });
      for (const e of chips) { if (!ok()) return { status: 'aborted' }; this.ui.tokens && this.ui.tokens.append(e); await this.wait(S(reduced ? 0 : 110), tok); }
      if (looped && this.ui.tokens) { const e = document.createElement('span'); e.className = 'more'; e.textContent = '…'; this.ui.tokens.append(e); }
      if (!moves.length && this.ui.tokens) { const e = document.createElement('span'); e.className = 'more'; e.textContent = '(no move)'; this.ui.tokens.append(e); }
      await this.wait(S(350), tok); if (!ok()) return { status: 'aborted' };

      // 5. execute
      this.step('exec');
      const { goal } = this.q; let [r, c] = this.q.start, i = 0;
      for (const m of moves) {
        chips.forEach((e, j) => e.classList.toggle('on', j === i));
        const [dr, dc] = MOVES[m], nr = r + dr, nc = c + dc, from = pos(r, c), to = pos(nr, nc);
        const out = nr < 0 || nc < 0 || nr >= N || nc >= N, hit = this.obsSet.has(nr + ',' + nc);
        this.addArrow(r, c, dr, dc);
        if (out || hit) {
          chips[i].classList.add('bad');
          const mid = from.clone().lerp(to, out ? 0.75 : 0.45);
          await this.tween(S(260), t => { this.kingHolder.position.lerpVectors(from, mid, t); this.kingHolder.position.y = Math.sin(t * Math.PI) * 0.4; }, tok);
          this.tintKing(THEMES[this.theme].bad);
          const ax = new THREE.Vector3(dc, 0, dr).cross(new THREE.Vector3(0, 1, 0)).normalize();
          await this.tween(S(520), t => { this.kingHolder.setRotationFromAxisAngle(ax, -t * Math.PI / 2 * (out ? 1 : 0.6)); if (out) this.kingHolder.position.y = -t * t * 1.8; }, tok);
          return ok() ? { status: out ? 'exit' : 'collision', steps: i } : { status: 'aborted' };
        }
        const done = await this.tween(S(320), t => { const e = ease(t);
          this.kingHolder.position.lerpVectors(from, to, e); this.kingHolder.position.y = Math.sin(t * Math.PI) * 0.4; }, tok);
        if (!done) return { status: 'aborted' };
        [r, c] = [nr, nc]; i++;
      }
      chips.forEach(e => e.classList.remove('on'));
      const atGoal = r === goal[0] && c === goal[1];
      if (atGoal) await this.tween(S(600), t => { this.kingHolder.rotation.y = ease(t) * Math.PI * 2; }, tok);
      return ok() ? { status: atGoal ? 'goal' : 'short', steps: i } : { status: 'aborted' };
    }

    place(el, v) { // pin an HTML overlay to a 3D point
      if (!el) return; const p = v.clone().project(this.camera);
      el.style.transform = `translate(${(p.x * 0.5 + 0.5) * this.canvas.clientWidth}px, ${(-p.y * 0.5 + 0.5) * this.canvas.clientHeight}px) translate(-50%, 0)`;
    }

    /* Scroll-driven camera: p = 0 is the hero (low, close on the king), p = 1 is the full board for the demo. */
    /* Shrink or grow the hero board and move it so its screen box sits inside heroBand (px between the
       title block and the byline), with a margin. Converges over a few frames. */
    fitHero(dir, tgt, w, h, narrow) {
      const cam = this.camera, band = this.heroBand;
      cam.fov = narrow ? 40 : 30;
      cam.position.copy(tgt).addScaledVector(dir, this.heroDist); cam.lookAt(tgt);
      cam.setViewOffset(w, h, 0, this.heroOff || 0, w, h); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
      let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      const pts = [];
      for (const x of [-3.45, 3.45]) for (const z of [-3.45, 3.45]) for (const y of [-0.5, 0]) pts.push(new THREE.Vector3(x, y, z));
      pts.push(pos(...(this.q ? this.q.start : [2, 2])).setY(1.5)); // top of the king
      for (const v of pts) { v.project(cam); const px = (v.x + 1) / 2 * w, py = (1 - v.y) / 2 * h;
        x0 = Math.min(x0, px); x1 = Math.max(x1, px); y0 = Math.min(y0, py); y1 = Math.max(y1, py); }
      const bandH = Math.max(40, band.bottom - band.top), s = Math.min(bandH * 0.86 / (y1 - y0), w * 0.9 / (x1 - x0));
      if (Math.abs(1 - s) > 0.01) this.heroDist *= Math.pow(1 / s, 0.5);
      this.heroDist = Math.min(80, Math.max(6, this.heroDist));
      const off = (y0 + y1) / 2 - (band.top + band.bottom) / 2;
      if (Math.abs(off) > 0.5) this.heroOff = (this.heroOff || 0) + off * 0.5;
    }

    updateCam(t) {
      const sm = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
      const e = sm(0, 1, this.p), w = this.canvas.clientWidth, h = this.canvas.clientHeight, narrow = w / h < 1;
      // fixed anchor on the board, not the selected map's start cell, so the hero framing never changes
      const k = pos(2, 2), drift = Math.sin(t * 0.15) * 0.12 * (1 - e);
      // the king sits low in the frame, clear of the title above and the byline below
      const heroTgt = new THREE.Vector3(k.x, 0.4, k.z);
      const heroDir = new THREE.Vector3(0.9, 3.2, 16).normalize();
      if (!this.heroDist) this.heroDist = 16.4;
      if (this.heroBand && e < 0.02) this.fitHero(heroDir, heroTgt, w, h, narrow);
      const heroPos = heroTgt.clone().addScaledVector(heroDir, this.heroDist); heroPos.x += drift;
      // on tall screens pull back in proportion to the aspect so the whole board, printer and block fit the top area
      const fit = narrow ? Math.min(2.1, Math.max(1.7, 0.8 / (w / h))) : 1; // board gets only the top half on narrow screens
      const demoPos = new THREE.Vector3(0, narrow ? 10.5 * fit : 9.2, narrow ? 10 * fit : 12.4), demoTgt = new THREE.Vector3(0, 0.2, narrow ? -0.9 : -1.1);
      this.camera.position.lerpVectors(heroPos, demoPos, e);
      this.camTarget.lerpVectors(heroTgt, demoTgt, e); this.camera.lookAt(this.camTarget);
      this.camera.fov = narrow ? 40 : 30;
      // keep the board clear of the side panel (desktop) or bottom sheet (phone)
      const hs = [0, this.heroOff || 0];
      this.camera.setViewOffset(w, h, hs[0] + (this.shift[0] - hs[0]) * e, hs[1] + (this.shift[1] - hs[1]) * e, w, h);
      this.camera.updateProjectionMatrix();
      this.blockY = 1.8 + (1 - sm(0.35, 1, this.p)) * 6;
      this.block.visible = this.p > 0.3; this.printer.visible = this.p > 0.3;
      this.aperture = 0.0026 + (0.0009 - 0.0026) * e;
    }

    tick(t) {
      this.goalRing.scale.setScalar(1 + Math.sin(t * 3) * 0.06);
      this.block.position.y = (this.scrolly ? this.blockY : 1.8) + Math.sin(t * 1.3) * 0.06;
      if (this.scrolly) this.updateCam(t);
      this.mats.block.emissiveIntensity = 0;
      if (this.blockLed) this.blockLed.material.color.setHex(this.thinking ? (Math.sin(t * 18) > 0 ? 0x5cff8a : 0x0f2a18) : (this.curStep === 'slm' ? 0x5cff8a : 0x222222));
      this.mats.plate.emissiveIntensity = 0;
      this.obsGroup.children.forEach(g => { g.children[0].material = this.mats.plate; });
      if (this.scanRow > -5) this.obsGroup.children.forEach(g => {
        const d = Math.abs(g.userData.row - this.scanRow); g.children[0].scale.setScalar(d < 0.6 ? 1.08 : 1);
      });
      this.place(this.ui.bubble, this.block.position.clone().add(new THREE.Vector3(0, -0.72, 0.3)));
      if (this.controls) this.controls.update();
      if (this.dof) {
        if (!this.composer) { // depth of field: sharp on the king, board and SLM block soften with distance
          this.composer = new THREE.EffectComposer(this.renderer);
          this.composer.addPass(new THREE.RenderPass(this.scene, this.camera));
          this.bokeh = new THREE.BokehPass(this.scene, this.camera, { focus: 10, aperture: 0.0011, maxblur: 0.009, width: 1, height: 1 });
          this.composer.addPass(this.bokeh); this.resize();
        }
        this.bokeh.uniforms.focus.value = this.camera.position.distanceTo(this.kingHolder.position);
        if (this.scrolly) this.bokeh.uniforms.aperture.value = this.aperture;
        this.composer.render();
      } else this.renderer.render(this.scene, this.camera);
    }
  }
  window.Board = Board;
  window.kingReady = kingReady.then(() => kingModels);
})();
