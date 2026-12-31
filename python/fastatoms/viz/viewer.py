# SPDX-License-Identifier: MIT
"""Zero-dependency self-contained HTML5 interactive 3D scientific viewers."""

from __future__ import annotations

import json
import pathlib
import tempfile
import webbrowser
from typing import Any, Sequence

import numpy as np


class HtmlViewer:
    """Self-contained interactive HTML5 viewer with Jupyter `_repr_html_()`."""

    def __init__(self, html: str, height: int = 560) -> None:
        self.html = html
        self.height = height

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        out = pathlib.Path(path)
        out.write_text(self.html, encoding="utf-8")
        return out

    def open(self) -> pathlib.Path:
        tmp = pathlib.Path(tempfile.gettempdir()) / "fastatoms_viewer.html"
        self.save(tmp)
        webbrowser.open(tmp.as_uri())
        return tmp

    def _repr_html_(self) -> str:
        escaped = self.html.replace("&", "&amp;").replace('"', "&quot;")
        return (
            f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:{self.height}px;border:1px solid #2b3240;'
            f'border-radius:8px;background:#0f172a;"></iframe>'
        )

    def __repr__(self) -> str:
        return f"HtmlViewer({len(self.html)} bytes)"


# Minimal shared 3D canvas engine (zero external JS dependencies, works offline)
_CORE_3D_JS = r"""
const CPK = {
  1:'#f8fafc', 2:'#d9ffff', 3:'#cc80ff', 4:'#c2ff00', 5:'#ffb5b5',
  6:'#475569', 7:'#3b82f6', 8:'#ef4444', 9:'#90e050', 10:'#b3e3f5',
  11:'#ab5cf2', 12:'#8aff00', 13:'#bfa6a6', 14:'#f0c8a0', 15:'#ff8000',
  16:'#facc15', 17:'#1ff01f', 18:'#80d1e3', 19:'#8f40d4', 20:'#3dff00',
  22:'#bfc2c7', 24:'#8a99c7', 25:'#9c7ac7', 26:'#e06633', 27:'#f090a0',
  28:'#50d050', 29:'#c88033', 30:'#7d80b0', 44:'#248f8f', 47:'#cbd5e1',
  50:'#668080', 78:'#d0d0e0', 79:'#ffd123', 82:'#575961'
};
const RAD = {1:0.35, 6:0.65, 7:0.62, 8:0.60, 14:0.85, 18:0.95, 24:0.90, 25:0.90, 26:0.90, 29:0.85, 44:0.92};
function atomColor(z){ return CPK[z] || '#38bdf8'; }
function atomRad(z){ return RAD[z] || 0.72; }

class OrbitScene3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.yaw = 0.65;
    this.pitch = 0.42;
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.dragging = false;
    this.rightDrag = false;
    this.lastX = 0;
    this.lastY = 0;
    canvas.addEventListener('mousedown', e => {
      this.dragging = true;
      this.rightDrag = (e.button === 2 || e.shiftKey);
      this.lastX = e.clientX; this.lastY = e.clientY;
    });
    window.addEventListener('mouseup', () => { this.dragging = false; });
    window.addEventListener('mousemove', e => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX, dy = e.clientY - this.lastY;
      this.lastX = e.clientX; this.lastY = e.clientY;
      if (this.rightDrag) { this.panX += dx; this.panY += dy; }
      else { this.yaw += dx * 0.01; this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch + dy * 0.01)); }
    });
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      this.zoom *= (e.deltaY > 0 ? 0.92 : 1.08);
      this.zoom = Math.max(0.2, Math.min(6.0, this.zoom));
    }, {passive:false});
    canvas.addEventListener('contextmenu', e => e.preventDefault());
  }
  setView(axis) {
    if (axis === 'x') { this.yaw = Math.PI/2; this.pitch = 0; }
    else if (axis === 'y') { this.yaw = 0; this.pitch = 0; }
    else if (axis === 'z') { this.yaw = 0; this.pitch = Math.PI/2 - 0.001; }
    else { this.yaw = 0.65; this.pitch = 0.42; }
  }
  project(p, center, scale, w, h) {
    const x0 = p[0]-center[0], y0 = p[1]-center[1], z0 = p[2]-center[2];
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const x1 = x0*cy - z0*sy;
    const z1 = x0*sy + z0*cy;
    const y2 = y0*cp - z1*sp;
    const z2 = y0*sp + z1*cp;
    const persp = 1.0 / (1.0 - z2 / (scale * 18.0 + 30.0));
    return [w*0.5 + this.panX + x1*scale*persp, h*0.5 + this.panY - y2*scale*persp, z2, persp];
  }
  render(positions, numbers, cell, arrows, arrowColorFn, showArrows=true) {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(200, rect.width), h = Math.max(200, rect.height);
    if (this.canvas.width !== Math.round(w*dpr) || this.canvas.height !== Math.round(h*dpr)) {
      this.canvas.width = Math.round(w*dpr); this.canvas.height = Math.round(h*dpr);
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, w, h);

    const n = positions.length;
    if (n === 0) return;
    let cx=0, cy=0, cz=0;
    for (let i=0;i<n;i++){ cx+=positions[i][0]; cy+=positions[i][1]; cz+=positions[i][2]; }
    const center = [cx/n, cy/n, cz/n];
    let maxR = 2.0;
    for (let i=0;i<n;i++){
      const dx=positions[i][0]-center[0], dy=positions[i][1]-center[1], dz=positions[i][2]-center[2];
      maxR = Math.max(maxR, Math.hypot(dx,dy,dz) + 1.2);
    }
    const scale = (Math.min(w,h)*0.40 / maxR) * this.zoom;

    // Unit cell wireframe
    if (cell && cell.length === 3) {
      const a=cell[0], b=cell[1], c=cell[2];
      const corners = [
        [0,0,0], a, b, c,
        [a[0]+b[0],a[1]+b[1],a[2]+b[2]],
        [a[0]+c[0],a[1]+c[1],a[2]+c[2]],
        [b[0]+c[0],b[1]+c[1],b[2]+c[2]],
        [a[0]+b[0]+c[0],a[1]+b[1]+c[1],a[2]+b[2]+c[2]]
      ];
      const edges = [[0,1],[0,2],[0,3],[1,4],[1,5],[2,4],[2,6],[3,5],[3,6],[4,7],[5,7],[6,7]];
      const projC = corners.map(p => this.project(p, center, scale, w, h));
      ctx.strokeStyle = 'rgba(148,163,184,0.35)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (const [u,v] of edges) { ctx.moveTo(projC[u][0], projC[u][1]); ctx.lineTo(projC[v][0], projC[v][1]); }
      ctx.stroke();
    }

    // Project atoms and sort back-to-front
    const items = [];
    for (let i=0;i<n;i++) {
      const pr = this.project(positions[i], center, scale, w, h);
      items.push({i, x:pr[0], y:pr[1], z:pr[2], persp:pr[3]});
    }
    items.sort((a,b) => a.z - b.z);

    // Draw covalent bonds for moderate atom counts
    if (n <= 180) {
      ctx.strokeStyle = 'rgba(203,213,225,0.28)';
      ctx.lineWidth = 2.0;
      const projMap = new Array(n);
      for (const it of items) projMap[it.i] = it;
      ctx.beginPath();
      for (let i=0;i<n;i++) {
        for (let j=i+1;j<n;j++) {
          const d = Math.hypot(
            positions[i][0]-positions[j][0],
            positions[i][1]-positions[j][1],
            positions[i][2]-positions[j][2]
          );
          if (d > 0.4 && d < 2.85) {
            ctx.moveTo(projMap[i].x, projMap[i].y);
            ctx.lineTo(projMap[j].x, projMap[j].y);
          }
        }
      }
      ctx.stroke();
    }

    for (const it of items) {
      const znum = numbers[it.i];
      const r = Math.max(4, atomRad(znum) * 0.42 * scale * it.persp);
      const col = atomColor(znum);
      const grad = ctx.createRadialGradient(it.x - r*0.32, it.y - r*0.32, r*0.12, it.x, it.y, r);
      grad.addColorStop(0, '#ffffff');
      grad.addColorStop(0.28, col);
      grad.addColorStop(1, '#0f172a');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(it.x, it.y, r, 0, Math.PI*2);
      ctx.fill();

      if (showArrows && arrows && arrows[it.i]) {
        const av = arrows[it.i];
        const mag = Math.hypot(av[0], av[1], av[2]);
        if (mag > 1e-4) {
          const tip3 = [positions[it.i][0]+av[0], positions[it.i][1]+av[1], positions[it.i][2]+av[2]];
          const tip = this.project(tip3, center, scale, w, h);
          const acol = arrowColorFn ? arrowColorFn(av) : '#38bdf8';
          ctx.strokeStyle = acol;
          ctx.fillStyle = acol;
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.moveTo(it.x, it.y);
          ctx.lineTo(tip[0], tip[1]);
          ctx.stroke();
          const ang = Math.atan2(tip[1]-it.y, tip[0]-it.x);
          const hl = 8;
          ctx.beginPath();
          ctx.moveTo(tip[0], tip[1]);
          ctx.lineTo(tip[0]-hl*Math.cos(ang-0.45), tip[1]-hl*Math.sin(ang-0.45));
          ctx.lineTo(tip[0]-hl*Math.cos(ang+0.45), tip[1]-hl*Math.sin(ang+0.45));
          ctx.closePath();
          ctx.fill();
        }
      }
    }
  }
}
"""


def show_modes(
    phonons: Any,
    qpoints: Sequence[Sequence[float]] | None = None,
    labels: Sequence[str] | None = None,
    supercell: Sequence[int] = (2, 2, 2),
    amplitude: float = 0.35,
    title: str | None = None,
) -> HtmlViewer:
    """Create a self-contained interactive 3D phonon mode & dispersion viewer."""
    import fastatoms as fa

    if qpoints is None:
        uc = phonons.unit_cell
        bp = fa.electronic.bandpath(uc.cell, points=45)
        qpoints = [list(q) for q in bp.kpoints]
        labels = list(bp.labels)

    name = title or f"FastAtoms Phonon Modes ({phonons.unit_cell.get_chemical_formula()})"
    payload_str = phonons.to_phononwebsite_json(
        qpoints,
        labels=list(labels) if labels is not None else None,
        name=name,
    )
    sc = [int(supercell[0]), int(supercell[1]), int(supercell[2])]

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{name}</title>
<style>
body{{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;flex-direction:column;height:100vh;overflow:hidden;}}
header{{padding:8px 14px;background:#1e293b;border-bottom:1px solid #334155;display:flex;align-items:center;justify-content:space-between;font-size:13px;}}
.main{{flex:1;display:flex;min-height:0;}}
.left{{width:44%;border-right:1px solid #334155;display:flex;flex-direction:column;padding:8px;box-sizing:border-box;}}
.right{{flex:1;display:flex;flex-direction:column;position:relative;}}
canvas{{width:100%;height:100%;display:block;cursor:grab;}}
.controls{{padding:8px 12px;background:#1e293b;border-top:1px solid #334155;display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:12px;}}
button{{background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:4px;padding:4px 9px;cursor:pointer;font-size:12px;}}
button:hover{{background:#475569;}}
.badge{{background:#0f172a;padding:3px 8px;border-radius:4px;border:1px solid #334155;font-family:ui-monospace,monospace;}}
</style></head><body>
<header><strong>{name}</strong><span id="badge" class="badge">Click any point on dispersion</span></header>
<div class="main">
  <div class="left"><canvas id="dispCanvas"></canvas></div>
  <div class="right"><canvas id="view3d"></canvas></div>
</div>
<div class="controls">
  <button id="btnPlay">Pause</button>
  <label>Amp <input id="ampSlider" type="range" min="0.05" max="1.2" step="0.05" value="{amplitude:.2f}"></label>
  <label>Speed <input id="spdSlider" type="range" min="0.2" max="3.0" step="0.1" value="1.0"></label>
  <label><input id="chkArr" type="checkbox" checked> Arrows</label>
  <button onclick="scene.setView('x')">[100]</button>
  <button onclick="scene.setView('y')">[010]</button>
  <button onclick="scene.setView('z')">[001]</button>
  <button onclick="scene.setView('iso')">Iso</button>
</div>
<script>
{_CORE_3D_JS}
const DATA = {payload_str};
const SC = {json.dumps(sc)};
const dispCanvas = document.getElementById('dispCanvas');
const dctx = dispCanvas.getContext('2d');
const scene = new OrbitScene3D(document.getElementById('view3d'));

let selQ = Math.min(DATA.qpoints.length - 1, Math.floor(DATA.qpoints.length / 2));
let selB = DATA.frequencies_thz[0].length - 1;
let playing = true, phase = 0;

document.getElementById('btnPlay').onclick = e => {{
  playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play';
}};

// Build supercell equilibrium positions
const scBase = [], scNums = [], scKappa = [], scLat = [];
const L = DATA.lattice;
for (let ix=0; ix<SC[0]; ix++)
  for (let iy=0; iy<SC[1]; iy++)
    for (let iz=0; iz<SC[2]; iz++) {{
      const shift = [
        ix*L[0][0]+iy*L[1][0]+iz*L[2][0],
        ix*L[0][1]+iy*L[1][1]+iz*L[2][1],
        ix*L[0][2]+iy*L[1][2]+iz*L[2][2]
      ];
      for (let k=0; k<DATA.natoms; k++) {{
        const p = DATA.atom_pos_car[k];
        scBase.push([p[0]+shift[0], p[1]+shift[1], p[2]+shift[2]]);
        scNums.push(DATA.atom_numbers[k]);
        scKappa.push(k);
        scLat.push([ix,iy,iz]);
      }}
    }}
const scCell = [
  [L[0][0]*SC[0], L[0][1]*SC[0], L[0][2]*SC[0]],
  [L[1][0]*SC[1], L[1][1]*SC[1], L[1][2]*SC[1]],
  [L[2][0]*SC[2], L[2][1]*SC[2], L[2][2]*SC[2]]
];

function drawDispersion() {{
  const dpr = window.devicePixelRatio || 1;
  const rect = dispCanvas.getBoundingClientRect();
  const w = Math.max(200, rect.width), h = Math.max(200, rect.height);
  if (dispCanvas.width !== Math.round(w*dpr) || dispCanvas.height !== Math.round(h*dpr)) {{
    dispCanvas.width = Math.round(w*dpr); dispCanvas.height = Math.round(h*dpr);
  }}
  dctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  dctx.fillStyle = '#0b1120'; dctx.fillRect(0,0,w,h);
  const padL=48, padR=16, padT=18, padB=32;
  const dists = DATA.distances;
  const xMin = dists[0], xMax = Math.max(dists[dists.length-1], xMin+1e-6);
  let yMin = 0, yMax = 1;
  for (const row of DATA.frequencies_thz) for (const v of row) {{ yMin = Math.min(yMin, v); yMax = Math.max(yMax, v); }}
  yMax = yMax * 1.08 + 0.2; yMin = yMin < 0 ? yMin * 1.15 : 0;
  const toX = x => padL + (x - xMin)/(xMax - xMin)*(w - padL - padR);
  const toY = y => h - padB - (y - yMin)/(yMax - yMin)*(h - padT - padB);

  // Zero line
  dctx.strokeStyle = 'rgba(148,163,184,0.4)'; dctx.lineWidth = 1;
  dctx.beginPath(); dctx.moveTo(padL, toY(0)); dctx.lineTo(w-padR, toY(0)); dctx.stroke();

  // High-symmetry ticks
  dctx.fillStyle = '#94a3b8'; dctx.font = '11px system-ui'; dctx.textAlign = 'center';
  for (const [qi, lbl] of DATA.highsym_qpts) {{
    const x = toX(dists[qi]);
    dctx.strokeStyle = 'rgba(148,163,184,0.22)';
    dctx.beginPath(); dctx.moveTo(x, padT); dctx.lineTo(x, h-padB); dctx.stroke();
    dctx.fillText(lbl === 'G' ? 'Γ' : lbl, x, h-12);
  }}
  dctx.textAlign = 'right';
  for (let i=0; i<=4; i++) {{
    const yv = yMin + (yMax-yMin)*i/4;
    dctx.fillText(yv.toFixed(1), padL-6, toY(yv)+4);
  }}

  const nb = DATA.frequencies_thz[0].length;
  for (let b=0; b<nb; b++) {{
    dctx.strokeStyle = '#38bdf8'; dctx.lineWidth = 1.8;
    dctx.beginPath();
    for (let q=0; q<dists.length; q++) {{
      const x = toX(dists[q]), y = toY(DATA.frequencies_thz[q][b]);
      if (q===0) dctx.moveTo(x,y); else dctx.lineTo(x,y);
    }}
    dctx.stroke();
  }}
  // Highlight selected mode
  const sx = toX(dists[selQ]), sy = toY(DATA.frequencies_thz[selQ][selB]);
  dctx.fillStyle = '#f43f5e';
  dctx.beginPath(); dctx.arc(sx, sy, 5.5, 0, Math.PI*2); dctx.fill();
  dispCanvas._map = {{toX, toY, nb}};
}}

dispCanvas.addEventListener('click', e => {{
  const rect = dispCanvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const m = dispCanvas._map; if (!m) return;
  let bestD = 1e9, bq = selQ, bb = selB;
  for (let q=0; q<DATA.distances.length; q++) {{
    const x = m.toX(DATA.distances[q]);
    for (let b=0; b<m.nb; b++) {{
      const y = m.toY(DATA.frequencies_thz[q][b]);
      const d = Math.hypot(mx-x, my-y);
      if (d < bestD) {{ bestD = d; bq = q; bb = b; }}
    }}
  }}
  selQ = bq; selB = bb;
  updateBadge();
}});

function updateBadge() {{
  const q = DATA.qpoints[selQ];
  const thz = DATA.frequencies_thz[selQ][selB];
  const cm1 = DATA.eigenvalues[selQ][selB];
  const mev = thz * 4.1356677;
  const ch = DATA.chirality[selQ][selB];
  document.getElementById('badge').textContent =
    `q=(${{q[0].toFixed(2)}},${{q[1].toFixed(2)}},${{q[2].toFixed(2)}}) band=${{selB}} | ${{thz.toFixed(3)}} THz (${{cm1.toFixed(1)}} cm⁻¹, ${{mev.toFixed(2)}} meV) | Lz=${{ch[2].toFixed(3)}} ħ`;
}}

function frameLoop() {{
  drawDispersion();
  const amp = parseFloat(document.getElementById('ampSlider').value);
  const spd = parseFloat(document.getElementById('spdSlider').value);
  const showArr = document.getElementById('chkArr').checked;
  if (playing) phase += 0.07 * spd;

  const q = DATA.qpoints[selQ];
  const vecs = DATA.vectors[selQ][selB];
  let maxNorm = 1e-12;
  for (let k=0; k<DATA.natoms; k++) {{
    let s2 = 0;
    for (let a=0; a<3; a++) s2 += vecs[k][a][0]**2 + vecs[k][a][1]**2;
    maxNorm = Math.max(maxNorm, Math.sqrt(s2));
  }}
  const posNow = [], arrNow = [];
  for (let i=0; i<scBase.length; i++) {{
    const k = scKappa[i], lat = scLat[i];
    const ang = 2*Math.PI*(q[0]*lat[0]+q[1]*lat[1]+q[2]*lat[2]) - phase;
    const cs = Math.cos(ang), sn = Math.sin(ang);
    const d = [0,0,0];
    for (let a=0; a<3; a++) {{
      const re = vecs[k][a][0], im = vecs[k][a][1];
      d[a] = (re*cs - im*sn) * (amp / maxNorm);
    }}
    posNow.push([scBase[i][0]+d[0], scBase[i][1]+d[1], scBase[i][2]+d[2]]);
    arrNow.push([d[0]*2.4, d[1]*2.4, d[2]*2.4]);
  }}
  scene.render(posNow, scNums, scCell, arrNow, null, showArr);
  requestAnimationFrame(frameLoop);
}}
updateBadge();
frameLoop();
</script></body></html>"""
    return HtmlViewer(html)


def show_neb(
    band_or_images: Any,
    profile: Any | None = None,
    title: str = "FastAtoms NEB Minimum Energy Path",
) -> HtmlViewer:
    """Interactive split-pane Hermite MEP curve + synchronized 3D structure slider."""
    if hasattr(band_or_images, "images"):
        images = list(band_or_images.images)
        if profile is None:
            profile = band_or_images.profile()
    else:
        images = list(band_or_images)

    if profile is not None:
        s_curve, e_curve = profile.hermite_spline(121)
        s_pts = [float(x) for x in profile.distances]
        e_pts = [float(x) for x in profile.energies]
        fwd = float(profile.forward_barrier)
        rev = float(profile.reverse_barrier)
    else:
        s_pts = [float(i) for i in range(len(images))]
        e_pts = [float(img.info.get("energy", 0.0)) for img in images]
        s_curve, e_curve = s_pts, e_pts
        e_max = max(e_pts) if e_pts else 0.0
        fwd = e_max - (e_pts[0] if e_pts else 0.0)
        rev = e_max - (e_pts[-1] if e_pts else 0.0)

    frames_json = [
        {
            "positions": np.asarray(img.get_positions(), dtype=float).tolist(),
            "numbers": [int(z) for z in img.get_atomic_numbers()],
        }
        for img in images
    ]
    cell = (
        np.asarray(images[0].get_cell().array, dtype=float).tolist()
        if images and images[0].get_cell().volume > 1e-12
        else None
    )
    payload = json.dumps(
        {
            "frames": frames_json,
            "cell": cell,
            "s_pts": s_pts,
            "e_pts": e_pts,
            "s_curve": [float(x) for x in s_curve],
            "e_curve": [float(x) for x in e_curve],
            "fwd": fwd,
            "rev": rev,
        }
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{margin:0;font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;flex-direction:column;height:100vh;overflow:hidden;}}
header{{padding:8px 14px;background:#1e293b;border-bottom:1px solid #334155;display:flex;justify-content:space-between;font-size:13px;}}
.main{{flex:1;display:flex;min-height:0;}}
.left{{width:44%;border-right:1px solid #334155;padding:8px;box-sizing:border-box;}}
.right{{flex:1;}}
canvas{{width:100%;height:100%;display:block;}}
.controls{{padding:8px 12px;background:#1e293b;border-top:1px solid #334155;display:flex;gap:12px;align-items:center;font-size:12px;}}
button{{background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:4px;padding:4px 9px;cursor:pointer;}}
</style></head><body>
<header><strong>{title}</strong><span>ΔE_fwd = {fwd:.4f} eV | ΔE_rev = {rev:.4f} eV</span></header>
<div class="main">
  <div class="left"><canvas id="mepCanvas"></canvas></div>
  <div class="right"><canvas id="view3d"></canvas></div>
</div>
<div class="controls">
  <button id="btnPlay">Play</button>
  <label style="flex:1;display:flex;gap:8px;align-items:center;">Image
    <input id="imgSlider" type="range" min="0" max="{max(0, len(images)-1)}" step="0.02" value="0" style="flex:1;">
    <span id="imgLabel">0</span>
  </label>
</div>
<script>
{_CORE_3D_JS}
const DATA = {payload};
const mepCanvas = document.getElementById('mepCanvas');
const mctx = mepCanvas.getContext('2d');
const scene = new OrbitScene3D(document.getElementById('view3d'));
const slider = document.getElementById('imgSlider');
let playing = false;
document.getElementById('btnPlay').onclick = e => {{ playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; }};

function drawMep(tIdx) {{
  const dpr = window.devicePixelRatio || 1;
  const rect = mepCanvas.getBoundingClientRect();
  const w = Math.max(200, rect.width), h = Math.max(200, rect.height);
  if (mepCanvas.width !== Math.round(w*dpr) || mepCanvas.height !== Math.round(h*dpr)) {{
    mepCanvas.width = Math.round(w*dpr); mepCanvas.height = Math.round(h*dpr);
  }}
  mctx.setTransform(dpr,0,0,dpr,0,0);
  mctx.fillStyle='#0b1120'; mctx.fillRect(0,0,w,h);
  const padL=52, padR=18, padT=20, padB=32;
  const xs = DATA.s_curve, ys = DATA.e_curve;
  const xMin = xs[0], xMax = Math.max(xs[xs.length-1], xMin+1e-6);
  const yMin = Math.min(...ys), yMax = Math.max(...ys, yMin+1e-4);
  const toX = x => padL + (x-xMin)/(xMax-xMin)*(w-padL-padR);
  const toY = y => h-padB - (y-yMin)/(yMax-yMin)*(h-padT-padB);

  mctx.strokeStyle='#38bdf8'; mctx.lineWidth=2.2; mctx.beginPath();
  for (let i=0;i<xs.length;i++) {{ const x=toX(xs[i]), y=toY(ys[i]); if(i===0) mctx.moveTo(x,y); else mctx.lineTo(x,y); }}
  mctx.stroke();

  for (let i=0;i<DATA.s_pts.length;i++) {{
    mctx.fillStyle = '#94a3b8';
    mctx.beginPath(); mctx.arc(toX(DATA.s_pts[i]), toY(DATA.e_pts[i]), 4, 0, Math.PI*2); mctx.fill();
  }}
  const i0 = Math.floor(tIdx), i1 = Math.min(DATA.s_pts.length-1, i0+1), f = tIdx - i0;
  const sCur = DATA.s_pts[i0]*(1-f) + DATA.s_pts[i1]*f;
  const eCur = DATA.e_pts[i0]*(1-f) + DATA.e_pts[i1]*f;
  mctx.fillStyle='#f43f5e';
  mctx.beginPath(); mctx.arc(toX(sCur), toY(eCur), 6, 0, Math.PI*2); mctx.fill();
}}

function loop() {{
  if (playing) {{
    let v = parseFloat(slider.value) + 0.04;
    if (v > parseFloat(slider.max)) v = 0;
    slider.value = v.toFixed(2);
  }}
  const t = parseFloat(slider.value);
  document.getElementById('imgLabel').textContent = t.toFixed(2);
  drawMep(t);
  const i0 = Math.floor(t), i1 = Math.min(DATA.frames.length-1, i0+1), f = t - i0;
  const p0 = DATA.frames[i0].positions, p1 = DATA.frames[i1].positions;
  const pos = p0.map((r, idx) => [
    r[0]*(1-f)+p1[idx][0]*f, r[1]*(1-f)+p1[idx][1]*f, r[2]*(1-f)+p1[idx][2]*f
  ]);
  scene.render(pos, DATA.frames[0].numbers, DATA.cell, null, null, false);
  requestAnimationFrame(loop);
}}
loop();
</script></body></html>"""
    return HtmlViewer(html)


def show_structure(
    atoms: Any,
    show_magmoms: bool = True,
    vectors: Sequence[Sequence[float]] | None = None,
    title: str | None = None,
) -> HtmlViewer:
    """Interactive 3D crystal / molecule & magnetic spin-texture arrow viewer."""
    pos = np.asarray(atoms.get_positions(), dtype=float).tolist()
    nums = [int(z) for z in atoms.get_atomic_numbers()]
    cell = (
        np.asarray(atoms.get_cell().array, dtype=float).tolist()
        if atoms.get_cell().volume > 1e-12
        else None
    )
    arrows = None
    is_mag = False
    if vectors is not None:
        arrows = np.asarray(vectors, dtype=float).tolist()
    elif show_magmoms and getattr(atoms, "has_magmoms", False):
        mm = np.asarray(atoms.magmoms, dtype=float)
        if mm.ndim == 1:
            arrows = [[0.0, 0.0, float(v)] for v in mm]
        else:
            arrows = mm.tolist()
        is_mag = True

    name = title or f"FastAtoms Structure ({atoms.get_chemical_formula()})"
    payload = json.dumps({"positions": pos, "numbers": nums, "cell": cell, "arrows": arrows, "is_mag": is_mag})

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{name}</title>
<style>
body{{margin:0;font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;flex-direction:column;height:100vh;overflow:hidden;}}
header{{padding:8px 14px;background:#1e293b;border-bottom:1px solid #334155;display:flex;justify-content:space-between;font-size:13px;}}
canvas{{flex:1;width:100%;display:block;}}
.controls{{padding:8px 12px;background:#1e293b;border-top:1px solid #334155;display:flex;gap:10px;align-items:center;font-size:12px;}}
button{{background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:4px;padding:4px 9px;cursor:pointer;}}
</style></head><body>
<header><strong>{name}</strong><span>{len(nums)} atoms{' | Magnetic Spins (colored by mz)' if is_mag else ''}</span></header>
<canvas id="view3d"></canvas>
<div class="controls">
  <label><input id="chkArr" type="checkbox" checked> Show Vectors</label>
  <label>Scale <input id="vecScale" type="range" min="0.2" max="3.0" step="0.1" value="1.0"></label>
  <button onclick="scene.setView('x')">[100]</button>
  <button onclick="scene.setView('y')">[010]</button>
  <button onclick="scene.setView('z')">[001]</button>
  <button onclick="scene.setView('iso')">Iso</button>
</div>
<script>
{_CORE_3D_JS}
const DATA = {payload};
const scene = new OrbitScene3D(document.getElementById('view3d'));
function spinColor(v) {{
  const m = Math.hypot(v[0],v[1],v[2]) || 1;
  const t = Math.max(-1, Math.min(1, v[2]/m));
  const r = Math.round(128 + 127*t), b = Math.round(128 - 127*t);
  return `rgb(${{r}}, 90, ${{b}})`;
}}
function loop() {{
  const s = parseFloat(document.getElementById('vecScale').value);
  const showArr = document.getElementById('chkArr').checked;
  const scaled = DATA.arrows ? DATA.arrows.map(v => [v[0]*s, v[1]*s, v[2]*s]) : null;
  scene.render(DATA.positions, DATA.numbers, DATA.cell, scaled, DATA.is_mag ? spinColor : null, showArr);
  requestAnimationFrame(loop);
}}
loop();
</script></body></html>"""
    return HtmlViewer(html)


def show_brillouin_zone(
    cell_or_atoms: Any,
    path: str | None = None,
    points: int = 40,
    title: str = "FastAtoms Brillouin Zone & k-Path",
) -> HtmlViewer:
    """Interactive 3D first Brillouin zone reciprocal lattice & high-symmetry k-path viewer."""
    import fastatoms as fa

    cell = cell_or_atoms.cell if hasattr(cell_or_atoms, "cell") else cell_or_atoms
    bp = (
        fa.electronic.bandpath(cell, path=path, points=points)
        if path is not None
        else fa.electronic.bandpath(cell, points=points)
    )
    recip = 2.0 * np.pi * np.asarray(cell.reciprocal, dtype=float)
    kpts_cart = (np.asarray(bp.kpoints, dtype=float) @ recip).tolist()
    labels = list(bp.labels)

    payload = json.dumps({"recip": recip.tolist(), "kpts": kpts_cart, "labels": labels})
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{margin:0;font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;flex-direction:column;height:100vh;overflow:hidden;}}
header{{padding:8px 14px;background:#1e293b;border-bottom:1px solid #334155;display:flex;justify-content:space-between;font-size:13px;}}
canvas{{flex:1;width:100%;display:block;}}
</style></head><body>
<header><strong>{title}</strong><span>Path: {bp.path}</span></header>
<canvas id="bzCanvas"></canvas>
<script>
{_CORE_3D_JS}
const DATA = {payload};
const scene = new OrbitScene3D(document.getElementById('bzCanvas'));
function loop() {{
  const canvas = scene.canvas, ctx = scene.ctx;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(200, rect.width), h = Math.max(200, rect.height);
  if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {{
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
  }}
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.fillStyle='#0b1120'; ctx.fillRect(0,0,w,h);
  const b = DATA.recip;
  const maxR = Math.max(1.0, Math.hypot(...b[0]), Math.hypot(...b[1]), Math.hypot(...b[2])) * 1.1;
  const scale = (Math.min(w,h)*0.36 / maxR) * scene.zoom;
  const center = [0,0,0];
  // Draw reciprocal unit cell centered at Gamma
  const half = [
    [-0.5*(b[0][0]+b[1][0]+b[2][0]), -0.5*(b[0][1]+b[1][1]+b[2][1]), -0.5*(b[0][2]+b[1][2]+b[2][2])]
  ];
  const o = half[0];
  const corners = [
    o,
    [o[0]+b[0][0],o[1]+b[0][1],o[2]+b[0][2]],
    [o[0]+b[1][0],o[1]+b[1][1],o[2]+b[1][2]],
    [o[0]+b[2][0],o[1]+b[2][1],o[2]+b[2][2]],
    [o[0]+b[0][0]+b[1][0],o[1]+b[0][1]+b[1][1],o[2]+b[0][2]+b[1][2]],
    [o[0]+b[0][0]+b[2][0],o[1]+b[0][1]+b[2][1],o[2]+b[0][2]+b[2][2]],
    [o[0]+b[1][0]+b[2][0],o[1]+b[1][1]+b[2][1],o[2]+b[1][2]+b[2][2]],
    [o[0]+b[0][0]+b[1][0]+b[2][0],o[1]+b[0][1]+b[1][1]+b[2][1],o[2]+b[0][2]+b[1][2]+b[2][2]]
  ].map(c => scene.project(c, center, scale, w, h));
  const edges = [[0,1],[0,2],[0,3],[1,4],[1,5],[2,4],[2,6],[3,5],[3,6],[4,7],[5,7],[6,7]];
  ctx.strokeStyle = 'rgba(148,163,184,0.45)'; ctx.lineWidth = 1.2;
  for (const [i,j] of edges) {{ ctx.beginPath(); ctx.moveTo(corners[i][0],corners[i][1]); ctx.lineTo(corners[j][0],corners[j][1]); ctx.stroke(); }}
  // Draw k-path
  ctx.strokeStyle = '#f43f5e'; ctx.lineWidth = 2.4; ctx.beginPath();
  DATA.kpts.forEach((kp, idx) => {{
    const p = scene.project(kp, center, scale, w, h);
    if (idx === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
  }});
  ctx.stroke();
  ctx.fillStyle = '#38bdf8'; ctx.font = 'bold 13px system-ui';
  DATA.kpts.forEach((kp, idx) => {{
    const lbl = DATA.labels[idx];
    if (lbl) {{
      const p = scene.project(kp, center, scale, w, h);
      ctx.beginPath(); ctx.arc(p[0], p[1], 4.5, 0, Math.PI*2); ctx.fill();
      ctx.fillText(lbl === 'G' ? 'Γ' : lbl, p[0]+7, p[1]-5);
    }}
  }});
  requestAnimationFrame(loop);
}}
loop();
</script></body></html>"""
    return HtmlViewer(html)
