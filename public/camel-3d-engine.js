/**
 * Camel Down — 3D Bactrian Camel WebGL Renderer & Gait Engine
 * Single shared offscreen WebGL context that renders:
 *  1) Cached transparent stationary 3D sprites for all 7 camel colors
 *  2) Live 60fps walking/pacing 3D animation frames for the moving camel
 */
(() => {
  'use strict';

  const v3Add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
  const v3Sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const v3Scale = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
  const v3Dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const v3Cross = (a, b) => [
    a[1]*b[2] - a[2]*b[1],
    a[2]*b[0] - a[0]*b[2],
    a[0]*b[1] - a[1]*b[0]
  ];
  const v3Len = (a) => Math.hypot(a[0], a[1], a[2]);
  const v3Norm = (a) => {
    const l = v3Len(a);
    return l > 1e-8 ? [a[0]/l, a[1]/l, a[2]/l] : [0, 1, 0];
  };
  const v3Lerp = (a, b, t) => [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t];
  const clamp = (x, lo, hi) => x < lo ? lo : (x > hi ? hi : x);
  const smoothstep = (e0, e1, x) => {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };

  function qIdentity() { return [0, 0, 0, 1]; }
  function qFromAxisAngle(ax, ay, az, rad) {
    const h = rad * 0.5, s = Math.sin(h);
    const l = Math.hypot(ax, ay, az) || 1;
    return [ax/l*s, ay/l*s, az/l*s, Math.cos(h)];
  }
  function qFromEuler(rx, ry, rz) {
    const cx = Math.cos(rx*0.5), sx = Math.sin(rx*0.5);
    const cy = Math.cos(ry*0.5), sy = Math.sin(ry*0.5);
    const cz = Math.cos(rz*0.5), sz = Math.sin(rz*0.5);
    return [
      sx*cy*cz + cx*sy*sz,
      cx*sy*cz - sx*cy*sz,
      cx*cy*sz - sx*sy*cz,
      cx*cy*cz + sx*sy*sz
    ];
  }
  function qMul(a, b) {
    const ax=a[0], ay=a[1], az=a[2], aw=a[3];
    const bx=b[0], by=b[1], bz=b[2], bw=b[3];
    return [
      aw*bx + ax*bw + ay*bz - az*by,
      aw*by - ax*bz + ay*bw + az*bx,
      aw*bz + ax*by - ay*bx + az*bw,
      aw*bw - ax*bx - ay*by - az*bz
    ];
  }
  function qFromTo(u, v) {
    const a = v3Norm(u), b = v3Norm(v);
    const d = v3Dot(a, b);
    if (d > 0.999999) return [0, 0, 0, 1];
    if (d < -0.999999) {
      let axis = v3Cross([0, 0, 1], a);
      if (v3Len(axis) < 1e-4) axis = v3Cross([1, 0, 0], a);
      return qFromAxisAngle(axis[0], axis[1], axis[2], Math.PI);
    }
    const c = v3Cross(a, b);
    const q = [c[0], c[1], c[2], 1 + d];
    const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0]/l, q[1]/l, q[2]/l, q[3]/l];
  }
  function qConj(q) { return [-q[0], -q[1], -q[2], q[3]]; }
  function qNorm(q) {
    const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0]/l, q[1]/l, q[2]/l, q[3]/l];
  }
  function qRotVec(q, p) {
    const qx=q[0], qy=q[1], qz=q[2], qw=q[3];
    const ix = qw*p[0] + qy*p[2] - qz*p[1];
    const iy = qw*p[1] + qz*p[0] - qx*p[2];
    const iz = qw*p[2] + qx*p[1] - qy*p[0];
    const iw = -qx*p[0] - qy*p[1] - qz*p[2];
    return [
      ix*qw + iw*-qx + iy*-qz - iz*-qy,
      iy*qw + iw*-qy + iz*-qx - ix*-qz,
      iz*qw + iw*-qz + ix*-qy - iy*-qx
    ];
  }

  function m4Identity() {
    const m = new Float32Array(16);
    m[0]=1; m[5]=1; m[10]=1; m[15]=1;
    return m;
  }
  function m4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      const b0=b[c*4], b1=b[c*4+1], b2=b[c*4+2], b3=b[c*4+3];
      o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
      o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
      o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
      o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
    }
    return o;
  }
  function m4FromRT(q, t) {
    const x=q[0], y=q[1], z=q[2], w=q[3];
    const x2=x+x, y2=y+y, z2=z+z;
    const xx=x*x2, xy=x*y2, xz=x*z2, yy=y*y2, yz=y*z2, zz=z*z2;
    const wx=w*x2, wy=w*y2, wz=w*z2;
    const m = new Float32Array(16);
    m[0]=1-(yy+zz); m[1]=xy+wz;     m[2]=xz-wy;     m[3]=0;
    m[4]=xy-wz;     m[5]=1-(xx+zz); m[6]=yz+wx;     m[7]=0;
    m[8]=xz+wy;     m[9]=yz-wx;     m[10]=1-(xx+yy);m[11]=0;
    m[12]=t[0];     m[13]=t[1];     m[14]=t[2];     m[15]=1;
    return m;
  }
  function m4Translate(x, y, z) {
    const m = m4Identity();
    m[12]=x; m[13]=y; m[14]=z;
    return m;
  }
  function m4Perspective(fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy * 0.5);
    const nf = 1 / (near - far);
    const m = new Float32Array(16);
    m[0] = f / aspect; m[5] = f;
    m[10] = (far + near) * nf; m[11] = -1;
    m[14] = 2 * far * near * nf;
    return m;
  }
  function m4LookAt(eye, target, up) {
    const z = v3Norm(v3Sub(eye, target));
    const x = v3Norm(v3Cross(up, z));
    const y = v3Cross(z, x);
    const m = new Float32Array(16);
    m[0]=x[0]; m[4]=x[1]; m[8]=x[2];   m[12]=-v3Dot(x, eye);
    m[1]=y[0]; m[5]=y[1]; m[9]=y[2];   m[13]=-v3Dot(y, eye);
    m[2]=z[0]; m[6]=z[1]; m[10]=z[2];  m[14]=-v3Dot(z, eye);
    m[3]=0;    m[7]=0;    m[11]=0;     m[15]=1;
    return m;
  }

  function hash3(x, y, z) {
    let n = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453123;
    return n - Math.floor(n);
  }
  function noise3(x, y, z) {
    const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
    const fx = x - ix, fy = y - iy, fz = z - iz;
    const ux = fx*fx*(3-2*fx), uy = fy*fy*(3-2*fy), uz = fz*fz*(3-2*fz);
    const c000 = hash3(ix, iy, iz),     c100 = hash3(ix+1, iy, iz);
    const c010 = hash3(ix, iy+1, iz),   c110 = hash3(ix+1, iy+1, iz);
    const c001 = hash3(ix, iy, iz+1),   c101 = hash3(ix+1, iy, iz+1);
    const c011 = hash3(ix, iy+1, iz+1), c111 = hash3(ix+1, iy+1, iz+1);
    const x00 = c000 + (c100 - c000)*ux, x10 = c010 + (c110 - c010)*ux;
    const x01 = c001 + (c101 - c001)*ux, x11 = c011 + (c111 - c011)*ux;
    const y0 = x00 + (x10 - x00)*uy, y1 = x01 + (x11 - x01)*uy;
    return y0 + (y1 - y0)*uz;
  }
  function fbm3(x, y, z) {
    return noise3(x, y, z)*0.55 + noise3(x*2.07+13.1, y*2.07+5.3, z*2.07)*0.30 + noise3(x*4.3+2.7, y*4.3+9.1, z*4.3)*0.15;
  }
  function mulberry32(seed) {
    return function() {
      seed |= 0; seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  // 28-Bone Anatomical Bactrian Camel Skeleton
  const BONE_DEF = [
    { name: 'root',        parent: -1, pos: [ 0.00, 1.18,  0.00] },
    { name: 'chest',       parent:  0, pos: [ 0.36, 1.24,  0.00] },
    { name: 'hump_front',  parent:  1, pos: [ 0.16, 1.56,  0.00] },
    { name: 'hump_rear',   parent:  0, pos: [-0.43, 1.54,  0.00] },
    { name: 'neck_base',   parent:  1, pos: [ 0.62, 1.16,  0.00] },
    { name: 'neck_mid',    parent:  4, pos: [ 0.94, 1.07,  0.00] },
    { name: 'neck_upper',  parent:  5, pos: [ 1.12, 1.46,  0.00] },
    { name: 'head',        parent:  6, pos: [ 1.22, 1.73,  0.00] },
    { name: 'beard',       parent:  5, pos: [ 0.92, 0.94,  0.00] },
    { name: 'tail_0',      parent:  0, pos: [-0.82, 1.32,  0.00] },
    { name: 'tail_1',      parent:  9, pos: [-0.99, 1.16,  0.00] },
    { name: 'tail_2',      parent: 10, pos: [-1.07, 0.92,  0.00] },
    { name: 'FL_upper',    parent:  1, pos: [ 0.45, 1.24, -0.22] },
    { name: 'FL_mid',      parent: 12, pos: [ 0.36, 0.90, -0.21] },
    { name: 'FL_lower',    parent: 13, pos: [ 0.43, 0.48, -0.19] },
    { name: 'FL_foot',     parent: 14, pos: [ 0.42, 0.11, -0.19] },
    { name: 'FR_upper',    parent:  1, pos: [ 0.45, 1.24,  0.22] },
    { name: 'FR_mid',      parent: 16, pos: [ 0.36, 0.90,  0.21] },
    { name: 'FR_lower',    parent: 17, pos: [ 0.43, 0.48,  0.19] },
    { name: 'FR_foot',     parent: 18, pos: [ 0.42, 0.11,  0.19] },
    { name: 'RL_upper',    parent:  0, pos: [-0.57, 1.23, -0.23] },
    { name: 'RL_mid',      parent: 20, pos: [-0.47, 0.89, -0.22] },
    { name: 'RL_lower',    parent: 21, pos: [-0.70, 0.50, -0.20] },
    { name: 'RL_foot',     parent: 22, pos: [-0.61, 0.11, -0.20] },
    { name: 'RR_upper',    parent:  0, pos: [-0.57, 1.23,  0.23] },
    { name: 'RR_mid',      parent: 24, pos: [-0.47, 0.89,  0.22] },
    { name: 'RR_lower',    parent: 25, pos: [-0.70, 0.50,  0.20] },
    { name: 'RR_foot',     parent: 26, pos: [-0.61, 0.11,  0.20] },
  ];
  const BONE_COUNT = BONE_DEF.length;
  const BONE_INDEX = {};
  BONE_DEF.forEach((b, i) => { BONE_INDEX[b.name] = i; });
  const REST_OFFSET = BONE_DEF.map(b => b.parent < 0 ? [...b.pos] : v3Sub(b.pos, BONE_DEF[b.parent].pos));
  const INV_BIND = BONE_DEF.map(b => m4Translate(-b.pos[0], -b.pos[1], -b.pos[2]));

  function createMeshBuilder() {
    const pos = [], col = [], joints = [], weights = [], idx = [];
    function addVertex(p, c, j, w) {
      const id = pos.length / 3;
      pos.push(p[0], p[1], p[2]);
      col.push(c[0], c[1], c[2], c[3] !== undefined ? c[3] : 1.0);
      let w0=w[0]||0, w1=w[1]||0, w2=w[2]||0, w3=w[3]||0;
      const sum = w0 + w1 + w2 + w3 || 1;
      joints.push(j[0]||0, j[1]||0, j[2]||0, j[3]||0);
      weights.push(w0/sum, w1/sum, w2/sum, w3/sum);
      return id;
    }
    function addTri(a, b, c) { idx.push(a, b, c); }
    function addQuad(a, b, c, d) { idx.push(a, b, c, a, c, d); }
    function stitchRings(rings, closeCapStart, closeCapEnd) {
      const nR = rings.length, nS = rings[0].length;
      for (let i = 0; i < nR - 1; i++) {
        const r0 = rings[i], r1 = rings[i+1];
        for (let j = 0; j < nS; j++) {
          const jn = (j + 1) % nS;
          addQuad(r0[j], r1[j], r1[jn], r0[jn]);
        }
      }
      if (closeCapStart !== undefined) {
        const r0 = rings[0];
        for (let j = 0; j < nS; j++) addTri(closeCapStart, r0[j], r0[(j+1)%nS]);
      }
      if (closeCapEnd !== undefined) {
        const rL = rings[nR - 1];
        for (let j = 0; j < nS; j++) addTri(closeCapEnd, rL[(j+1)%nS], rL[j]);
      }
    }
    function finalize() {
      const nV = pos.length / 3;
      const norm = new Float32Array(pos.length);
      for (let i = 0; i < idx.length; i += 3) {
        const i0 = idx[i]*3, i1 = idx[i+1]*3, i2 = idx[i+2]*3;
        const ax = pos[i1]-pos[i0], ay = pos[i1+1]-pos[i0+1], az = pos[i1+2]-pos[i0+2];
        const bx = pos[i2]-pos[i0], by = pos[i2+1]-pos[i0+1], bz = pos[i2+2]-pos[i0+2];
        const nx = ay*bz - az*by, ny = az*bx - ax*bz, nz = ax*by - ay*bx;
        norm[i0]+=nx; norm[i0+1]+=ny; norm[i0+2]+=nz;
        norm[i1]+=nx; norm[i1+1]+=ny; norm[i1+2]+=nz;
        norm[i2]+=nx; norm[i2+1]+=ny; norm[i2+2]+=nz;
      }
      for (let i = 0; i < nV; i++) {
        const k = i*3;
        const l = Math.hypot(norm[k], norm[k+1], norm[k+2]) || 1;
        norm[k]/=l; norm[k+1]/=l; norm[k+2]/=l;
      }
      return {
        positions: new Float32Array(pos),
        normals: norm,
        colors: new Float32Array(col),
        joints: new Uint8Array(joints),
        weights: new Float32Array(weights),
        indices: new Uint16Array(idx),
        indexCount: idx.length
      };
    }
    return { addVertex, addTri, addQuad, stitchRings, finalize };
  }

  function furColor(p, darkness=0, warmBoost=0) {
    const n = fbm3(p[0]*5.4, p[1]*5.4, p[2]*5.4);
    const n2 = fbm3(p[0]*14.0+4.2, p[1]*14.0, p[2]*14.0);
    let r = 0.67 + (n - 0.5)*0.16 + (n2 - 0.5)*0.08 + warmBoost*0.08;
    let g = 0.49 + (n - 0.5)*0.13 + (n2 - 0.5)*0.06 + warmBoost*0.05;
    let b = 0.28 + (n - 0.5)*0.09 + (n2 - 0.5)*0.04 + warmBoost*0.02;
    const topLight = smoothstep(0.80, 1.95, p[1]) * 0.08;
    r += topLight; g += topLight*0.84; b += topLight*0.58;
    const d = clamp(darkness, 0, 1);
    r = r * (1 - d) + 0.31 * d;
    g = g * (1 - d) + 0.20 * d;
    b = b * (1 - d) + 0.10 * d;
    return [clamp(r,0,1), clamp(g,0,1), clamp(b,0,1), 1.0];
  }

  function buildCamelMesh() {
    const mb = createMeshBuilder();
    const B = BONE_INDEX;
    const rng = mulberry32(20261229);

    const nX = 36, nAng = 26;
    const torsoRings = [];
    function evalTorsoPoint(u, theta) {
      const x = -0.88 + u * 1.63;
      const endRear = smoothstep(0.0, 0.14, u);
      const endFront = smoothstep(1.0, 0.84, u);
      const endScale = Math.pow(endRear * endFront, 0.40);
      const cy = 1.22 + 0.05 * Math.sin(u * Math.PI) - 0.03 * (1 - u);
      let rZ = (0.32 + 0.09 * Math.sin(u * Math.PI * 0.94) - 0.03 * Math.cos(u * Math.PI * 2.0)) * endScale;
      let rYTop = (0.31 + 0.035 * Math.sin(u * Math.PI)) * endScale;
      let rYBot = (0.36 + 0.075 * Math.sin(Math.pow(u, 0.82) * Math.PI)) * endScale;
      const brisket = Math.exp(-Math.pow((x - 0.36) / 0.35, 2)) * 0.085;
      const flankTuck = Math.exp(-Math.pow((x + 0.46) / 0.25, 2)) * 0.055;
      rYBot += brisket - flankTuck;
      const sinT = Math.sin(theta), cosT = Math.cos(theta);
      let yOff = sinT >= 0 ? sinT * rYTop : sinT * rYBot;
      let zOff = cosT * rZ;
      if (sinT < -0.45) yOff -= 0.032 * Math.pow((-sinT - 0.45) / 0.55, 1.4) * endScale;
      const dorsal = Math.pow(clamp((sinT - 0.02) / 0.98, 0, 1), 1.50);
      const df = (x - 0.16) / (x > 0.16 ? 0.25 : 0.20);
      const humpF = Math.exp(-Math.pow(Math.abs(df), 2.85)) * 0.61;
      const dr = (x + 0.44) / (x > -0.44 ? 0.21 : 0.24);
      const humpR = Math.exp(-Math.pow(Math.abs(dr), 2.85)) * 0.58;
      yOff += (humpF + humpR) * dorsal;
      const humpStrength = clamp((humpF + humpR) / 0.55, 0, 1);
      const tipPinch = Math.pow(clamp((sinT - 0.40) / 0.60, 0, 1), 1.35) * humpStrength;
      zOff *= (1.0 - 0.34 * tipPinch);
      const nWool = (fbm3(x * 4.8, (cy + yOff) * 4.8, zOff * 4.8) - 0.5) * 0.062;
      const woolMask = 0.60 + 0.40 * (1 - tipPinch * 0.25);
      const p = [x, cy + yOff + sinT * nWool * woolMask, zOff + cosT * nWool * woolMask];
      const humpCrown = Math.pow(clamp((p[1] - 1.76) / 0.34, 0, 1), 1.25) * humpStrength;
      const bellyShade = clamp((-sinT - 0.18) * 0.44, 0, 0.42);
      const saddleShade = Math.exp(-Math.pow((x + 0.13) / 0.13, 2)) * dorsal * 0.26;
      const c = furColor(p, humpCrown * 0.58 + bellyShade + saddleShade, dorsal * 0.42 - humpCrown * 0.35);
      const wChest = smoothstep(-0.10, 0.35, x);
      const wRoot = 1.0 - wChest;
      const wHF = clamp((humpF / 0.55) * Math.pow(clamp(sinT, 0, 1), 1.8), 0, 0.85);
      const wHR = clamp((humpR / 0.52) * Math.pow(clamp(sinT, 0, 1), 1.8), 0, 0.85);
      const baseScale = Math.max(0.15, 1.0 - wHF - wHR);
      return { p, c, j: [B.root, B.chest, B.hump_front, B.hump_rear], w: [wRoot * baseScale, wChest * baseScale, wHF, wHR] };
    }
    const rearCap = mb.addVertex([-0.90, 1.24, 0], furColor([-0.90, 1.24, 0], 0.16), [B.root,0,0,0], [1,0,0,0]);
    const frontCap = mb.addVertex([0.77, 1.21, 0], furColor([0.77, 1.21, 0], 0.10), [B.chest,B.neck_base,0,0], [0.65,0.35,0,0]);
    for (let i = 0; i < nX; i++) {
      const u = (i + 0.5) / nX;
      const ring = [];
      for (let j = 0; j < nAng; j++) {
        const v = evalTorsoPoint(u, (j / nAng) * Math.PI * 2);
        ring.push(mb.addVertex(v.p, v.c, v.j, v.w));
      }
      torsoRings.push(ring);
    }
    mb.stitchRings(torsoRings, rearCap, frontCap);

    // Neck + Mane/Beard
    const neckCtrl = [
      { p: [0.42, 1.24, 0], rx: 0.25, ry: 0.27, beard: 0.06 },
      { p: [0.64, 1.14, 0], rx: 0.22, ry: 0.25, beard: 0.28 },
      { p: [0.85, 1.07, 0], rx: 0.19, ry: 0.22, beard: 0.39 },
      { p: [1.02, 1.15, 0], rx: 0.170, ry: 0.20, beard: 0.34 },
      { p: [1.12, 1.34, 0], rx: 0.155, ry: 0.185, beard: 0.21 },
      { p: [1.18, 1.56, 0], rx: 0.146, ry: 0.170, beard: 0.11 },
      { p: [1.24, 1.74, 0], rx: 0.132, ry: 0.150, beard: 0.02 }
    ];
    function sampleSpline(pts, t) {
      const n = pts.length - 1;
      const ft = clamp(t, 0, 1) * n;
      const i = Math.min(Math.floor(ft), n - 1);
      const u = ft - i;
      const p0 = pts[Math.max(0, i-1)], p1 = pts[i], p2 = pts[i+1], p3 = pts[Math.min(n, i+2)];
      const u2 = u*u, u3 = u2*u;
      const cr = (a, b, c, d) => 0.5 * ((2*b) + (-a+c)*u + (2*a-5*b+4*c-d)*u2 + (-a+3*b-3*c+d)*u3);
      return {
        p: [cr(p0.p[0],p1.p[0],p2.p[0],p3.p[0]), cr(p0.p[1],p1.p[1],p2.p[1],p3.p[1]), cr(p0.p[2],p1.p[2],p2.p[2],p3.p[2])],
        rx: cr(p0.rx, p1.rx, p2.rx, p3.rx),
        ry: cr(p0.ry, p1.ry, p2.ry, p3.ry),
        beard: cr(p0.beard||0, p1.beard||0, p2.beard||0, p3.beard||0)
      };
    }
    const nNeck = 22, nNeckAng = 20;
    const neckRings = [];
    for (let i = 0; i <= nNeck; i++) {
      const t = i / nNeck;
      const s = sampleSpline(neckCtrl, t);
      const tan = v3Norm(v3Sub(sampleSpline(neckCtrl, Math.min(1, t + 0.02)).p, sampleSpline(neckCtrl, Math.max(0, t - 0.02)).p));
      const upN = v3Norm(v3Cross([0, 0, 1], tan));
      const ring = [];
      for (let j = 0; j < nNeckAng; j++) {
        const ang = (j / nNeckAng) * Math.PI * 2;
        const ca = Math.cos(ang), sa = Math.sin(ang);
        let radSide = s.rx, radUp = s.ry;
        const ventral = Math.pow(clamp(-sa, 0, 1), 1.45);
        const dorsalMane = Math.pow(clamp(sa, 0, 1), 2.0) * (0.055 * Math.sin(t * Math.PI));
        const flute = (0.5 + 0.5 * Math.sin(t * Math.PI * 10.0 + ca * 4.5)) * 0.042 * ventral;
        radSide *= (1.0 - ventral * 0.22);
        let pt = [
          s.p[0] + upN[0] * (sa * radUp + dorsalMane),
          s.p[1] + upN[1] * (sa * radUp + dorsalMane) - ventral * (s.beard + flute),
          s.p[2] + ca * radSide
        ];
        const fn = (fbm3(pt[0]*6.8, pt[1]*6.8, pt[2]*6.8) - 0.5) * (0.036 + ventral * 0.042);
        pt[0] += upN[0] * fn; pt[1] += upN[1] * fn - ventral * Math.abs(fn) * 0.35; pt[2] += ca * fn;
        const foldShade = smoothstep(0.05, 0.35, t) * smoothstep(0.65, 0.30, t) * clamp(sa, 0, 1) * 0.36;
        const c = furColor(pt, foldShade + (1 - ventral)*0.06, ventral * 0.32 + dorsalMane*2.8);
        const wChest = Math.max(0, 1 - t * 4.2);
        const wBase  = Math.exp(-Math.pow((t - 0.22)/0.22, 2));
        const wMid   = Math.exp(-Math.pow((t - 0.48)/0.22, 2));
        const wUp    = Math.exp(-Math.pow((t - 0.78)/0.22, 2));
        const wHead  = smoothstep(0.80, 1.0, t);
        const wBeard = ventral * smoothstep(0.06, 0.26, t) * smoothstep(0.82, 0.52, t) * 0.76;
        let jb, wb;
        if (wBeard > 0.08) { jb = [B.neck_base, B.neck_mid, B.neck_upper, B.beard]; wb = [wBase*(1-wBeard), wMid*(1-wBeard), wUp*(1-wBeard), wBeard]; }
        else if (t < 0.5)  { jb = [B.chest, B.neck_base, B.neck_mid, B.neck_upper]; wb = [wChest, wBase, wMid, wUp]; }
        else               { jb = [B.neck_base, B.neck_mid, B.neck_upper, B.head]; wb = [wBase, wMid, wUp, wHead]; }
        ring.push(mb.addVertex(pt, c, jb, wb));
      }
      neckRings.push(ring);
    }
    mb.stitchRings(neckRings);

    // Head + Eyes + Ears
    const headSlices = [
      [0.00, 1.06, 1.75, 0.09,  0.10,  0.10,  0.0],
      [0.14, 1.13, 1.79, 0.145, 0.145, 0.135, 0.0],
      [0.30, 1.24, 1.79, 0.160, 0.165, 0.158, 0.05],
      [0.44, 1.33, 1.77, 0.136, 0.132, 0.135, 0.25],
      [0.58, 1.41, 1.74, 0.100, 0.096, 0.102, 0.65],
      [0.74, 1.50, 1.72, 0.088, 0.086, 0.086, 0.90],
      [0.88, 1.57, 1.71, 0.074, 0.068, 0.070, 1.00],
      [1.00, 1.61, 1.71, 0.028, 0.026, 0.025, 1.00]
    ];
    const nHead = 18, nHeadAng = 20;
    const headRings = [];
    function sampleHeadSlice(t) {
      let i = 0;
      while (i < headSlices.length - 2 && t > headSlices[i+1][0]) i++;
      const a = headSlices[i], b = headSlices[i+1];
      const u = smoothstep(a[0], b[0], t);
      return {
        x: a[1]+(b[1]-a[1])*u, y: a[2]+(b[2]-a[2])*u,
        rZ: a[3]+(b[3]-a[3])*u, rTop: a[4]+(b[4]-a[4])*u, rBot: a[5]+(b[5]-a[5])*u,
        muz: a[6]+(b[6]-a[6])*u
      };
    }
    const headBackCap = mb.addVertex([1.04, 1.75, 0], furColor([1.04,1.75,0], 0.10), [B.head, B.neck_upper, 0, 0], [0.75, 0.25, 0, 0]);
    const noseTipCap  = mb.addVertex([1.622, 1.715, 0], [0.80, 0.71, 0.56, 0.40], [B.head, 0, 0, 0], [1, 0, 0, 0]);
    for (let i = 0; i < nHead; i++) {
      const t = (i + 0.5) / nHead;
      const sl = sampleHeadSlice(t);
      const ring = [];
      for (let j = 0; j < nHeadAng; j++) {
        const ang = (j / nHeadAng) * Math.PI * 2;
        const ca = Math.cos(ang), sa = Math.sin(ang);
        let yOff = sa >= 0 ? sa * sl.rTop : sa * sl.rBot;
        let zOff = ca * sl.rZ, xOff = 0;
        const browEnv = Math.exp(-Math.pow((t - 0.42)/0.075, 2));
        const browSide = Math.exp(-Math.pow((Math.abs(ca) - 0.70)/0.26, 2)) * clamp((sa - 0.20)/0.70, 0, 1);
        zOff += Math.sign(ca) * browEnv * browSide * 0.032;
        yOff += browEnv * browSide * 0.022;
        const crownEnv = Math.exp(-Math.pow((t - 0.28)/0.11, 2)) * Math.pow(clamp(sa, 0, 1), 2.2);
        yOff += crownEnv * 0.045;
        const smileEnv = Math.exp(-Math.pow((t - 0.80)/0.13, 2));
        const mouthLine = Math.exp(-Math.pow((sa + 0.20 - (t - 0.74)*0.48)/0.12, 2)) * (Math.abs(ca) > 0.30 ? 1 : 0.45);
        zOff *= (1.0 - smileEnv * mouthLine * 0.16);
        const nosEnv = Math.exp(-Math.pow((t - 0.77)/0.045, 2)) * Math.exp(-Math.pow((Math.abs(ca) - 0.62)/0.20, 2)) * Math.exp(-Math.pow((sa - 0.34)/0.22, 2));
        zOff *= (1.0 - nosEnv * 0.24);
        const fuzz = (fbm3((sl.x+xOff)*11, (sl.y+yOff)*11, zOff*11) - 0.5) * 0.020 * (1.0 - sl.muz * 0.72);
        const pt = [sl.x + xOff, sl.y + yOff + sa*fuzz, zOff + ca*fuzz];
        const baseC = furColor(pt, 0.05, crownEnv * 0.55);
        const cream = [0.84, 0.75, 0.60];
        const m = sl.muz;
        let r = baseC[0]*(1-m) + cream[0]*m, g = baseC[1]*(1-m) + cream[1]*m, b = baseC[2]*(1-m) + cream[2]*m;
        const accent = clamp(nosEnv * 0.78 + smileEnv * mouthLine * 0.58, 0, 0.82);
        r = r*(1-accent) + 0.16*accent; g = g*(1-accent) + 0.11*accent; b = b*(1-accent) + 0.08*accent;
        const wNeck = smoothstep(0.18, 0.0, t) * 0.45;
        ring.push(mb.addVertex(pt, [r, g, b, 1.0 - m*0.58], [B.head, B.neck_upper, 0, 0], [1 - wNeck, wNeck, 0, 0]));
      }
      headRings.push(ring);
    }
    mb.stitchRings(headRings, headBackCap, noseTipCap);

    for (const side of [-1, 1]) {
      const eyeCenter = [1.334, 1.792, side * 0.118];
      const eSeg = 10, eRing = 6, eRings = [];
      for (let i = 1; i < eRing; i++) {
        const phi = (i / eRing) * Math.PI;
        const ring = [];
        for (let j = 0; j < eSeg; j++) {
          const th = -(j / eSeg) * Math.PI * 2;
          const cp = Math.cos(phi);
          const ec = cp > 0.22 ? [0.60, 0.44, 0.27, 0.65] : (cp > -0.05 ? [0.12, 0.08, 0.05, 0.15] : [0.04, 0.03, 0.02, 0.0]);
          ring.push(mb.addVertex([
            eyeCenter[0] + Math.sin(phi)*Math.cos(th)*0.028,
            eyeCenter[1] + Math.cos(phi)*0.022,
            eyeCenter[2] + Math.sin(phi)*Math.sin(th)*0.023
          ], ec, [B.head,0,0,0], [1,0,0,0]));
        }
        eRings.push(ring);
      }
      const eTop = mb.addVertex([eyeCenter[0], eyeCenter[1]+0.022, eyeCenter[2]], [0.60, 0.44, 0.27, 0.65], [B.head,0,0,0], [1,0,0,0]);
      const eBot = mb.addVertex([eyeCenter[0], eyeCenter[1]-0.022, eyeCenter[2]], [0.04, 0.03, 0.02, 0.0], [B.head,0,0,0], [1,0,0,0]);
      mb.stitchRings(eRings, eTop, eBot);

      const earBase = [1.155, 1.875, side * 0.118];
      const earRings = [];
      for (let i = 0; i < 6; i++) {
        const u = i / 5;
        const rad = Math.sin(Math.pow(u, 0.62) * Math.PI * 0.86) * 0.050 + 0.010;
        const ring = [];
        for (let j = 0; j < 10; j++) {
          const ang = (j / 10) * Math.PI * 2;
          const lx = Math.cos(ang) * rad * 0.68, lz = Math.sin(ang) * rad;
          const cup = Math.cos(ang) > 0.2 ? -0.014 * Math.sin(u * Math.PI) : 0;
          const px = earBase[0] - u * 0.042 + lx + cup;
          const py = earBase[1] + u * 0.088 + Math.cos(ang)*0.008;
          const pz = earBase[2] + side * (u * 0.064) + lz * 0.72;
          const isInner = Math.cos(ang) > 0.22 && u > 0.18 && u < 0.85;
          ring.push(mb.addVertex([px, py, pz], isInner ? [0.46, 0.34, 0.24, 0.45] : furColor([px,py,pz], 0.06, 0.35), [B.head,0,0,0], [1,0,0,0]));
        }
        earRings.push(ring);
      }
      const earTip = mb.addVertex([earBase[0]-0.046, earBase[1]+0.094, earBase[2]+side*0.070], furColor(earBase, 0.10), [B.head,0,0,0], [1,0,0,0]);
      mb.stitchRings(earRings, undefined, earTip);
    }

    // 4 Anatomical Skinned Legs
    function buildLeg(isFront, side) {
      const prefix = (isFront ? 'F' : 'R') + (side < 0 ? 'L' : 'R');
      const bUp = B[prefix+'_upper'], bMid = B[prefix+'_mid'], bLow = B[prefix+'_lower'], bFt = B[prefix+'_foot'];
      const bTorso = isFront ? B.chest : B.root;
      const p0 = BONE_DEF[bUp].pos, p1 = BONE_DEF[bMid].pos, p2 = BONE_DEF[bLow].pos, p3 = BONE_DEF[bFt].pos;
      const p4 = [p3[0] + (isFront ? 0.055 : 0.045), 0.015, p3[2]];
      const legPts = isFront ? [
        { p: [p0[0]-0.05, p0[1]+0.10, p0[2]-side*0.12], rX: 0.14, rZ: 0.10, wool: 1.0 },
        { p: [p0[0]-0.01, p0[1]-0.03, p0[2]-side*0.02], rX: 0.19, rZ: 0.150, wool: 1.0 },
        { p: [p1[0]+0.02, p1[1]+0.02, p1[2]],           rX: 0.170,rZ: 0.142, wool: 1.0 },
        { p: [p1[0]+0.04, p1[1]-0.18, p1[2]],           rX: 0.140,rZ: 0.118, wool: 0.98},
        { p: [p2[0]+0.01, p2[1]+0.05, p2[2]],           rX: 0.072,rZ: 0.064, wool: 0.50},
        { p: [p2[0]+0.015,p2[1]-0.01, p2[2]],           rX: 0.076,rZ: 0.066, wool: 0.45},
        { p: [p2[0],      p2[1]-0.18, p2[2]],           rX: 0.056,rZ: 0.050, wool: 0.35},
        { p: [p3[0]-0.005,p3[1]+0.03, p3[2]],           rX: 0.060,rZ: 0.054, wool: 0.35},
        { p: [p3[0]+0.025,0.055,      p3[2]],           rX: 0.076,rZ: 0.068, wool: 0.30},
        { p: [p4[0]+0.01, 0.016,      p4[2]],           rX: 0.110,rZ: 0.088, wool: 0.25},
        { p: [p4[0]+0.01, 0.000,      p4[2]],           rX: 0.096,rZ: 0.078, wool: 0.20}
      ] : [
        { p: [p0[0]+0.04, p0[1]+0.10, p0[2]-side*0.12], rX: 0.14, rZ: 0.10, wool: 1.0 },
        { p: [p0[0]-0.01, p0[1]-0.05, p0[2]-side*0.02], rX: 0.205,rZ: 0.150, wool: 1.0 },
        { p: [p1[0]-0.03, p1[1]+0.01, p1[2]],           rX: 0.162,rZ: 0.126, wool: 0.95},
        { p: [(p1[0]+p2[0])*0.5, (p1[1]+p2[1])*0.5, p1[2]], rX: 0.112, rZ: 0.090, wool: 0.80 },
        { p: [p2[0]-0.015,p2[1]+0.01, p2[2]],           rX: 0.078,rZ: 0.062, wool: 0.50},
        { p: [(p2[0]+p3[0])*0.5, (p2[1]+p3[1])*0.5, p2[2]], rX: 0.056, rZ: 0.050, wool: 0.35 },
        { p: [p3[0]-0.005,p3[1]+0.03, p3[2]],           rX: 0.060,rZ: 0.054, wool: 0.35},
        { p: [p3[0]+0.022,0.055,      p3[2]],           rX: 0.075,rZ: 0.067, wool: 0.30},
        { p: [p4[0]+0.01, 0.016,      p4[2]],           rX: 0.106,rZ: 0.086, wool: 0.25},
        { p: [p4[0]+0.01, 0.000,      p4[2]],           rX: 0.092,rZ: 0.076, wool: 0.20}
      ];
      const nL = 22, nAngL = 12, rings = [];
      function sampleLeg(t) {
        const n = legPts.length - 1, ft = clamp(t, 0, 1) * n;
        const i = Math.min(Math.floor(ft), n - 1), u = ft - i;
        const a = legPts[i], b = legPts[i+1];
        return { p: v3Lerp(a.p, b.p, u), rX: a.rX+(b.rX-a.rX)*u, rZ: a.rZ+(b.rZ-a.rZ)*u, wool: a.wool+(b.wool-a.wool)*u };
      }
      for (let i = 0; i <= nL; i++) {
        const sl = sampleLeg(i / nL);
        const y = sl.p[1], ring = [];
        for (let j = 0; j < nAngL; j++) {
          const ang = (j / nAngL) * Math.PI * 2;
          const ca = Math.cos(ang), sa = Math.sin(ang);
          let rX = sl.rX, rZ = sl.rZ;
          const isFoot = smoothstep(0.11, 0.02, y);
          rX *= (1.0 - isFoot * Math.exp(-Math.pow(sa / 0.25, 2)) * clamp(ca, 0, 1) * 0.22);
          const fn = (fbm3(sl.p[0]*8 + ca*2, y*8, sl.p[2]*8 + sa*2) - 0.5) * 0.036 * sl.wool;
          const px = sl.p[0] + ca * (rX + fn) + isFoot * clamp(ca, 0, 1) * 0.024;
          const pz = sl.p[2] + sa * (rZ + fn);
          const isNail = isFoot > 0.68 && ca > 0.76 && Math.abs(sa) > 0.18 && Math.abs(sa) < 0.66 && y < 0.038;
          const c = isNail ? [0.24, 0.17, 0.11, 0.10] : furColor([px, y, pz], smoothstep(0.56, 0.08, y)*0.22 + smoothstep(0.055, 0.0, y)*0.22, sl.wool*0.20);
          if (!isNail) c[3] = 0.28 + sl.wool * 0.72;
          const y0 = p0[1], y1 = p1[1], y2 = p2[1], y3 = p3[1];
          let jb, wb;
          if (y > y1) {
            const uTop = smoothstep(y0 - 0.05, y0 + 0.10, y), uMid = smoothstep(y0 - 0.08, y1, y);
            jb = [bTorso, bUp, bMid, 0]; wb = [uTop * 0.75, Math.max(0.05, 1 - uTop*0.75 - uMid*0.45), uMid * 0.45, 0];
          } else if (y > y2) {
            const u = smoothstep(y1 + 0.05, y2 - 0.04, y);
            jb = [bUp, bMid, bLow, 0]; wb = [Math.max(0, 0.35*(1-u*2)), 1 - u*0.65, u*0.65, 0];
          } else if (y > y3) {
            const u = smoothstep(y2 + 0.05, y3 - 0.02, y);
            jb = [bMid, bLow, bFt, 0]; wb = [Math.max(0, 0.3*(1-u*2.2)), 1 - u*0.55, u*0.55, 0];
          } else {
            const u = smoothstep(y3 + 0.04, y3 - 0.04, y);
            jb = [bLow, bFt, 0, 0]; wb = [1 - u, u, 0, 0];
          }
          ring.push(mb.addVertex([px, y, pz], c, jb, wb));
        }
        rings.push(ring);
      }
      const soleCap = mb.addVertex([p4[0]+0.01, 0.000, p4[2]], [0.22, 0.16, 0.11, 0.15], [bFt,0,0,0], [1,0,0,0]);
      rings.reverse();
      mb.stitchRings(rings, soleCap, undefined);
    }
    buildLeg(true, -1); buildLeg(true, 1);
    buildLeg(false, -1); buildLeg(false, 1);

    // Tail
    const tailPts = [
      { p: [-0.80, 1.33, 0], r: 0.078 }, { p: [-0.91, 1.26, 0], r: 0.056 },
      { p: [-1.00, 1.15, 0], r: 0.048 }, { p: [-1.05, 0.98, 0], r: 0.054 },
      { p: [-1.09, 0.80, 0], r: 0.068 }, { p: [-1.11, 0.68, 0], r: 0.025 }
    ];
    const tailRings = [];
    for (let i = 0; i <= 12; i++) {
      const t = i / 12, ft = t * (tailPts.length - 1), k = Math.min(Math.floor(ft), tailPts.length - 2), u = ft - k;
      const cPos = v3Lerp(tailPts[k].p, tailPts[k+1].p, u);
      const rad = tailPts[k].r + (tailPts[k+1].r - tailPts[k].r)*u;
      const tan = v3Norm(v3Sub(tailPts[k+1].p, tailPts[k].p)), upN = v3Norm(v3Cross([0,0,1], tan));
      const ring = [];
      for (let j = 0; j < 8; j++) {
        const ang = (j / 8) * Math.PI * 2, ca = Math.cos(ang), sa = Math.sin(ang);
        const pt = [cPos[0]+upN[0]*sa*rad, cPos[1]+upN[1]*sa*rad, cPos[2]+ca*rad];
        const w0 = Math.max(0, 1 - t*2.2), w1 = Math.exp(-Math.pow((t - 0.50)/0.28, 2)), w2 = smoothstep(0.52, 0.95, t);
        ring.push(mb.addVertex(pt, furColor(pt, smoothstep(0.50, 0.95, t)*0.60), [B.tail_0, B.tail_1, B.tail_2, 0], [w0, w1, w2, 0]));
      }
      tailRings.push(ring);
    }
    const tailTip = mb.addVertex([-1.12, 0.64, 0], furColor([-1.12,0.64,0], 0.68), [B.tail_2,0,0,0], [1,0,0,0]);
    mb.stitchRings(tailRings, undefined, tailTip);

    // Shaggy winter fur locks along beard, humps & forelegs
    function addPlushLock(base, dir, len, rad, jb, wb, darkTip=0.15, warm=0.25) {
      const d = v3Norm(dir);
      const ref = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const uAx = v3Norm(v3Cross(d, ref)), vAx = v3Cross(uAx, d);
      const r0 = [], r1 = [], r2 = [];
      const p1 = v3Add(base, v3Scale(d, len * 0.38));
      const p2 = v3Add(base, v3Scale(d, len * 0.74)); p2[1] -= len * 0.05;
      const tipPos = v3Add(base, v3Scale(d, len)); tipPos[1] -= len * 0.09;
      const c0 = furColor(base, 0.16, warm*0.3), c1 = furColor(p1, darkTip*0.45, warm*0.85), c2 = furColor(p2, darkTip*0.85, warm*0.65), cT = furColor(tipPos, darkTip, warm*0.4);
      for (let s = 0; s < 5; s++) {
        const a = (s / 5) * Math.PI * 2;
        const dirR = v3Add(v3Scale(uAx, Math.cos(a)), v3Scale(vAx, Math.sin(a)));
        r0.push(mb.addVertex(v3Add(base, v3Scale(dirR, rad)), c0, jb, wb));
        r1.push(mb.addVertex(v3Add(p1, v3Scale(dirR, rad*0.82)), c1, jb, wb));
        r2.push(mb.addVertex(v3Add(p2, v3Scale(dirR, rad*0.42)), c2, jb, wb));
      }
      mb.stitchRings([r0, r1, r2], undefined, mb.addVertex(tipPos, cT, jb, wb));
    }
    for (let i = 0; i < 28; i++) {
      const t = 0.10 + (i / 28) * 0.56;
      const s = sampleSpline(neckCtrl, clamp(t, 0.08, 0.68));
      const zFrac = (rng() - 0.5) * 2;
      const base = [s.p[0] + (rng()-0.5)*0.04, s.p[1] - s.ry*0.78 - s.beard*(0.58 + rng()*0.26), zFrac * s.rx * 0.52];
      const len = (0.14 + rng()*0.09) * (0.72 + 0.45 * Math.sin(t * Math.PI));
      const wBeard = 0.68 + 0.28 * Math.sin(t * Math.PI);
      addPlushLock(base, [0.10 + (rng()-0.5)*0.12, -1.0, zFrac * 0.10], len, 0.048,
        [B.beard, B.neck_mid, B.neck_base, 0], [wBeard, (1-wBeard)*0.65, (1-wBeard)*0.35, 0], 0.12, 0.50);
    }
    const humps = [{ cx: 0.16, cy: 2.09, bone: B.hump_front, boneP: B.chest }, { cx: -0.44, cy: 2.06, bone: B.hump_rear, boneP: B.root }];
    for (const h of humps) {
      for (let i = 0; i < 12; i++) {
        const ang = (i / 12) * Math.PI * 2 + rng() * 0.25;
        const rad = 0.04 + rng() * 0.05;
        addPlushLock([h.cx + Math.cos(ang)*rad*1.15, h.cy - rad*0.25, Math.sin(ang)*rad*0.72],
          [Math.cos(ang)*0.52, -0.78, Math.sin(ang)*0.45], 0.16 + rng()*0.05, 0.050,
          [h.bone, h.boneP, 0, 0], [0.88, 0.12, 0, 0], 0.52, 0.15);
      }
    }
    return mb.finalize();
  }

  // Analytical 2-Bone IK & Lateral Gait
  function solve2BoneIKXY(A, C, L1, L2, bendSign) {
    const dx = C[0] - A[0], dy = C[1] - A[1];
    let d = clamp(Math.hypot(dx, dy), Math.abs(L1 - L2) + 0.02, (L1 + L2) * 0.994);
    const cosA = clamp((L1*L1 + d*d - L2*L2) / (2 * L1 * d), -1, 1);
    const sinA = Math.sqrt(Math.max(0, 1 - cosA*cosA));
    const ux = dx / (Math.hypot(dx, dy) || 1), uy = dy / (Math.hypot(dx, dy) || 1);
    const px = -uy * bendSign, py = ux * bendSign;
    return [A[0] + (ux * cosA + px * sinA) * L1, A[1] + (uy * cosA + py * sinA) * L1, A[2]];
  }

  const LEG_SPECS = [
    { id: 'FL', isFront: true,  side: -1, bUp: 12, bMid: 13, bLow: 14, bFt: 15, bend:  1 },
    { id: 'FR', isFront: true,  side:  1, bUp: 16, bMid: 17, bLow: 18, bFt: 19, bend:  1 },
    { id: 'RL', isFront: false, side: -1, bUp: 20, bMid: 21, bLow: 22, bFt: 23, bend: -1 },
    { id: 'RR', isFront: false, side:  1, bUp: 24, bMid: 25, bLow: 26, bFt: 27, bend: -1 },
  ].map(s => {
    const pUp = BONE_DEF[s.bUp].pos, pMid = BONE_DEF[s.bMid].pos;
    const pLow = BONE_DEF[s.bLow].pos, pFt = BONE_DEF[s.bFt].pos;
    return {
      ...s, pUp, pMid, pLow, pFt,
      vUpMid: v3Sub(pMid, pUp), vMidLow: v3Sub(pLow, pMid), vLowFt: v3Sub(pFt, pLow),
      L1: Math.hypot(pLow[0]-pMid[0], pLow[1]-pMid[1]),
      L2: Math.hypot(pFt[0]-pLow[0],  pFt[1]-pLow[1])
    };
  });

  function evaluateCamelPose(gait, phase, elapsedSec) {
    const localRot = new Array(BONE_COUNT);
    const localPos = new Array(BONE_COUNT);
    for (let i = 0; i < BONE_COUNT; i++) {
      localRot[i] = qIdentity();
      localPos[i] = [...REST_OFFSET[i]];
    }
    const tau = Math.PI * 2;
    const isIdle = (gait === 'idle');
    const isPace = (gait === 'pace');
    const phases = isPace
      ? { RL: 0.00, FL: 0.06, RR: 0.50, FR: 0.56 }
      : { RL: 0.00, FL: 0.22, RR: 0.50, FR: 0.72 };
    const duty = isPace ? 0.54 : 0.64;
    const strideLen = isIdle ? 0.0 : (isPace ? 0.72 : 0.54);
    const liftH = isIdle ? 0.0 : (isPace ? 0.22 : 0.15);
    const pAng = phase * tau;

    let bodyY = 0, bodyRoll = 0, bodyPitch = 0, bodyYaw = 0, bodyZ = 0;
    if (!isIdle) {
      bodyY = -Math.cos(pAng * 2.0 + 0.35) * (isPace ? 0.040 : 0.026) - 0.012;
      bodyRoll = Math.sin(pAng + 0.3) * (isPace ? 0.052 : 0.028);
      bodyZ = -Math.sin(pAng + 0.3) * (isPace ? 0.032 : 0.016);
      bodyPitch = Math.sin(pAng * 2.0 - 0.6) * (isPace ? 0.028 : 0.016);
      bodyYaw = Math.cos(pAng) * (isPace ? 0.040 : 0.022);
    }

    localPos[0] = [REST_OFFSET[0][0], REST_OFFSET[0][1] + bodyY, REST_OFFSET[0][2] + bodyZ];
    localRot[0] = qFromEuler(bodyRoll, bodyYaw, bodyPitch);
    localRot[1] = qFromEuler(-bodyRoll * 0.35, -bodyYaw * 0.55, isIdle ? 0 : Math.cos(pAng*2)*0.015);

    const jiggle = isIdle ? 0 : (isPace ? 1.05 : 0.6);
    localRot[2] = qFromEuler(Math.sin(pAng - 0.8) * 0.060 * jiggle, 0, Math.cos(pAng*2 - 0.9) * 0.028 * jiggle);
    localRot[3] = qFromEuler(Math.sin(pAng - 1.1) * 0.065 * jiggle, 0, Math.cos(pAng*2 - 1.1) * 0.030 * jiggle);

    const lookYaw = isIdle ? 0 : Math.sin(pAng) * (isPace ? 0.048 : 0.03);
    const neckBob = isIdle ? 0 : Math.sin(pAng * 2.0 - 0.7) * (isPace ? 0.068 : 0.045);
    localRot[4] = qFromEuler(0, lookYaw * 0.28, -neckBob * 0.55);
    localRot[5] = qFromEuler(0, lookYaw * 0.32,  neckBob * 0.40);
    localRot[6] = qFromEuler(0, lookYaw * 0.25,  neckBob * 0.38);
    localRot[7] = qFromEuler(0, lookYaw * 0.35, isIdle ? 0 : -neckBob * 0.45);
    localRot[8] = qFromEuler(isIdle ? 0 : Math.sin(pAng - 0.9)*0.12, 0, isIdle ? 0 : Math.sin(pAng*2 - 1.3)*0.11);

    const tailBase = isIdle ? 0 : Math.sin(pAng - 0.5) * (isPace ? 0.24 : 0.15);
    const tailLift = isIdle ? 0 : Math.sin(pAng * 2.0) * 0.05;
    localRot[9]  = qFromEuler(tailBase, 0, tailLift);
    localRot[10] = qFromEuler(tailBase * 0.75, 0, tailLift * 0.5);
    localRot[11] = qFromEuler(tailBase * 0.65, 0, -0.04);

    const worldPos = new Array(BONE_COUNT);
    const worldRot = new Array(BONE_COUNT);
    for (let i = 0; i <= 11; i++) {
      const p = BONE_DEF[i].parent;
      if (p < 0) { worldPos[i] = [...localPos[i]]; worldRot[i] = [...localRot[i]]; }
      else {
        worldPos[i] = v3Add(worldPos[p], qRotVec(worldRot[p], localPos[i]));
        worldRot[i] = qNorm(qMul(worldRot[p], localRot[i]));
      }
    }

    for (const leg of LEG_SPECS) {
      const parentIdx = BONE_DEF[leg.bUp].parent;
      const pWorld = worldPos[parentIdx], rWorld = worldRot[parentIdx];
      const rWorldInv = qConj(rWorld);
      const upWorld = v3Add(pWorld, qRotVec(rWorld, REST_OFFSET[leg.bUp]));

      let u = (phase + phases[leg.id]) % 1.0;
      if (u < 0) u += 1.0;
      let footXOff = 0, footYOff = 0, footPitch = 0, upperSwing = 0;

      if (!isIdle) {
        if (u < duty) {
          const s = u / duty;
          footXOff = (0.5 - s) * strideLen;
          footPitch = (s > 0.82 ? -smoothstep(0.82, 1.0, s)*0.24 : 0) + (s < 0.14 ? smoothstep(0.14, 0.0, s)*0.14 : 0);
          upperSwing = (0.5 - s) * (leg.isFront ? 0.24 : 0.28);
        } else {
          const s = (u - duty) / (1.0 - duty);
          const sEase = s - Math.sin(s * tau) / (tau * 1.15);
          footXOff = (-0.5 + sEase) * strideLen;
          footYOff = Math.pow(Math.sin(s * Math.PI), 1.35) * liftH;
          footPitch = -Math.sin(s * Math.PI) * 0.44 + smoothstep(0.70, 1.0, s) * 0.16;
          upperSwing = (-0.5 + sEase) * (leg.isFront ? 0.24 : 0.28);
        }
      }

      const targetFt = [leg.pFt[0] + footXOff, leg.pFt[1] + footYOff, leg.pFt[2]];
      const midWorld = v3Add(upWorld, qRotVec(qFromEuler(0, 0, upperSwing), leg.vUpMid));
      const lowWorld = solve2BoneIKXY(midWorld, targetFt, leg.L1, leg.L2, leg.bend);
      const ftWorld = v3Add(lowWorld, v3Scale(v3Norm(v3Sub(targetFt, lowWorld)), leg.L2));

      const qUpW = qFromTo(leg.vUpMid, v3Sub(midWorld, upWorld));
      localRot[leg.bUp] = qNorm(qMul(rWorldInv, qUpW));
      const qMidW = qFromTo(leg.vMidLow, v3Sub(lowWorld, midWorld));
      localRot[leg.bMid] = qNorm(qMul(qConj(qUpW), qMidW));
      const qLowW = qFromTo(leg.vLowFt, v3Sub(ftWorld, lowWorld));
      localRot[leg.bLow] = qNorm(qMul(qConj(qMidW), qLowW));
      localRot[leg.bFt] = qNorm(qMul(qConj(qLowW), qFromEuler(0, 0, footPitch)));
    }

    const worldMats = new Array(BONE_COUNT);
    const skinRows = new Float32Array(BONE_COUNT * 12);
    for (let i = 0; i < BONE_COUNT; i++) {
      const p = BONE_DEF[i].parent;
      const localM = m4FromRT(localRot[i], localPos[i]);
      worldMats[i] = p < 0 ? localM : m4Mul(worldMats[p], localM);
      const sm = m4Mul(worldMats[i], INV_BIND[i]);
      const o = i * 12;
      skinRows[o+0]=sm[0]; skinRows[o+1]=sm[4]; skinRows[o+2]=sm[8];  skinRows[o+3]=sm[12];
      skinRows[o+4]=sm[1]; skinRows[o+5]=sm[5]; skinRows[o+6]=sm[9];  skinRows[o+7]=sm[13];
      skinRows[o+8]=sm[2]; skinRows[o+9]=sm[6]; skinRows[o+10]=sm[10];skinRows[o+11]=sm[14];
    }
    return skinRows;
  }

  // Color Palettes for all 7 Camel Down camels (sRGB target coat + rim light)
  const CAMEL_PALETTES = {
    blue:   { coat: [0.22, 0.50, 0.98], rim: [0.65, 0.85, 1.25], strength: 0.94 },
    green:  { coat: [0.16, 0.74, 0.34], rim: [0.65, 1.15, 0.72], strength: 0.94 },
    yellow: { coat: [0.98, 0.78, 0.14], rim: [1.30, 1.12, 0.55], strength: 0.90 },
    red:    { coat: [0.92, 0.22, 0.20], rim: [1.25, 0.65, 0.55], strength: 0.94 },
    purple: { coat: [0.66, 0.26, 0.96], rim: [1.05, 0.72, 1.30], strength: 0.94 },
    black:  { coat: [0.16, 0.19, 0.24], rim: [0.85, 0.92, 1.08], strength: 0.96 },
    white:  { coat: [0.96, 0.97, 1.00], rim: [1.15, 1.18, 1.25], strength: 0.92 }
  };

  // Transparent WebGL Shaders with Color Tinting + Wool Bump + ACES Tone Mapping
  const VS_SRC = `
    precision highp float;
    attribute vec3 aPos;
    attribute vec3 aNorm;
    attribute vec4 aCol;
    attribute vec4 aJoints;
    attribute vec4 aWeights;
    uniform vec4 uBones[${BONE_COUNT * 3}];
    uniform mat4 uVP;
    varying vec3 vWorldPos;
    varying vec3 vObjPos;
    varying vec3 vNorm;
    varying vec4 vCol;
    void main() {
      int j0 = int(aJoints.x + 0.5) * 3;
      int j1 = int(aJoints.y + 0.5) * 3;
      int j2 = int(aJoints.z + 0.5) * 3;
      int j3 = int(aJoints.w + 0.5) * 3;
      vec4 r0 = uBones[j0]*aWeights.x + uBones[j1]*aWeights.y + uBones[j2]*aWeights.z + uBones[j3]*aWeights.w;
      vec4 r1 = uBones[j0+1]*aWeights.x + uBones[j1+1]*aWeights.y + uBones[j2+1]*aWeights.z + uBones[j3+1]*aWeights.w;
      vec4 r2 = uBones[j0+2]*aWeights.x + uBones[j1+2]*aWeights.y + uBones[j2+2]*aWeights.z + uBones[j3+2]*aWeights.w;
      vec4 p4 = vec4(aPos, 1.0);
      vec3 sp = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
      vec3 sn = normalize(vec3(dot(r0.xyz, aNorm), dot(r1.xyz, aNorm), dot(r2.xyz, aNorm)));
      vWorldPos = sp;
      vObjPos = aPos;
      vNorm = sn;
      vCol = aCol;
      gl_Position = uVP * vec4(sp, 1.0);
    }
  `;

  const FS_SRC = `
    precision highp float;
    varying vec3 vWorldPos;
    varying vec3 vObjPos;
    varying vec3 vNorm;
    varying vec4 vCol;
    uniform vec3 uCamPos;
    uniform vec3 uSunDir;
    uniform vec3 uCoatColor;
    uniform vec3 uRimColor;
    uniform float uTintStrength;

    vec3 acesTone(vec3 x) {
      return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    }
    float hash31(vec3 p) {
      p = fract(p * 0.1031);
      p += dot(p, p.yzx + 33.33);
      return fract((p.x + p.y) * p.z);
    }
    float vnoise(vec3 x) {
      vec3 i = floor(x), f = fract(x);
      f = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(mix(hash31(i+vec3(0,0,0)), hash31(i+vec3(1,0,0)), f.x),
            mix(hash31(i+vec3(0,1,0)), hash31(i+vec3(1,1,0)), f.x), f.y),
        mix(mix(hash31(i+vec3(0,0,1)), hash31(i+vec3(1,0,1)), f.x),
            mix(hash31(i+vec3(0,1,1)), hash31(i+vec3(1,1,1)), f.x), f.y), f.z);
    }
    void main() {
      vec3 N = normalize(vNorm);
      vec3 V = normalize(uCamPos - vWorldPos);
      vec3 L = normalize(uSunDir);
      float furAmt = vCol.a;

      // Preserve natural dark glossy eyes & hooves while tinting the woolly coat!
      vec3 rawLin = pow(max(vCol.rgb, vec3(0.001)), vec3(2.2));
      float luma = dot(vCol.rgb, vec3(0.299, 0.587, 0.114));
      float shadeMod = clamp(luma / 0.54, 0.42, 1.38);
      vec3 coatLin = pow(max(uCoatColor, vec3(0.002)), vec3(2.2)) * shadeMod;
      float coatMask = smoothstep(0.16, 0.40, furAmt) * uTintStrength;
      vec3 albedo = mix(rawLin, coatLin, coatMask);

      // Multi-scale procedural winter wool curls & bump mapping
      vec3 fp = vObjPos * vec3(18.0, 10.5, 18.0);
      float n1 = vnoise(fp);
      float n2 = vnoise(fp * 2.4 + vec3(4.1, 1.7, 9.2));
      float woolTex = n1 * 0.60 + n2 * 0.40;
      vec3 bump = vec3(
        vnoise(fp + vec3(0.22, 0.0, 0.0)) - n1,
        vnoise(fp + vec3(0.0, 0.22, 0.0)) - n1,
        vnoise(fp + vec3(0.0, 0.0, 0.22)) - n1
      ) * 1.75 * furAmt;
      N = normalize(N + bump);
      albedo *= mix(1.0, 0.64 + woolTex * 0.62, furAmt);

      float ndl = dot(N, L);
      float wrap = mix(0.10, 0.42, furAmt);
      float diff = clamp((ndl + wrap) / (1.0 + wrap), 0.0, 1.0);

      vec3 sunCol = vec3(1.92, 1.82, 1.66);
      vec3 skyCol = vec3(0.42, 0.50, 0.62);
      vec3 groundCol = vec3(0.36, 0.30, 0.24);
      vec3 ambient = mix(groundCol, skyCol, N.y * 0.5 + 0.5) * 0.72;

      float ndv = clamp(dot(N, V), 0.0, 1.0);
      float fresnel = pow(1.0 - ndv, 2.5);
      vec3 rim = uRimColor * fresnel * mix(0.12, 0.75, furAmt);

      vec3 H = normalize(L + V);
      float isEye = step(furAmt, 0.08);
      float spec = pow(clamp(dot(N, H), 0.0, 1.0), mix(16.0, 110.0, isEye)) * mix(0.08, 1.35, isEye);

      float ao = 0.76 + 0.24 * smoothstep(0.0, 0.55, vWorldPos.y);
      vec3 color = albedo * (ambient * ao + sunCol * diff) + rim + sunCol * spec * 0.55;
      color = acesTone(color * 0.96);
      color = pow(color, vec3(1.0 / 2.2));
      gl_FragColor = vec4(color, 1.0);
    }
  `;

  // Shared offscreen WebGL instance
  const W = 240, H = 156;
  const glCanvas = document.createElement('canvas');
  glCanvas.width = W;
  glCanvas.height = H;
  const gl = glCanvas.getContext('webgl', {
    antialias: true,
    alpha: true,
    premultipliedAlpha: false,
    preserveDrawingBuffer: true
  });

  if (!gl) {
    window.Camel3DEngine = { isReady: () => false };
    return;
  }

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error('Camel3D shader error:', gl.getShaderInfoLog(s));
      return null;
    }
    return s;
  }
  const prog = gl.createProgram();
  const vs = compileShader(gl.VERTEX_SHADER, VS_SRC);
  const fs = compileShader(gl.FRAGMENT_SHADER, FS_SRC);
  if (!vs || !fs) {
    window.Camel3DEngine = { isReady: () => false };
    return;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    console.error('Camel3D link error:', gl.getProgramInfoLog(prog));
    window.Camel3DEngine = { isReady: () => false };
    return;
  }

  const mesh = buildCamelMesh();
  function makeBuf(data, target = gl.ARRAY_BUFFER) {
    const b = gl.createBuffer();
    gl.bindBuffer(target, b);
    gl.bufferData(target, data, gl.STATIC_DRAW);
    return b;
  }
  const bufs = {
    pos: makeBuf(mesh.positions),
    norm: makeBuf(mesh.normals),
    col: makeBuf(mesh.colors),
    jnt: makeBuf(mesh.joints),
    wgt: makeBuf(mesh.weights),
    idx: makeBuf(mesh.indices, gl.ELEMENT_ARRAY_BUFFER)
  };

  function bindAttr(name, buf, size, type = gl.FLOAT) {
    const loc = gl.getAttribLocation(prog, name);
    if (loc < 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, type, false, 0, 0);
  }

  const uVP = gl.getUniformLocation(prog, 'uVP');
  const uCamPos = gl.getUniformLocation(prog, 'uCamPos');
  const uSunDir = gl.getUniformLocation(prog, 'uSunDir');
  const uCoatColor = gl.getUniformLocation(prog, 'uCoatColor');
  const uRimColor = gl.getUniformLocation(prog, 'uRimColor');
  const uTintStrength = gl.getUniformLocation(prog, 'uTintStrength');
  const uBones = gl.getUniformLocation(prog, 'uBones');

  const sunDir = v3Norm([0.55, 0.62, 0.56]);
  // Crisp side-3/4 camera framing the full Bactrian camel cleanly inside 240x156
  const yaw = 0.16, pitch = 0.11, dist = 3.65;
  const target = [0.22, 1.07, 0.0];
  const camPos = [
    target[0] + Math.sin(yaw) * Math.cos(pitch) * dist,
    target[1] + Math.sin(pitch) * dist,
    target[2] + Math.cos(yaw) * Math.cos(pitch) * dist
  ];
  const proj = m4Perspective(35 * Math.PI / 180, W / H, 0.1, 40.0);
  const view = m4LookAt(camPos, target, [0, 1, 0]);
  const vp = m4Mul(proj, view);

  const idleSkinRows = evaluateCamelPose('idle', 0, 0);

  function drawCamel(colorName, skinRows) {
    const pal = CAMEL_PALETTES[colorName] || CAMEL_PALETTES.yellow;
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    gl.useProgram(prog);
    gl.uniformMatrix4fv(uVP, false, vp);
    gl.uniform3fv(uCamPos, camPos);
    gl.uniform3fv(uSunDir, sunDir);
    gl.uniform3fv(uCoatColor, pal.coat);
    gl.uniform3fv(uRimColor, pal.rim);
    gl.uniform1f(uTintStrength, pal.strength);
    gl.uniform4fv(uBones, skinRows);

    bindAttr('aPos', bufs.pos, 3);
    bindAttr('aNorm', bufs.norm, 3);
    bindAttr('aCol', bufs.col, 4);
    bindAttr('aJoints', bufs.jnt, 4, gl.UNSIGNED_BYTE);
    bindAttr('aWeights', bufs.wgt, 4);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufs.idx);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_SHORT, 0);
  }

  // Pre-render & cache crisp stationary 3D sprites for all 7 camel colors
  const staticCache = {};
  for (const colorName of Object.keys(CAMEL_PALETTES)) {
    drawCamel(colorName, idleSkinRows);
    staticCache[colorName] = glCanvas.toDataURL('image/png');
  }

  window.Camel3DEngine = {
    width: W,
    height: H,
    isReady: () => true,
    getStaticSprite(colorName) {
      return staticCache[colorName] || staticCache.yellow;
    },
    renderAnimatedFrame(targetCanvas, colorName, phase, elapsedSec, flipX = false) {
      if (!targetCanvas) return;
      const skinRows = evaluateCamelPose('pace', phase % 1.0, elapsedSec);
      drawCamel(colorName, skinRows);
      const ctx = targetCanvas.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
      ctx.save();
      if (flipX) {
        ctx.translate(targetCanvas.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(glCanvas, 0, 0, targetCanvas.width, targetCanvas.height);
      ctx.restore();
    }
  };
})();
