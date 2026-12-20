// fastsne for the browser: the fastsne pipeline (transform, PCA, inverted-file kNN + one NN-descent round,
// perplexity affinities, FFT-accelerated t-SNE, placement of new points on an existing map) on the client.
//
// Inputs are tables (TSV, FSB) or reads (FASTQ, FASTA, counted into canonical k-mers here), gzipped or not.
//
// The whole engine is one function so that the page can start it in a worker made from its own source (which
// also works from file://), start more copies as helpers for the CPU kNN scan, and so that Node can load it for
// tests. The heavy stages have two implementations:
//   - WebGPU compute (nearest-centroid assignment, kNN scan, NN-descent, the optimisation: fixed-point atomic
//     splat, radix-4 Stockham FFT, gather, attraction over a merged CSR of the kNN graph, update)
//   - plain JS on typed arrays, used when there is no WebGPU adapter (or with backend "cpu")
// The CPU build (fastsne_cpu.cpp) is the reference for every step; names follow it where they can.
"use strict";

function fastsneEngine(scope, role) {
  const now = () => performance.now() / 1000;
  const T0 = now();
  let post = (m, tr) => scope.postMessage(m, tr || []);
  const LOG = msg => post({ type: "log", t: now() - T0, msg });
  const fmt = (x, d = 1) => Number(x).toFixed(d);
  const tick = () => new Promise(r => setTimeout(r, 0));   // lets queued messages (cancel) in

  // ---------------------------------------------------------------------------------------------
  // Options (defaults of the native builds)
  // ---------------------------------------------------------------------------------------------
  const DEFAULTS = {
    transform: "sqrt", pca: 128, k: 48, perplexity: -1, uniform: false,
    nprobe: 32, refine: 1, refineA: 16, clusterSize: 1000,
    iters: 1750, eeIters: 250, ee: 12, exag: 1, lr: -1, h: 0.25, maxGrid: -1,
    dedup: 0, dedupMargin: 0.3, massMin: 0.02, seed: 1, pcaSample: 0,
    projK: 16, projPerp: 5, backend: "auto", lag: 2, frameMs: 80, checkGrad: 0, checkKnn: 0,
    kmer: 4, minLen: 1000,     // FASTQ / FASTA input: k-mer length, shortest read kept
  };

  // seeded generator (the native builds use mt19937_64; only the stream differs)
  function rng32(seed) {
    let a = (seed * 0x9E3779B9 + 0x7F4A7C15) >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0);
    };
  }
  const randInt = (r, n) => Math.floor(r() / 4294967296 * n);

  // ---------------------------------------------------------------------------------------------
  // Reading: TSV rows id<TAB>v1<TAB>v2... (header lines skipped), FSB1 / FSB2 binary tables, and FASTQ / FASTA
  // sequences (counted into canonical k-mers, one row per read); text inputs may be gzipped
  // ---------------------------------------------------------------------------------------------
  const POW10 = new Float64Array(700);
  for (let i = 0; i < 700; i++) POW10[i] = Math.pow(10, i - 350);

  // Streaming gunzip in plain JS. DecompressionStream stops with an error after the first gzip member, and
  // nanopore FASTQ is routinely many members (cat *.fastq.gz, bgzip), so every member is inflated here. A deflate
  // block that runs out of input is rolled back and decoded again once more bytes have arrived.
  const LBASE = new Uint16Array([3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]);
  const LEXT = new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]);
  const DBASE = new Uint16Array([1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577]);
  const DEXT = new Uint8Array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]);
  const CLORD = new Uint8Array([16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]);

  // Decoding table of a canonical Huffman code: tab[next TB bits] = symbol << 4 | length for codes of up to TB
  // bits, 0 for longer ones (those are decoded bit by bit from cnt / syms)
  function huff(lens, n, TB) {
    const cnt = new Uint16Array(16), offs = new Uint16Array(16), syms = new Uint16Array(n), tab = new Int32Array(1 << TB);
    for (let i = 0; i < n; i++) cnt[lens[i]]++;
    cnt[0] = 0;
    for (let l = 1; l < 16; l++) offs[l] = offs[l - 1] + cnt[l - 1];
    for (let i = 0; i < n; i++) if (lens[i]) syms[offs[lens[i]]++] = i;
    let code = 0, si = 0;
    for (let l = 1; l <= TB; l++) {
      for (let j = 0; j < cnt[l]; j++, code++) {
        let r = 0;
        for (let b = 0; b < l; b++) r |= ((code >> b) & 1) << (l - 1 - b);
        const e = (syms[si++] << 4) | l;
        for (let t = r; t < (1 << TB); t += 1 << l) tab[t] = e;
      }
      code <<= 1;
    }
    return { tab, cnt, syms, TB };
  }
  function slowSym(h, bb) {   // a code longer than the table: symbol << 4 | length, or -1
    let code = 0, first = 0, index = 0;
    for (let len = 1; len <= 15; len++) {
      code |= (bb >>> (len - 1)) & 1;
      const count = h.cnt[len];
      if (code - count < first) return (h.syms[index + (code - first)] << 4) | len;
      index += count; first = (first + count) << 1; code <<= 1;
    }
    return -1;
  }
  const FIXL = (() => { const l = new Uint8Array(288); l.fill(8, 0, 144); l.fill(9, 144, 256); l.fill(7, 256, 280); l.fill(8, 280, 288); return huff(l, 288, 9); })();
  const FIXD = huff(new Uint8Array(32).fill(5), 32, 5);

  class Gunzip {
    constructor() {
      this.inp = new Uint8Array(0); this.pos = 0; this.bb = 0; this.bc = 0;   // input, and bits taken from it but not used yet
      this.out = new Uint8Array(1 << 22); this.op = 0;
      this.state = 0;          // 0 member header, 1 deflate blocks, 2 member trailer, 3 finished
      this.size = 0;           // bytes of the current member so far
      this.members = 0; this.truncated = false;
    }
    grow(op, need) {
      const b = new Uint8Array(Math.max(this.out.length * 2, need + 300));
      b.set(this.out.subarray(0, op));
      return (this.out = b);
    }
    // 0 if the data only looks wrong because the input ran out (zeros were read past its end)
    bad(pos, bc) { if (pos * 8 - bc > this.inp.length * 8) return 0; throw new Error("corrupt gzip data"); }

    // one deflate block: 0 = needs more input (nothing kept), 1 = done, 2 = done and it was the last of the member
    block() {
      const inp = this.inp, end = inp.length;
      let pos = this.pos, bb = this.bb, bc = this.bc, out = this.out, op = this.op;
      while (bc < 3) { bb |= inp[pos++] << bc; bc += 8; }
      const fin = bb & 1, type = (bb >>> 1) & 3;
      bb >>>= 3; bc -= 3;
      if (type === 0) {
        pos -= bc >> 3; bb = 0; bc = 0;     // stored: back to the byte boundary
        if (end - pos < 4) return 0;
        const len = inp[pos] | inp[pos + 1] << 8;
        if ((len ^ (inp[pos + 2] | inp[pos + 3] << 8)) !== 0xffff) throw new Error("corrupt gzip data");
        pos += 4;
        if (end - pos < len) return 0;
        if (op + len > out.length) out = this.grow(op, op + len);
        out.set(inp.subarray(pos, pos + len), op); op += len; pos += len;
      } else if (type === 3) return this.bad(pos, bc);
      else {
        let lt = FIXL, dt = FIXD;
        if (type === 2) {
          while (bc < 14) { bb |= inp[pos++] << bc; bc += 8; }
          const hlit = (bb & 31) + 257, hdist = ((bb >>> 5) & 31) + 1, hclen = ((bb >>> 10) & 15) + 4, nl = hlit + hdist;
          bb >>>= 14; bc -= 14;
          const cl = new Uint8Array(19);
          for (let i = 0; i < hclen; i++) { while (bc < 3) { bb |= inp[pos++] << bc; bc += 8; } cl[CLORD[i]] = bb & 7; bb >>>= 3; bc -= 3; }
          const ct = huff(cl, 19, 7).tab, lens = new Uint8Array(nl);
          for (let i = 0; i < nl;) {
            while (bc < 14) { bb |= inp[pos++] << bc; bc += 8; }
            const e = ct[bb & 127];
            if (!e) return this.bad(pos, bc);
            bb >>>= e & 15; bc -= e & 15;
            const sy = e >> 4;
            if (sy < 16) { lens[i++] = sy; continue; }
            let rep, v = 0;
            if (sy === 16) { if (!i) return this.bad(pos, bc); v = lens[i - 1]; rep = 3 + (bb & 3); bb >>>= 2; bc -= 2; }
            else if (sy === 17) { rep = 3 + (bb & 7); bb >>>= 3; bc -= 3; }
            else { rep = 11 + (bb & 127); bb >>>= 7; bc -= 7; }
            if (i + rep > nl) return this.bad(pos, bc);
            while (rep--) lens[i++] = v;
            if (pos > end + 8) return 0;
          }
          lt = huff(lens.subarray(0, hlit), hlit, 11); dt = huff(lens.subarray(hlit), hdist, 9);
        }
        const ltab = lt.tab, dtab = dt.tab, lmask = (1 << lt.TB) - 1, dmask = (1 << dt.TB) - 1, ilim = end + 8;
        let olim = out.length - 260;
        for (;;) {
          if (pos > ilim) return 0;
          if (op > olim) { out = this.grow(op, op + (1 << 20)); olim = out.length - 260; }
          while (bc <= 24) { bb |= inp[pos++] << bc; bc += 8; }
          let e = ltab[bb & lmask];
          if (!e) { e = slowSym(lt, bb); if (e < 0) return this.bad(pos, bc); }
          bb >>>= e & 15; bc -= e & 15;
          let sy = e >> 4;
          if (sy < 256) { out[op++] = sy; continue; }
          if (sy === 256) break;
          sy -= 257;
          if (sy > 28) return this.bad(pos, bc);
          let len = LBASE[sy];
          const le = LEXT[sy];
          if (le) { len += bb & ((1 << le) - 1); bb >>>= le; bc -= le; }
          while (bc <= 24) { bb |= inp[pos++] << bc; bc += 8; }
          e = dtab[bb & dmask];
          if (!e) { e = slowSym(dt, bb); if (e < 0) return this.bad(pos, bc); }
          bb >>>= e & 15; bc -= e & 15;
          sy = e >> 4;
          if (sy > 29) return this.bad(pos, bc);
          let dist = DBASE[sy];
          const de = DEXT[sy];
          if (de) { while (bc <= 24) { bb |= inp[pos++] << bc; bc += 8; } dist += bb & ((1 << de) - 1); bb >>>= de; bc -= de; }
          if (dist > op) return this.bad(pos, bc);
          let src = op - dist;
          if (len > 16 && dist >= len) { out.copyWithin(op, src, src + len); op += len; }
          else for (const oe = op + len; op < oe;) out[op++] = out[src++];
        }
      }
      if (pos * 8 - bc > end * 8) return 0;
      while (pos > end) { pos--; bc -= 8; }          // zeros taken past the end are not input
      if (fin) { pos -= bc >> 3; bb = 0; bc = 0; }   // the trailer starts on a byte boundary
      this.size += op - this.op;
      this.pos = pos; this.bb = bb; this.bc = bc; this.op = op;
      return fin ? 2 : 1;
    }

    // More compressed bytes in, the bytes they decode to out: a view that the next call overwrites. `last` marks
    // the end of the file.
    push(chunk, last) {
      if (this.pos < this.inp.length) {
        const rest = this.inp.subarray(this.pos), b = new Uint8Array(rest.length + chunk.length);
        b.set(rest); b.set(chunk, rest.length); this.inp = b;
      } else this.inp = chunk;
      this.pos = 0;
      if (this.op > 32768) { this.out.copyWithin(0, this.op - 32768, this.op); this.op = 32768; }   // keep the window
      const start = this.op;
      for (;;) {
        const inp = this.inp, end = inp.length;
        if (this.state === 0) {
          let p = this.pos;
          if (end - p < 10) break;
          if (inp[p] !== 0x1f || inp[p + 1] !== 0x8b || inp[p + 2] !== 8) {
            if (!this.members) throw new Error("not a gzip file");
            this.state = 3; break;                      // padding after the last member
          }
          const flg = inp[p + 3];
          p += 10;
          if (flg & 4) { if (end - p < 2) break; p += 2 + (inp[p] | inp[p + 1] << 8); }
          for (const bit of [8, 16]) if (flg & bit) { while (p < end && inp[p]) p++; p++; }
          if (flg & 2) p += 2;
          if (p > end) break;
          this.pos = p; this.bb = 0; this.bc = 0; this.size = 0; this.state = 1;
        } else if (this.state === 1) {
          const r = this.block();
          if (r === 0) break;
          if (r === 2) this.state = 2;
        } else if (this.state === 2) {
          if (end - this.pos < 8) break;
          const p = this.pos + 4, isize = (inp[p] | inp[p + 1] << 8 | inp[p + 2] << 16 | inp[p + 3] << 24) >>> 0;
          if (isize !== this.size % 4294967296) throw new Error("corrupt gzip data (length check)");
          this.pos += 8; this.members++; this.state = 0;
        } else break;
      }
      if (last && this.state !== 3 && !(this.state === 0 && this.pos >= this.inp.length)) this.truncated = true;
      return this.out.subarray(start, this.op);
    }
  }

  // The file's bytes in pieces, gunzipped when it starts with the gzip magic. A piece is only valid until the
  // next one is asked for. onRead gets the number of file bytes read so far.
  async function* fileChunks(file, unit, onRead) {
    const hd = new Uint8Array(await file.slice(0, 2).arrayBuffer());
    const gun = hd[0] === 0x1f && hd[1] === 0x8b ? new Gunzip() : null;
    if (gun) unit = Math.min(unit, 4 << 20);
    for (let s = 0; s < file.size; s += unit) {
      const e = Math.min(file.size, s + unit);
      const raw = new Uint8Array(await file.slice(s, e).arrayBuffer());
      if (onRead) onRead(e);
      if (!gun) yield raw;
      else { const o = gun.push(raw, e >= file.size); if (o.length) yield o; }
    }
    if (gun && gun.truncated) LOG(`${file.name}: the gzip data ends early, kept what was complete`);
  }

  // Sequences -> canonical k-mer counts. A k-mer and its reverse complement are one column; columns are the
  // sorted canonical codes (A0 C1 G2 T3, first base most significant), the order of tools/shred_tnf.py: 136
  // columns for k = 4, 512 for k = 5. k-mers with a base other than ACGT are skipped.
  const BASE = new Uint8Array(256).fill(4);
  for (const [c, v] of [["A", 0], ["C", 1], ["G", 2], ["T", 3], ["U", 3]]) { BASE[c.charCodeAt(0)] = v; BASE[c.toLowerCase().charCodeAt(0)] = v; }
  const kmerCols = {};
  function canonicalCols(k) {
    if (kmerCols[k]) return kmerCols[k];
    if (!(k >= 2 && k <= 6)) throw new Error("k-mer length must be 2 to 6");
    const n = 1 << (2 * k), canon = new Int32Array(n), rank = new Int32Array(n), col = new Uint16Array(n);
    for (let c = 0; c < n; c++) {
      let rc = 0;
      for (let i = 0; i < k; i++) rc |= (3 - ((c >> (2 * (k - 1 - i))) & 3)) << (2 * i);
      canon[c] = Math.min(c, rc);
    }
    let nf = 0;
    for (let c = 0; c < n; c++) if (canon[c] === c) rank[c] = nf++;
    for (let c = 0; c < n; c++) col[c] = rank[canon[c]];
    return (kmerCols[k] = { k, col, nf, mask: n - 1 });
  }
  const kmerOfColumns = D => [2, 3, 4, 5, 6].find(k => canonicalCols(k).nf === D) || 0;

  // 1 FASTQ, 2 FASTA, 0 a table: by the name, else by the first two lines (@ or > header, then letters only)
  function seqKind(name, buf) {
    const base = (name || "").replace(/\.(gz|bgz)$/i, "");
    if (/\.(fastq|fq)$/i.test(base)) return 1;
    if (/\.(fasta|fa|fna|ffn|fas)$/i.test(base)) return 2;
    if (/\.(tsv|txt|tab|fsb)$/i.test(base)) return 0;
    const c = buf[0];
    if (c !== 64 && c !== 62) return 0;
    const e = buf.indexOf(10);
    if (e < 0) return 0;
    let n = 0;
    for (let i = e + 1; i < buf.length && buf[i] !== 10 && buf[i] !== 13; i++, n++) {
      const b = buf[i] & 0xDF;
      if ((b < 65 || b > 90) && buf[i] !== 42 && buf[i] !== 45) return 0;
    }
    return n ? (c === 64 ? 1 : 2) : 0;
  }

  function seqState(kind, k, minLen) {
    const cols = canonicalCols(k);
    return { fastq: kind === 1, cols, cnt: new Int32Array(cols.nf), minLen, phase: 0, open: false, code: 0, run: 0, len: 0,
      id: new Uint8Array(256), idn: 0, reads: 0, short: 0, bad: 0 };
  }
  // whole lines of buf[0, end) -> rows in st; returns the bytes consumed. FASTQ records are four lines; a FASTA
  // record runs to the next header, so its counts carry over between calls.
  function parseSeq(buf, end, last, st) {
    const q = st.seq, col = q.cols.col, mask = q.cols.mask, k = q.cols.k, nf = q.cols.nf, cnt = q.cnt;
    let p = 0, code = q.code, run = q.run;
    const setId = (a, b) => {
      let e = a;
      while (e < b && buf[e] !== 32 && buf[e] !== 9) e++;
      if (e - a > q.id.length) q.id = new Uint8Array(2 * (e - a));
      q.id.set(buf.subarray(a, e)); q.idn = e - a;
    };
    const emit = () => {
      q.reads++;
      let nk = 0;
      if (q.len >= q.minLen) for (let j = 0; j < nf; j++) nk += cnt[j];
      if (nk > 0) {
        st.vals.need(nf);
        const a = st.vals.a, o = st.vals.n;
        for (let j = 0; j < nf; j++) a[o + j] = cnt[j];
        st.vals.n += nf;
        st.ids.need(q.idn); st.ids.a.set(q.id.subarray(0, q.idn), st.ids.n); st.ids.n += q.idn;
        st.idlen.need(1); st.idlen.a[st.idlen.n++] = q.idn;
        st.rows++;
      } else q.short++;
      cnt.fill(0); q.len = 0;
    };
    while (p < end) {
      let le = buf.indexOf(10, p);
      if (le < 0 || le >= end) { if (!last) break; le = end; }
      const ls = p;
      p = le + 1;
      let lend = le;
      if (lend > ls && buf[lend - 1] === 13) lend--;
      let seq = false;
      if (q.fastq) {
        if (q.phase === 0) {
          if (lend === ls) continue;
          if (buf[ls] !== 64) { q.bad++; continue; }
          setId(ls + 1, lend); q.phase = 1;
        } else if (q.phase === 1) { seq = true; run = 0; q.phase = 2; }
        else if (q.phase === 2) q.phase = 3;
        else { emit(); q.phase = 0; }
      } else if (lend > ls) {
        if (buf[ls] === 62) { if (q.open) emit(); setId(ls + 1, lend); q.open = true; run = 0; }
        else if (q.open) seq = true;
        else q.bad++;
      }
      if (seq) {
        for (let i = ls; i < lend; i++) {
          const c = BASE[buf[i]];
          if (c > 3) { run = 0; continue; }
          code = ((code << 2) | c) & mask;
          if (++run >= k) cnt[col[code]]++;
        }
        q.len += lend - ls;
      }
    }
    if (last) {
      if (q.open) { emit(); q.open = false; }
      if (q.fastq && q.phase) { q.bad++; q.phase = 0; cnt.fill(0); q.len = 0; }   // the file ends inside a record
    }
    q.code = code; q.run = run;
    return Math.min(p, end);
  }

  // Growable typed buffer
  class Grow {
    constructor(T, cap) { this.T = T; this.a = new T(cap); this.n = 0; }
    need(m) { if (this.n + m > this.a.length) { const b = new this.T(Math.max(this.a.length * 2, this.n + m)); b.set(this.a.subarray(0, this.n)); this.a = b; } }
    done() { return this.a.subarray(0, this.n); }
  }

  // parses whole lines of buf[0, end) and appends to st; returns the number of bytes consumed (up to the last
  // newline, or everything with `last`)
  function parseLines(buf, end, last, st) {
    let p = 0, row = st.row;
    while (p < end) {
      let le = buf.indexOf(10, p);
      if (le < 0 || le >= end) { if (!last) break; le = end; }
      const ls = p;
      p = le + 1;
      let lend = le;
      if (lend > ls && buf[lend - 1] === 13) lend--;
      if (lend === ls) continue;
      let t = ls;
      while (t < lend && buf[t] !== 9) t++;
      if (t >= lend) { st.bad++; continue; }
      let q = t + 1, nv = 0, ok = true;
      while (q < lend) {
        // parse_float of common.h
        while (q < lend && (buf[q] === 32 || buf[q] === 9)) q++;
        if (q >= lend) break;
        let neg = false, c = buf[q];
        if (c === 45) { neg = true; q++; } else if (c === 43) q++;
        let mant = 0, nd = 0, e10 = 0, any = false;
        while (q < lend && (c = buf[q]) >= 48 && c <= 57) { any = true; if (nd < 15) { mant = mant * 10 + (c - 48); if (mant) nd++; } else e10++; q++; }
        if (q < lend && buf[q] === 46) {
          q++;
          while (q < lend && (c = buf[q]) >= 48 && c <= 57) { any = true; if (nd < 15) { mant = mant * 10 + (c - 48); if (mant) nd++; e10--; } q++; }
        }
        if (!any) break;
        if (q < lend && (buf[q] === 101 || buf[q] === 69)) {
          q++; let en = false;
          if (q < lend && buf[q] === 45) { en = true; q++; } else if (q < lend && buf[q] === 43) q++;
          let e = 0; while (q < lend && (c = buf[q]) >= 48 && c <= 57) { e = e * 10 + (c - 48); q++; }
          e10 += en ? -e : e;
        }
        if (q < lend && buf[q] !== 9 && buf[q] !== 32) { ok = false; break; }
        let v = e10 === 0 ? mant : e10 < -340 ? 0 : e10 > 340 ? Infinity : mant * POW10[e10 + 350];
        if (nv >= row.length) { const r2 = new Float32Array(row.length * 2); r2.set(row); st.row = row = r2; }
        row[nv++] = neg ? -v : v;
      }
      if (!ok || nv === 0) { st.bad++; continue; }   // header or garbage
      if (st.D === 0) st.D = nv;
      if (nv !== st.D) { st.bad++; continue; }
      st.vals.need(nv); st.vals.a.set(row.subarray(0, nv), st.vals.n); st.vals.n += nv;
      const il = t - ls;
      st.ids.need(il); st.ids.a.set(buf.subarray(ls, t), st.ids.n); st.ids.n += il;
      st.idlen.need(1); st.idlen.a[st.idlen.n++] = il;
      st.rows++;
    }
    return Math.min(p, end);
  }

  async function readFsb(file, st) {
    const hd = new DataView(await file.slice(0, 16).arrayBuffer());
    const mg = String.fromCharCode(hd.getUint8(0), hd.getUint8(1), hd.getUint8(2), hd.getUint8(3));
    const vb = mg === "FSB1" ? 4 : mg === "FSB2" ? 2 : 0;
    if (!vb) throw new Error(`${file.name}: not an FSB1/FSB2 file`);
    const D = hd.getInt32(4, true), N = Number(hd.getBigInt64(8, true));
    if (st.D && st.D !== D) throw new Error(`${file.name} has ${D} columns, expected ${st.D}`);
    st.D = D;
    const vbytes = N * D * vb;
    if (16 + vbytes > file.size) throw new Error(`${file.name} truncated`);
    st.vals.need(N * D);
    const UNIT = Math.floor((32 << 20) / (D * vb)) * D * vb || D * vb;
    for (let s = 0; s < vbytes; s += UNIT) {
      const ab = await file.slice(16 + s, 16 + Math.min(vbytes, s + UNIT)).arrayBuffer();
      const src = vb === 4 ? new Float32Array(ab) : new Uint16Array(ab);
      st.vals.a.set(src, st.vals.n); st.vals.n += src.length;
    }
    // ids joined by '\n'
    const ids = new Uint8Array(await file.slice(16 + vbytes).arrayBuffer());
    st.idlen.need(N); st.ids.need(ids.length);
    for (let i = 0, p = 0; i < N; i++) {
      let e = p < ids.length ? ids.indexOf(10, p) : -1; if (e < 0) e = ids.length;
      const l = Math.max(0, e - p);
      st.ids.a.set(ids.subarray(p, p + l), st.ids.n); st.ids.n += l;
      st.idlen.a[st.idlen.n++] = l;
      p = e + 1;
    }
    st.rows += N;
  }

  // Reads the files into one table: X (N x D, one Float32Array per file), ids, row -> file. so: { kmer, minLen }
  // for sequence files, names: display names (a watched folder gives paths)
  async function readInputs(files, onProgress, so, names, allowEmpty) {
    const total = files.reduce((s, f) => s + f.size, 0) || 1;
    let seen = 0, D = 0, N = 0, bad = 0, idBytes = 0, nseq = 0, reads = 0, short = 0;
    const parts = [];
    for (let fi = 0; fi < files.length; fi++) {
      const file = files[fi], name = (names && names[fi]) || file.name || "file " + (fi + 1);
      const st = { D, rows: 0, bad: 0, row: new Float32Array(4096), seq: null,
        vals: new Grow(Float32Array, 1 << 16), ids: new Grow(Uint8Array, 1 << 12), idlen: new Grow(Uint32Array, 1 << 10) };
      if (/\.fsb$/i.test(file.name || "")) await readFsb(file, st);
      else {
        let carry = new Uint8Array(0), first = true, parse = parseLines;
        for await (const ch of fileChunks(file, 16 << 20, got => { if (onProgress) onProgress((seen + got) / total); })) {
          if (first) {
            first = false;
            const kind = seqKind(file.name, ch);
            if (kind) {
              const k = (so && so.kmer) || DEFAULTS.kmer;
              st.seq = seqState(kind, k, so && so.minLen >= 0 ? so.minLen : DEFAULTS.minLen);
              if (st.D && st.D !== st.seq.cols.nf) throw new Error(`${name}: ${k}-mer counts have ${st.seq.cols.nf} columns, the table has ${st.D}`);
              st.D = st.seq.cols.nf;
              parse = parseSeq;
            }
          }
          let buf = ch;
          if (carry.length) { buf = new Uint8Array(carry.length + ch.length); buf.set(carry); buf.set(ch, carry.length); }
          const used = parse(buf, buf.length, false, st);
          carry = buf.slice(used);
          await tick();
        }
        parse(carry, carry.length, true, st);
        if (st.seq) { nseq++; reads += st.seq.reads; short += st.seq.short; bad += st.seq.bad; }
      }
      seen += file.size;
      if (onProgress) onProgress(seen / total);
      D = st.D; N += st.rows; bad += st.bad; idBytes += st.ids.n;
      parts.push({ rows: st.rows, vals: st.vals.done(), ids: st.ids.done(), idlen: st.idlen.done() });
    }
    if (nseq) {
      const ml = so && so.minLen >= 0 ? so.minLen : DEFAULTS.minLen;
      LOG(`${nseq} sequence file${nseq > 1 ? "s" : ""}: ${reads - short} of ${reads} reads kept (${ml} bp or longer), ${(so && so.kmer) || DEFAULTS.kmer}-mer counts, ${D} columns`);
      if (N === 0 && reads && !allowEmpty) throw new Error(`all ${reads} reads are shorter than ${ml} bp (Options: Min read length)`);
    }
    if (N === 0 && !allowEmpty) throw new Error("no data rows found (expected id<TAB>v1<TAB>v2..., .fsb, FASTQ or FASTA)");
    const d = { N, D, bad, chunks: [], cstart: [], ids: new Uint8Array(idBytes), idoff: new Float64Array(N + 1), fileOf: new Uint32Array(N), rowsPerFile: [] };
    let r0 = 0, b0 = 0;
    for (let fi = 0; fi < parts.length; fi++) {
      const pt = parts[fi];
      d.rowsPerFile.push(pt.rows);
      d.ids.set(pt.ids, b0);
      for (let i = 0; i < pt.rows; i++) { d.idoff[r0 + i] = b0; b0 += pt.idlen[i]; d.fileOf[r0 + i] = fi; }
      if (pt.rows) { d.cstart.push(r0); d.chunks.push(pt.vals); }
      r0 += pt.rows;
      parts[fi] = null;
    }
    d.cstart.push(N); d.idoff[N] = b0;
    return d;
  }

  // What a dropped file is: "model", "features" (a table or sequences to embed or place), "labels"
  // (id<TAB>value[...], fewer than three numeric columns in the first data line) or "other"
  async function classify(file) {
    const name = file.name || "";
    if (/\.model$/i.test(name)) return "model";
    if (/\.fsb$/i.test(name)) return "features";
    let buf = new Uint8Array(await file.slice(0, 1 << 18).arrayBuffer());
    if (buf[0] === 0x1f && buf[1] === 0x8b) { try { buf = new Gunzip().push(buf, false); } catch (e) { buf = new Uint8Array(0); } }
    if (seqKind(name, buf)) return "features";
    if (buf.length >= 8 && String.fromCharCode(...buf.subarray(0, 7)) === "FSNEMDL") return "model";
    const lines = new TextDecoder().decode(buf).split("\n").slice(0, 50);
    let best = 0, tabbed = false;
    for (const l of lines) {
      const f = l.replace(/\r$/, "").split("\t");
      if (f.length < 2) continue;
      tabbed = true;
      const vals = f.slice(1).join(" ").trim().split(/[ \t]+/);
      if (vals.every(v => v !== "" && isFinite(Number(v)))) best = Math.max(best, vals.length);
    }
    return best >= 3 ? "features" : tabbed ? "labels" : "other";
  }

  // ---------------------------------------------------------------------------------------------
  // Transform + PCA
  // ---------------------------------------------------------------------------------------------
  function transformRows(x, rows, D, mode) {
    const fr = Math.fround;
    if (mode === 0) {
      for (let r = 0, o = 0; r < rows; r++, o += D) {
        let mn = 1e30, s = 0;
        for (let j = 0; j < D; j++) { const v = x[o + j]; if (v > 0 && v < mn) mn = v; }
        const eps = mn < 1e30 ? 0.5 * mn : 1;
        for (let j = 0; j < D; j++) { const v = fr(Math.log(Math.max(x[o + j], 0) + eps)); x[o + j] = v; s += v; }
        s /= D;
        for (let j = 0; j < D; j++) x[o + j] -= s;
      }
    } else if (mode === 1) {
      for (let r = 0, o = 0; r < rows; r++, o += D) {
        let s = 0;
        for (let j = 0; j < D; j++) s += Math.max(x[o + j], 0);
        s = s > 0 ? 1 / s : 1;
        for (let j = 0; j < D; j++) x[o + j] = Math.sqrt(Math.max(x[o + j], 0) * s);
      }
    }
  }

  // symmetric Jacobi eigen-decomposition, A (n x n, row-major) destroyed; V columns = eigenvectors
  function jacobiEigen(A, n) {
    const V = new Float64Array(n * n); for (let i = 0; i < n; i++) V[i * n + i] = 1;
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p * n + q] * A[p * n + q];
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const app = A[p * n + p], aqq = A[q * n + q];
        const theta = (aqq - app) / (2 * apq);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k * n + p], akq = A[k * n + q]; A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq; }
        const rp = p * n, rq = q * n;
        for (let k = 0; k < n; k++) { const apk = A[rp + k], aqk = A[rq + k]; A[rp + k] = c * apk - s * aqk; A[rq + k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k * n + p], vkq = V[k * n + q]; V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq; }
      }
    }
    const ev = new Float64Array(n); for (let i = 0; i < n; i++) ev[i] = A[i * n + i];
    return { V, ev };
  }

  // leading eigenvectors of a symmetric n x n matrix: Jacobi for small n, otherwise subspace iteration on
  // want + 32 vectors and a Rayleigh-Ritz step (sym_eigen of common.h)
  function symEigen(A, n, want) {
    if (n <= 256) return jacobiEigen(A, n);
    const L = Math.min(n, want + 32);
    let Q = new Float64Array(n * L), Z = new Float64Array(n * L);
    const r = rng32(5);
    for (let i = 0; i < Q.length; i++) Q[i] = (r() + r() + r() + r()) / 4294967296 - 2;
    const mul = (X, Y) => {
      for (let i = 0; i < n; i++) {
        const yo = i * L; for (let j = 0; j < L; j++) Y[yo + j] = 0;
        for (let k = 0; k < n; k++) { const v = A[i * n + k], xo = k * L; for (let j = 0; j < L; j++) Y[yo + j] += v * X[xo + j]; }
      }
    };
    const orth = X => {
      for (let j = 0; j < L; j++) {
        for (let p = 0; p < j; p++) {
          let d = 0; for (let i = 0; i < n; i++) d += X[i * L + j] * X[i * L + p];
          for (let i = 0; i < n; i++) X[i * L + j] -= d * X[i * L + p];
        }
        let nr = 0; for (let i = 0; i < n; i++) nr += X[i * L + j] * X[i * L + j];
        nr = 1 / Math.sqrt(Math.max(nr, 1e-300)); for (let i = 0; i < n; i++) X[i * L + j] *= nr;
      }
    };
    orth(Q);
    for (let it = 0; it < 60; it++) { mul(Q, Z); const t = Q; Q = Z; Z = t; orth(Q); }
    mul(Q, Z);
    const B = new Float64Array(L * L);
    for (let a = 0; a < L; a++) for (let b = 0; b < L; b++) { let d = 0; for (let i = 0; i < n; i++) d += Q[i * L + a] * Z[i * L + b]; B[a * L + b] = d; }
    for (let a = 0; a < L; a++) for (let b = 0; b < a; b++) B[a * L + b] = B[b * L + a] = 0.5 * (B[a * L + b] + B[b * L + a]);
    const { V: W, ev: e } = jacobiEigen(B, L);
    const V = new Float64Array(n * n), ev = new Float64Array(n).fill(-Infinity);
    for (let j = 0; j < L; j++) {
      ev[j] = e[j];
      for (let i = 0; i < n; i++) { let d = 0; for (let a = 0; a < L; a++) d += Q[i * L + a] * W[a * L + j]; V[i * n + j] = d; }
    }
    return { V, ev };
  }

  // Y = (X - mu) V for rows [0, rows) of x: rows x DP into out at row o0
  function pcaProjectRows(x, rows, D, mu, Vk, DP, out, o0) {
    const acc = new Float32Array(DP);
    for (let r = 0; r < rows; r++) {
      acc.fill(0);
      const xo = r * D;
      for (let k = 0; k < D; k++) { const v = x[xo + k] - mu[k], vo = k * DP; if (v !== 0) for (let j = 0; j < DP; j++) acc[j] += v * Vk[vo + j]; }
      out.set(acc, (o0 + r) * DP);
    }
  }
  // V laid out [k][DP] for the inner loop (Vp is [j][D], component j)
  function vkLayout(Vp, D, DP) {
    const Vk = new Float32Array(D * DP);
    for (let j = 0; j < DP; j++) for (let k = 0; k < D; k++) Vk[k * DP + j] = Vp[j * D + k];
    return Vk;
  }

  async function pcaProject(d, mu, Vp, DP, gpu) {
    const N = d.N, D = d.D;
    const Y = new Float32Array(N * DP);
    if (gpu) { await gpu.project(d, mu, Vp, DP, Y); return Y; }
    const Vk = vkLayout(Vp, D, DP);
    const B = Math.max(1, Math.floor(4e6 / (D * DP)) * 16);
    for (let c = 0; c < d.chunks.length; c++) {
      const rows = d.cstart[c + 1] - d.cstart[c];
      for (let r = 0; r < rows; r += B) {
        const m = Math.min(B, rows - r);
        pcaProjectRows(d.chunks[c].subarray(r * D, (r + m) * D), m, D, mu, Vk, DP, Y, d.cstart[c] + r);
        if (r + B < rows) await tick();
      }
    }
    return Y;
  }

  // transform in place, mean over all rows, covariance on a row sample, leading eigenvectors; returns
  // { Y: N x DP, mu, Vp (DP x D, row j = component j) }
  async function transformPca(d, o, DP, mode, gpu) {
    const D = d.D, N = d.N;
    for (let c = 0; c < d.chunks.length; c++) { transformRows(d.chunks[c], d.cstart[c + 1] - d.cstart[c], D, mode); await tick(); }
    const mu = new Float64Array(D);
    for (let c = 0; c < d.chunks.length; c++) {
      const x = d.chunks[c], rows = d.cstart[c + 1] - d.cstart[c];
      for (let r = 0, p = 0; r < rows; r++) for (let j = 0; j < D; j++) mu[j] += x[p++];
    }
    const muf = new Float32Array(D);
    for (let j = 0; j < D; j++) { mu[j] /= N; muf[j] = mu[j]; }
    // rows for the covariance: all of them up to a budget of about 4e9 multiply-adds, at least 20,000
    const budget = o.pcaSample > 0 ? o.pcaSample : Math.max(20000, Math.min(1e6, Math.floor(8e9 / (D * D))));
    const stride = Math.max(1, Math.floor(N / Math.max(1, budget)));
    const C = new Float64Array(D * D);
    const RB = 64, nsamp = Math.floor((N + stride - 1) / stride), nblk = Math.ceil(nsamp / RB);
    const xb = new Float64Array(RB * D);
    let ns = 0, ci = 0, tl = now();
    for (let blk = 0; blk < nblk; blk++) {
      const nb = Math.min(RB, nsamp - blk * RB);
      for (let r = 0; r < nb; r++) {
        const i = (blk * RB + r) * stride;
        while (d.cstart[ci + 1] <= i) ci++;
        const x = d.chunks[ci], xo = (i - d.cstart[ci]) * D;
        for (let j = 0; j < D; j++) xb[r * D + j] = x[xo + j] - mu[j];
      }
      for (let a = 0; a < D; a++) {
        const ro = a * D;
        for (let r = 0; r < nb; r++) { const xo = r * D, va = xb[xo + a]; if (va !== 0) for (let b = a; b < D; b++) C[ro + b] += va * xb[xo + b]; }
      }
      ns += nb;
      if (now() - tl > 0.2) { tl = now(); post({ type: "progress", stage: "PCA", frac: blk / nblk }); await tick(); }
    }
    let tr = 0;
    for (let a = 0; a < D; a++) for (let b = a; b < D; b++) { C[a * D + b] /= ns; C[b * D + a] = C[a * D + b]; }
    for (let j = 0; j < D; j++) tr += C[j * D + j];
    const npc = Math.min(o.pca, D);
    const { V, ev } = symEigen(C, D, npc);
    const ord = Array.from({ length: D }, (_, i) => i).sort((a, b) => ev[b] - ev[a]);
    let cum = 0; for (let j = 0; j < npc; j++) cum += ev[ord[j]];
    LOG(`PCA (${ns} sampled rows): ${npc} comps explain ${fmt(100 * cum / tr)}% of variance`);
    const Vp = new Float32Array(D * DP);
    for (let j = 0; j < npc; j++) for (let i = 0; i < D; i++) Vp[j * D + i] = V[i * D + ord[j]];
    const Y = await pcaProject(d, muf, Vp, DP, gpu);
    return { Y, mu: muf, Vp };
  }

  // ---------------------------------------------------------------------------------------------
  // k-means helpers
  // ---------------------------------------------------------------------------------------------
  // nearest centroid of each listed row; C is nc x DP row-major
  function assignPoints(X, rows, n, DP, C, nc, out, dmin) {
    for (let t = 0; t < n; t++) {
      const xo = (rows ? rows[t] : t) * DP;
      let b = 0, bv = Infinity;
      for (let k = 0, co = 0; k < nc; k++, co += DP) {
        let s = 0;
        for (let d = 0; d < DP; d++) { const e = X[xo + d] - C[co + d]; s += e * e; }
        if (s < bv) { bv = s; b = k; }
      }
      out[t] = b;
      if (dmin) dmin[t] = bv;
    }
  }

  // Lloyd iterations on the listed rows; returns centroids nc x DP
  function kmeans(X, rows, n, DP, nc, iters, seed) {
    const r = rng32(seed);
    const C = new Float32Array(nc * DP);
    const row = t => (rows ? rows[t] : t) * DP;
    for (let k = 0; k < nc; k++) { const o = row(randInt(r, n)); C.set(X.subarray(o, o + DP), k * DP); }
    const a = new Int32Array(n), S = new Float64Array(nc * DP), cnt = new Int32Array(nc);
    for (let it = 0; it < iters; it++) {
      assignPoints(X, rows, n, DP, C, nc, a, null);
      S.fill(0); cnt.fill(0);
      for (let t = 0; t < n; t++) { const xo = row(t), so = a[t] * DP; for (let d = 0; d < DP; d++) S[so + d] += X[xo + d]; cnt[a[t]]++; }
      for (let k = 0; k < nc; k++) {
        if (cnt[k] === 0) { const o = row(randInt(r, n)); C.set(X.subarray(o, o + DP), k * DP); continue; }
        for (let d = 0; d < DP; d++) C[k * DP + d] = S[k * DP + d] / cnt[k];
      }
    }
    return C;
  }

  // Two-level clustering of the CPU build: coarse clusters on a sample, fine clusters inside each; returns the
  // points sorted by fine cluster. Y (N x DP, input order) is consumed.
  async function clusterPoints(Y, N, DP, o, gpu) {
    const S = o.clusterSize;
    const c1 = Math.max(1, Math.min(64, Math.floor(N / Math.max(8 * S, 1))));
    const a1 = new Int32Array(N);
    if (c1 > 1) {
      const ns1 = Math.min(N, c1 * 256);
      const r = rng32(o.seed);
      const srows = new Int32Array(ns1); for (let i = 0; i < ns1; i++) srows[i] = randInt(r, N);
      const C1 = kmeans(Y, srows, ns1, DP, c1, 6, o.seed);
      if (gpu) await gpu.assign(Y, N, DP, C1, c1, a1, null);
      else for (let s = 0; s < N; s += 16384) { assignPoints(Y.subarray(s * DP, Math.min(N, s + 16384) * DP), null, Math.min(16384, N - s), DP, C1, c1, a1.subarray(s), null); await tick(); }
    }
    const o1 = new Int32Array(c1 + 1);
    for (let i = 0; i < N; i++) o1[a1[i] + 1]++;
    for (let k = 0; k < c1; k++) o1[k + 1] += o1[k];
    const mem = new Int32Array(N);
    { const cur = o1.slice(0, c1); for (let i = 0; i < N; i++) mem[cur[a1[i]]++] = i; }
    const nf = new Int32Array(c1), foff = new Int32Array(c1 + 1);
    for (let g = 0; g < c1; g++) { nf[g] = Math.max(1, Math.floor(((o1[g + 1] - o1[g]) + S / 2) / S)); foff[g + 1] = foff[g] + nf[g]; }
    const nc = foff[c1];
    const Cf = new Float32Array(nc * DP), fa = new Int32Array(N);
    for (let g = 0; g < c1; g++) {
      const m = o1[g + 1] - o1[g];
      if (m === 0) continue;
      const rows = mem.subarray(o1[g], o1[g + 1]);
      const k = nf[g];
      let C;
      if (k === 1) {
        const acc = new Float64Array(DP);
        for (let t = 0; t < m; t++) { const xo = rows[t] * DP; for (let d = 0; d < DP; d++) acc[d] += Y[xo + d]; }
        C = new Float32Array(DP); for (let d = 0; d < DP; d++) C[d] = acc[d] / m;
        for (let t = 0; t < m; t++) fa[rows[t]] = foff[g];
      } else {
        const msamp = Math.min(m, k * 64);
        const r = rng32(o.seed + g + 1);
        const sr = new Int32Array(msamp); for (let i = 0; i < msamp; i++) sr[i] = rows[randInt(r, m)];
        C = kmeans(Y, sr, msamp, DP, k, 5, o.seed + g + 1);
        const loc = new Int32Array(m);
        assignPoints(Y, rows, m, DP, C, k, loc, null);
        for (let t = 0; t < m; t++) fa[rows[t]] = foff[g] + loc[t];
      }
      Cf.set(C, foff[g] * DP);
      if ((g & 3) === 3) await tick();
    }
    const offs = new Int32Array(nc + 1);
    for (let i = 0; i < N; i++) offs[fa[i] + 1]++;
    for (let k = 0; k < nc; k++) offs[k + 1] += offs[k];
    const perm = new Int32Array(N);
    { const cur = offs.slice(0, nc); for (let i = 0; i < N; i++) perm[cur[fa[i]]++] = i; }
    const X = new Float32Array(N * DP);
    for (let i = 0; i < N; i++) { const s = perm[i] * DP; X.set(Y.subarray(s, s + DP), i * DP); }
    let maxsz = 0; for (let k = 0; k < nc; k++) maxsz = Math.max(maxsz, offs[k + 1] - offs[k]);
    LOG(`kNN: ${c1} coarse, ${nc} fine clusters (max size ${maxsz})`);
    return { perm, X, offs, C: Cf, nc };
  }

  // per cluster the np nearest clusters by centroid, itself first
  function buildProbes(C, nc, DP, nprobe) {
    const np = Math.min(nprobe, nc);
    const probes = new Int32Array(nc * np), acc = new Float32Array(nc), bd = new Float32Array(np), bi = new Int32Array(np);
    for (let c = 0; c < nc; c++) {
      for (let k = 0; k < nc; k++) { let s = 0; for (let d = 0; d < DP; d++) { const e = C[c * DP + d] - C[k * DP + d]; s += e * e; } acc[k] = s; }
      acc[c] = -1;
      bd.fill(1e30); bi.fill(c);
      for (let k = 0; k < nc; k++) if (acc[k] < bd[np - 1]) {
        let pos = np - 1;
        while (pos > 0 && bd[pos - 1] > acc[k]) { bd[pos] = bd[pos - 1]; bi[pos] = bi[pos - 1]; pos--; }
        bd[pos] = acc[k]; bi[pos] = k;
      }
      probes.set(bi, c * np);
    }
    return { probes, np };
  }

  // ---------------------------------------------------------------------------------------------
  // kNN scan on the CPU. For each query: every candidate of the probed clusters gets its distance over the
  // first HD dimensions (dimension-major block, one pass per dimension); candidates still below the current
  // k-th best distance finish the remaining dimensions row-major. After PCA the leading dimensions carry most
  // of the distance, so most candidates stop at the first stage.
  // ---------------------------------------------------------------------------------------------
  function makeScanIndex(X, offs, nc, DP) {
    const HD = Math.min(DP, 16);   // first-stage dimensions (a multiple of 4): 8 to 16 was fastest in tests
    const N = offs[nc];
    const Xt = new Float32Array(N * HD);   // per cluster: HD x m, dimension-major
    for (let c = 0; c < nc; c++) {
      const s = offs[c], m = offs[c + 1] - s, b = s * HD;
      for (let d = 0; d < HD; d++) for (let t = 0; t < m; t++) Xt[b + d * m + t] = X[(s + t) * DP + d];
    }
    return { X, Xt, offs, nc, DP, HD };
  }

  // queries Q[qa..qb) (rows of DP) all belonging to cluster c; self: query row q is index point q0idx + (q - qa)
  function scanCluster(ix, probes, np, c, Q, qa, qb, K, selfBase, I, Dd, outBase) {
    const { X, Xt, offs, DP, HD } = ix;
    let maxm = 0;
    for (let j = 0; j < np; j++) { const p = probes[c * np + j]; maxm = Math.max(maxm, offs[p + 1] - offs[p]); }
    const acc = ix.acc && ix.acc.length >= maxm ? ix.acc : (ix.acc = new Float64Array(Math.max(maxm, 1024)));
    for (let q = qa; q < qb; q++) {
      const qo = q * DP, row = (outBase + q - qa) * K;
      const me = selfBase >= 0 ? selfBase + (q - qa) : -1;
      for (let j = 0; j < K; j++) { Dd[row + j] = 1e30; I[row + j] = -1; }
      let thr = 1e30;
      for (let j = 0; j < np; j++) {
        const p = probes[c * np + j], s = offs[p], m = offs[p + 1] - s, b = s * HD;
        if (m === 0) continue;
        // four dimensions per pass over the block
        for (let d = 0; d < HD; d += 4) {
          const q0 = Q[qo + d], q1 = Q[qo + d + 1], q2 = Q[qo + d + 2], q3 = Q[qo + d + 3];
          const b0 = b + d * m, b1 = b0 + m, b2 = b1 + m, b3 = b2 + m;
          if (d === 0) for (let t = 0; t < m; t++) {
            const e0 = q0 - Xt[b0 + t], e1 = q1 - Xt[b1 + t], e2 = q2 - Xt[b2 + t], e3 = q3 - Xt[b3 + t];
            acc[t] = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
          } else for (let t = 0; t < m; t++) {
            const e0 = q0 - Xt[b0 + t], e1 = q1 - Xt[b1 + t], e2 = q2 - Xt[b2 + t], e3 = q3 - Xt[b3 + t];
            acc[t] += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
          }
        }
        for (let t = 0; t < m; t++) {
          let dd = acc[t];
          if (dd >= thr) continue;
          const id = s + t;
          if (id === me) continue;
          const xo = id * DP;
          for (let d = HD; d < DP; d += 8) {
            const e0 = Q[qo + d] - X[xo + d], e1 = Q[qo + d + 1] - X[xo + d + 1], e2 = Q[qo + d + 2] - X[xo + d + 2], e3 = Q[qo + d + 3] - X[xo + d + 3];
            const e4 = Q[qo + d + 4] - X[xo + d + 4], e5 = Q[qo + d + 5] - X[xo + d + 5], e6 = Q[qo + d + 6] - X[xo + d + 6], e7 = Q[qo + d + 7] - X[xo + d + 7];
            dd += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7;
            if (dd >= thr) break;
          }
          if (dd >= thr) continue;
          let pos = K - 1;
          while (pos > 0 && Dd[row + pos - 1] > dd) { Dd[row + pos] = Dd[row + pos - 1]; I[row + pos] = I[row + pos - 1]; pos--; }
          Dd[row + pos] = dd; I[row + pos] = id;
          thr = Dd[row + K - 1];
        }
      }
      for (let j = 0; j < K; j++) if (I[row + j] < 0) { I[row + j] = me >= 0 ? me : 0; Dd[row + j] = 1e30; }
    }
  }

  // one NN-descent round in place over A x A neighbours of neighbours
  function refineRange(X, DP, K, A, I, Dd, q0, q1) {
    const bd = new Float32Array(K), bi = new Int32Array(K);
    for (let q = q0; q < q1; q++) {
      const row = q * K, xo = q * DP;
      for (let j = 0; j < K; j++) { bd[j] = Dd[row + j]; bi[j] = I[row + j]; }
      let thr = bd[K - 1];
      for (let a = 0; a < A; a++) {
        const nb = bi[a]; if (nb === q) continue;
        for (let b = 0; b < A; b++) {
          const c = I[nb * K + b]; if (c === q) continue;
          const yo = c * DP;
          let dd = 0;
          for (let d = 0; d < DP && dd < thr; d += 8)
            for (let e = d; e < d + 8; e++) { const v = X[xo + e] - X[yo + e]; dd += v * v; }
          if (dd >= thr) continue;
          let dup = false; for (let j = 0; j < K; j++) if (bi[j] === c) { dup = true; break; }
          if (dup) continue;
          let pos = K - 1;
          while (pos > 0 && bd[pos - 1] > dd) { bd[pos] = bd[pos - 1]; bi[pos] = bi[pos - 1]; pos--; }
          bd[pos] = dd; bi[pos] = c; thr = bd[K - 1];
        }
      }
      for (let j = 0; j < K; j++) { Dd[row + j] = bd[j]; I[row + j] = bi[j]; }
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Helper workers for the CPU scan: each holds a copy of the index (or shares it when the page is
  // cross-origin isolated) and scans the clusters it is sent.
  // ---------------------------------------------------------------------------------------------
  let helperSrc = null;   // source of this function, set by the page worker bootstrap
  class Helpers {
    constructor(n) { this.n = n; this.w = []; }
    static count(bytes) {
      if (!helperSrc || typeof Worker === "undefined") return 0;
      const hc = (scope.navigator && scope.navigator.hardwareConcurrency) || 4;
      const shared = typeof SharedArrayBuffer !== "undefined" && scope.crossOriginIsolated;
      // without shared memory every helper holds its own copy of the index: keep the copies under ~1.5 GB
      const cap = shared ? hc : Math.floor(1.5e9 / Math.max(bytes, 1));
      return Math.max(0, Math.min(hc - 1, cap, 16));
    }
    async start(ix, probes, np) {
      const url = URL.createObjectURL(new Blob([`(${helperSrc})(self, "helper")`], { type: "text/javascript" }));
      const shared = typeof SharedArrayBuffer !== "undefined" && scope.crossOriginIsolated;
      const share = a => { if (!shared) return a; const s = new a.constructor(new SharedArrayBuffer(a.byteLength)); s.set(a); return s; };
      const X = share(ix.X), Xt = share(ix.Xt), offs = share(ix.offs), pr = share(probes);
      for (let i = 0; i < this.n; i++) {
        const w = new Worker(url);
        w.postMessage({ type: "index", X, Xt, offs, probes: pr, np, nc: ix.nc, DP: ix.DP, HD: ix.HD });
        this.w.push(w);
      }
      URL.revokeObjectURL(url);
    }
    // runs jobs (objects posted to a helper) with a pull queue; onResult(job, reply)
    run(jobs, makeMsg, onResult) {
      return new Promise((resolve, reject) => {
        let next = 0, live = 0;
        const feed = w => {
          if (next >= jobs.length) { if (live === 0) resolve(); return; }
          const job = jobs[next++]; live++;
          w.onmessage = e => { live--; if (e.data.type === "error") { reject(new Error(e.data.msg)); return; } onResult(job, e.data); feed(w); };
          w.onerror = e => reject(new Error(e.message || "helper failed"));
          const [m, tr] = makeMsg(job); w.postMessage(m, tr || []);
        };
        if (!jobs.length) resolve();
        for (const w of this.w) feed(w);
      });
    }
    stop() { for (const w of this.w) w.terminate(); this.w = []; }
  }

  function helperMain() {
    let ix = null, probes = null, np = 0;
    scope.onmessage = e => {
      const m = e.data;
      try {
        if (m.type === "index") { ix = { X: m.X, Xt: m.Xt, offs: m.offs, nc: m.nc, DP: m.DP, HD: m.HD }; probes = m.probes; np = m.np; }
        else if (m.type === "scan") {
          // self scan of clusters [c0, c1)
          const s = ix.offs[m.c0], n = ix.offs[m.c1] - s, K = m.K;
          const I = new Int32Array(n * K), Dd = new Float32Array(n * K);
          for (let c = m.c0; c < m.c1; c++) scanCluster(ix, probes, np, c, ix.X, ix.offs[c], ix.offs[c + 1], K, ix.offs[c], I, Dd, ix.offs[c] - s);
          scope.postMessage({ type: "scan", I, Dd }, [I.buffer, Dd.buffer]);
        } else if (m.type === "query") {
          // queries sorted by cluster: qoffs[c] for clusters c0..c1 relative to Q
          const K = m.K, n = m.Q.length / ix.DP;
          const I = new Int32Array(n * K), Dd = new Float32Array(n * K);
          for (let c = m.c0; c < m.c1; c++) scanCluster(ix, probes, np, c, m.Q, m.qoffs[c - m.c0], m.qoffs[c - m.c0 + 1], K, -1, I, Dd, m.qoffs[c - m.c0]);
          scope.postMessage({ type: "query", I, Dd }, [I.buffer, Dd.buffer]);
        }
      } catch (err) { scope.postMessage({ type: "error", msg: String(err && err.message || err) }); }
    };
  }
  if (role === "helper") { helperMain(); return null; }

  // cluster ranges of roughly equal work for the helpers
  function clusterJobs(offsOf, nc, target) {
    const jobs = [];
    let c0 = 0, acc = 0;
    for (let c = 0; c < nc; c++) {
      acc += offsOf(c);
      if (acc >= target || c === nc - 1) { jobs.push({ c0, c1: c + 1 }); c0 = c + 1; acc = 0; }
    }
    return jobs;
  }

  // self kNN of the clustered points on the CPU: I (N x K), Dd (squared distances, nearest first)
  async function knnCpu(R, N, DP, K, o, st) {
    const ix = makeScanIndex(R.X, R.offs, R.nc, DP);
    const { probes, np } = buildProbes(R.C, R.nc, DP, o.nprobe);
    const I = new Int32Array(N * K), Dd = new Float32Array(N * K);
    const nh = Helpers.count(ix.X.byteLength + ix.Xt.byteLength);
    let done = 0;
    const prog = () => post({ type: "progress", stage: "kNN", frac: done / N });
    if (nh >= 2) {
      const H = new Helpers(nh);
      st.helpers = H;
      await H.start(ix, probes, np);
      const jobs = clusterJobs(c => R.offs[c + 1] - R.offs[c], R.nc, Math.max(2000, Math.ceil(N / (nh * 16))));
      await H.run(jobs, j => [{ type: "scan", c0: j.c0, c1: j.c1, K }], (j, r) => {
        I.set(r.I, R.offs[j.c0] * K); Dd.set(r.Dd, R.offs[j.c0] * K);
        done += R.offs[j.c1] - R.offs[j.c0]; prog();
      });
      H.stop(); st.helpers = null;
      LOG(`kNN scan done (${nh} helper threads, ${np} probes)`);
    } else {
      let tl = now();
      for (let c = 0; c < R.nc; c++) {
        scanCluster(ix, probes, np, c, R.X, R.offs[c], R.offs[c + 1], K, R.offs[c], I, Dd, R.offs[c]);
        done = R.offs[c + 1];
        if (now() - tl > 0.1) { tl = now(); prog(); await tick(); if (st.cancel) throw new Error("cancelled"); }
      }
      LOG(`kNN scan done (1 thread, ${np} probes)`);
    }
    for (let r = 0; r < o.refine; r++) {
      const A = Math.min(K, o.refineA);
      for (let q = 0; q < N; q += 8192) {
        refineRange(R.X, DP, K, A, I, Dd, q, Math.min(N, q + 8192));
        post({ type: "progress", stage: "kNN refinement", frac: q / N });
        await tick(); if (st.cancel) throw new Error("cancelled");
      }
      LOG(`kNN refinement round ${r + 1} done`);
    }
    return { I, Dd, probes, np };
  }

  // exact neighbours of a few points against the kNN lists (--check-knn)
  function checkKnn(X, N, DP, K, I, nq, seed) {
    const r = rng32(seed + 99);
    let hit = 0;
    const bd = new Float32Array(K), bi = new Int32Array(K);
    for (let t = 0; t < nq; t++) {
      const q = randInt(r, N);
      bd.fill(1e30); bi.fill(-1);
      for (let j = 0; j < N; j++) {
        if (j === q) continue;
        let dd = 0; for (let d = 0; d < DP; d++) { const e = X[q * DP + d] - X[j * DP + d]; dd += e * e; }
        if (dd < bd[K - 1]) { let pos = K - 1; while (pos > 0 && bd[pos - 1] > dd) { bd[pos] = bd[pos - 1]; bi[pos] = bi[pos - 1]; pos--; } bd[pos] = dd; bi[pos] = j; }
      }
      const mine = new Set(I.subarray(q * K, (q + 1) * K));
      for (let j = 0; j < K; j++) if (mine.has(bi[j])) hit++;
    }
    return hit / nq / K;
  }

  // ---------------------------------------------------------------------------------------------
  // Affinities, neighbour overlap, masses
  // ---------------------------------------------------------------------------------------------
  // d[o..o+K): squared distances (nearest first) -> conditional probabilities times `scale`
  function perplexityRow(d, o, K, logperp, uniform, scale) {
    const fr = Math.fround;
    let kv = 0; while (kv < K && d[o + kv] < 1e29) kv++;
    if (uniform || kv === 0) { for (let j = 0; j < K; j++) d[o + j] = j < kv ? scale / kv : 0; return; }
    const d0 = d[o];
    let lo = 0, hi = 1e30, mean = 0;
    for (let j = 0; j < kv; j++) mean += d[o + j] - d0;
    mean /= kv;
    let beta = mean > 0 ? 1 / mean : 1;
    for (let it = 0; it < 200; it++) {
      let s = 0, sd = 0;
      for (let j = 0; j < kv; j++) { const dj = d[o + j] - d0; const w = dj > 0 ? Math.exp(-beta * dj) : 1; s += w; if (dj > 0) sd += w * dj; }
      const diff = fr(Math.log(s) + beta * sd / s - logperp);
      if (Math.abs(diff) < 1e-5) break;
      if (diff > 0) { lo = beta; beta = hi >= 1e29 ? beta * 2 : 0.5 * (beta + hi); if (beta > 1e30) { beta = 1e30; break; } }
      else { hi = beta; beta = 0.5 * (beta + lo); }
    }
    let s = 0;
    for (let j = 0; j < kv; j++) { const dj = d[o + j] - d0; s += dj > 0 ? Math.exp(-beta * dj) : 1; }
    for (let j = 0; j < K; j++) { const dj = d[o + j] - d0; d[o + j] = j < kv ? scale * (dj > 0 ? Math.exp(-beta * dj) : 1) / s : 0; }
  }

  // affinities in place of the distances, rows re-sorted by neighbour index; optional --dedup masses
  async function affinities(I, Pw, N, K, o) {
    const perp = o.perplexity > 0 ? o.perplexity : K / 3;
    const logperp = Math.log(perp), scale = 0.5 / N;
    const ti = new Int32Array(K), tp = new Float32Array(K);
    for (let i = 0; i < N; i++) {
      const row = i * K;
      perplexityRow(Pw, row, K, logperp, o.uniform, scale);
      // insertion sort by neighbour index (the lists are short)
      for (let j = 0; j < K; j++) { ti[j] = I[row + j]; tp[j] = Pw[row + j]; }
      for (let j = 1; j < K; j++) { const v = ti[j], w = tp[j]; let p = j; while (p > 0 && ti[p - 1] > v) { ti[p] = ti[p - 1]; tp[p] = tp[p - 1]; p--; } ti[p] = v; tp[p] = w; }
      for (let j = 0; j < K; j++) { I[row + j] = ti[j]; Pw[row + j] = tp[j]; }
      if ((i & 65535) === 65535) { post({ type: "progress", stage: "affinities", frac: i / N }); await tick(); }
    }
    LOG(`affinities done (perplexity ${fmt(perp)}${o.uniform ? ", uniform" : ""})`);
    let mass = null;
    if (o.dedup > 0) {
      // overlap of each point's neighbour set with those of its 8 strongest neighbours
      const share = new Float32Array(N), na = Math.min(8, K);
      const top = new Int32Array(na), topw = new Float32Array(na);
      for (let i = 0; i < N; i++) {
        const row = i * K;
        topw.fill(-1); top.fill(0);
        for (let j = 0; j < K; j++) {
          const w = Pw[row + j];
          if (w > topw[na - 1]) { let p = na - 1; while (p > 0 && topw[p - 1] < w) { topw[p] = topw[p - 1]; top[p] = top[p - 1]; p--; } topw[p] = w; top[p] = I[row + j]; }
        }
        let sh = 0;
        for (let t = 0; t < na; t++) {
          const b = top[t] * K;
          let x = 0, y = 0, c = 0;
          while (x < K && y < K) { const av = I[row + x], bv = I[b + y]; if (av < bv) x++; else if (av > bv) y++; else { c++; x++; y++; } }
          sh += c / K;
        }
        share[i] = sh / na;
        if ((i & 65535) === 65535) await tick();
      }
      const t = share.slice().sort();
      const med = Math.max(t[N >> 1], 1e-3);
      let lm = new Float32Array(N), lm2 = new Float32Array(N);
      for (let i = 0; i < N; i++) lm[i] = -o.dedup * Math.max(0, Math.log(Math.max(share[i], 1e-3) / med) - o.dedupMargin);
      for (let r = 0; r < 3; r++) {
        for (let i = 0; i < N; i++) {
          let s = lm[i], w = 1;
          for (let j = 0; j < K; j++) if (Pw[i * K + j] > 0) { s += lm[I[i * K + j]]; w += 1; }
          lm2[i] = s / w;
        }
        const x = lm; lm = lm2; lm2 = x;
      }
      mass = new Float32Array(N);
      let ms = 0, nsh = 0;
      for (let i = 0; i < N; i++) { mass[i] = Math.max(o.massMin, Math.exp(lm[i])); ms += mass[i]; if (mass[i] < 0.5) nsh++; }
      LOG(`dedup: mean mass ${fmt(ms / N, 3)}, ${fmt(100 * nsh / N)}% of points below 0.5`);
    }
    return mass;
  }

  // The attraction needs, for each point, its out-edges and its in-edges with their p. Both go into one CSR
  // list per point with p_ij + p_ji on edges that run both ways: eoff (N + 1), eidx, ew.
  function mergedGraph(I, Pw, N, K) {
    const cnt = new Int32Array(N + 1);
    for (let e = 0; e < N * K; e++) if (Pw[e] > 0) cnt[I[e] + 1]++;
    for (let i = 0; i < N; i++) cnt[i + 1] += cnt[i];
    const rsrc = new Int32Array(cnt[N]), rp = new Float32Array(cnt[N]);
    { const cur = cnt.slice(0, N); for (let i = 0; i < N; i++) for (let j = 0; j < K; j++) { const e = i * K + j; if (Pw[e] > 0) { const pos = cur[I[e]]++; rsrc[pos] = i; rp[pos] = Pw[e]; } } }
    // in-edges of a point are in increasing source order and out-edges in increasing target order: merge
    const eoff = new Uint32Array(N + 1);
    for (let pass = 0; pass < 2; pass++) {
      var eidx = pass ? new Uint32Array(eoff[N]) : null, ew = pass ? new Float32Array(eoff[N]) : null;
      let n = 0;
      for (let i = 0; i < N; i++) {
        let a = i * K, ae = a + K, b = cnt[i], be = cnt[i + 1];
        while (a < ae || b < be) {
          while (a < ae && !(Pw[a] > 0)) a++;
          if (a >= ae && b >= be) break;
          const ia = a < ae ? I[a] : 0x7fffffff, ib = b < be ? rsrc[b] : 0x7fffffff;
          if (pass) { eidx[n] = Math.min(ia, ib); ew[n] = (ia <= ib ? Pw[a] : 0) + (ib <= ia ? rp[b] : 0); }
          n++;
          if (ia <= ib) a++;
          if (ib <= ia) b++;
        }
        if (!pass) eoff[i + 1] = n;
      }
    }
    return { eoff, eidx, ew };
  }

  // ---------------------------------------------------------------------------------------------
  // FFT of length n = 2^a 3^b, complex, on separate re / im arrays: Stockham passes of radix 4, 2 and 3 (out of
  // place between the data and a scratch pair, no bit reversal). The WebGPU transform runs the same passes.
  //   pass (n, s): for p < n / r, q < s:  y[q + s (r p + j)] = w_p^j sum_k x[q + s (p + k n / r)] w_r^(j k),
  //   w_p = exp(-2 pi i p / n), w_r = exp(-2 pi i / r)
  // ---------------------------------------------------------------------------------------------
  function fftPasses(n) {
    const passes = [];
    for (let m = n, s = 1; m > 1;) {
      const r = m % 4 === 0 ? 4 : m % 2 === 0 ? 2 : m % 3 === 0 ? 3 : 0;
      if (!r) throw new Error("FFT size must be 2^a 3^b");
      passes.push({ r, n: m, s });
      m /= r; s *= r;
    }
    return passes;
  }
  class FFT1 {
    constructor(n) {
      this.n = n; this.passes = fftPasses(n);
      this.cs = new Float64Array(n); this.sn = new Float64Array(n);
      for (let i = 0; i < n; i++) { this.cs[i] = Math.cos(2 * Math.PI * i / n); this.sn[i] = -Math.sin(2 * Math.PI * i / n); }
      this.br = new Float64Array(n); this.bi = new Float64Array(n);
    }
    // forward transform (exp(-i...)), in place; inverse = conjugate in, conjugate out (unscaled)
    run(re, im) {
      const cs = this.cs, sn = this.sn;
      let xr = re, xi = im, yr = this.br, yi = this.bi;
      const C3 = -0.5, S3 = -0.8660254037844386;   // exp(-2 pi i / 3)
      for (const { r, n, s } of this.passes) {
        const m = n / r, sm = s * m;
        if (r === 4) {
          for (let p = 0; p < m; p++) {
            const t = p * s, w1r = cs[t], w1i = sn[t], w2r = cs[2 * t], w2i = sn[2 * t], w3r = cs[3 * t], w3i = sn[3 * t];
            const i0 = s * p, o0 = s * 4 * p;
            for (let q = 0; q < s; q++) {
              const ia = q + i0, ib = ia + sm, ic = ib + sm, id = ic + sm, o = q + o0;
              const ar = xr[ia], ai = xi[ia], br = xr[ib], bi = xi[ib], cr = xr[ic], ci = xi[ic], dr = xr[id], di = xi[id];
              const apcr = ar + cr, apci = ai + ci, amcr = ar - cr, amci = ai - ci, bpdr = br + dr, bpdi = bi + di;
              const jr = -(bi - di), ji = br - dr;   // i (b - d)
              yr[o] = apcr + bpdr; yi[o] = apci + bpdi;
              let ur = amcr - jr, ui = amci - ji;
              yr[o + s] = ur * w1r - ui * w1i; yi[o + s] = ur * w1i + ui * w1r;
              ur = apcr - bpdr; ui = apci - bpdi;
              yr[o + 2 * s] = ur * w2r - ui * w2i; yi[o + 2 * s] = ur * w2i + ui * w2r;
              ur = amcr + jr; ui = amci + ji;
              yr[o + 3 * s] = ur * w3r - ui * w3i; yi[o + 3 * s] = ur * w3i + ui * w3r;
            }
          }
        } else if (r === 2) {
          for (let p = 0; p < m; p++) {
            const t = p * s, wr = cs[t], wi = sn[t], i0 = s * p, o0 = s * 2 * p;
            for (let q = 0; q < s; q++) {
              const ia = q + i0, ib = ia + sm, o = q + o0;
              const ur = xr[ia] - xr[ib], ui = xi[ia] - xi[ib];
              yr[o] = xr[ia] + xr[ib]; yi[o] = xi[ia] + xi[ib];
              yr[o + s] = ur * wr - ui * wi; yi[o + s] = ur * wi + ui * wr;
            }
          }
        } else {
          for (let p = 0; p < m; p++) {
            const t = p * s, w1r = cs[t], w1i = sn[t], w2r = cs[2 * t], w2i = sn[2 * t], i0 = s * p, o0 = s * 3 * p;
            for (let q = 0; q < s; q++) {
              const ia = q + i0, ib = ia + sm, ic = ib + sm, o = q + o0;
              const ar = xr[ia], ai = xi[ia], br = xr[ib], bi = xi[ib], cr = xr[ic], ci = xi[ic];
              yr[o] = ar + br + cr; yi[o] = ai + bi + ci;
              // a + w b + w^2 c and a + w^2 b + w c, w = C3 + i S3
              const sr = C3 * (br + cr), si = C3 * (bi + ci), dr = -S3 * (bi - ci), di = S3 * (br - cr);
              let ur = ar + sr + dr, ui = ai + si + di;
              yr[o + s] = ur * w1r - ui * w1i; yi[o + s] = ur * w1i + ui * w1r;
              ur = ar + sr - dr; ui = ai + si - di;
              yr[o + 2 * s] = ur * w2r - ui * w2i; yi[o + 2 * s] = ur * w2i + ui * w2r;
            }
          }
        }
        const tr = xr, ti = xi; xr = yr; xi = yi; yr = tr; yi = ti;
      }
      if (xr !== re) { re.set(xr); im.set(xi); }
    }
  }

  // The repulsion field on the CPU (FieldCPU + the splat / FFT / gather of run_tsne_cpu). Real input, three real
  // outputs: the forward transform runs on the G + 1 non-zero rows and keeps half the spectrum; the inverse runs
  // the columns of the half spectrum, then one complex transform per output row for (phi, dphi/dx) together and
  // one for dphi/dy.
  class FieldCPU {
    constructor() { this.P = 0; this.h = 0; }
    setup(G, h) {
      const P = 2 * G, H = P / 2 + 1;
      if (P !== this.P) {
        this.P = P; this.H = H; this.fft = new FFT1(P);
        this.grid = new Float64Array((G + 1) * (G + 1));
        this.sr = new Float64Array(P * H); this.si = new Float64Array(P * H);     // spectrum [row][col < H]
        this.k0 = new Float64Array(H * H); this.k1 = new Float64Array(H * H); this.k2 = new Float64Array(H * H);
        this.w = [0, 1, 2].map(() => [new Float64Array(P * H), new Float64Array(P * H)]);
        this.out = [0, 1, 2].map(() => new Float32Array((G + 1) * (G + 1)));
        this.tr = new Float64Array(P); this.ti = new Float64Array(P);
        // columns are transformed CB at a time: a block is gathered row by row (contiguous reads), so the
        // row-major arrays are walked once per block instead of once per column
        const CB = this.CB = 16;
        this.bre = new Float64Array(CB * P); this.bim = new Float64Array(CB * P);
        this.vre = []; this.vim = [];
        for (let j = 0; j < CB; j++) { this.vre.push(this.bre.subarray(j * P, (j + 1) * P)); this.vim.push(this.bim.subarray(j * P, (j + 1) * P)); }
        this.h = 0;
      }
      if (h !== this.h) {
        this.h = h;
        // spectra of the three kernels, each real (phi: even) or purely imaginary (gradients: odd), for
        // frequencies up to P / 2 on both axes, scaled by 1 / P^2. 1 / (1 + x^2 + y^2) does not separate, so
        // this is a full 2D transform per kernel; it only happens when the grid or h changes.
        const re = new Float64Array(P * P), im = new Float64Array(P * P), tr = this.tr, ti = this.ti, f = this.fft;
        for (let k = 0; k < 3; k++) {
          for (let r = 0; r < P; r++) {
            const dy = r < P / 2 ? r : r - P;
            for (let c = 0; c < P; c++) {
              const dx = c < P / 2 ? c : c - P;
              const x = dx * h, y = dy * h, w = 1 / (1 + x * x + y * y);
              re[r * P + c] = k === 0 ? w : k === 1 ? (c === P / 2 ? 0 : -2 * x * w * w) : (r === P / 2 ? 0 : -2 * y * w * w);
            }
          }
          im.fill(0);
          for (let r = 0; r < P; r++) f.run(re.subarray(r * P, (r + 1) * P), im.subarray(r * P, (r + 1) * P));
          const dst = k === 0 ? this.k0 : k === 1 ? this.k1 : this.k2, sc = 1 / (P * P);
          for (let c = 0; c < H; c++) {
            for (let r = 0; r < P; r++) { tr[r] = re[r * P + c]; ti[r] = im[r * P + c]; }
            f.run(tr, ti);
            for (let r = 0; r < H; r++) dst[r * H + c] = (k === 0 ? tr[r] : ti[r]) * sc;
          }
        }
      }
    }
    // grid (G + 1)^2 -> out[0..2] on the same (G + 1)^2 cells
    convolve(G) {
      const P = this.P, H = this.H, f = this.fft, W = G + 1, tr = this.tr, ti = this.ti, sr = this.sr, si = this.si;
      // rows
      for (let r = 0; r < W; r++) {
        tr.fill(0); ti.fill(0);
        for (let c = 0; c < W; c++) tr[c] = this.grid[r * W + c];
        f.run(tr, ti);
        for (let c = 0; c < H; c++) { sr[r * H + c] = tr[c]; si[r * H + c] = ti[c]; }
      }
      // columns of the half spectrum, times the kernels; conjugated for the inverse
      const [w0, w1, w2] = this.w, CB = this.CB, bre = this.bre, bim = this.bim, vre = this.vre, vim = this.vim;
      const K0 = this.k0, K1 = this.k1, K2 = this.k2;
      for (let c0 = 0; c0 < H; c0 += CB) {
        const nb = Math.min(CB, H - c0);
        bre.fill(0); bim.fill(0);
        for (let r = 0; r < W; r++) { const o = r * H + c0; for (let j = 0; j < nb; j++) { bre[j * P + r] = sr[o + j]; bim[j * P + r] = si[o + j]; } }
        for (let j = 0; j < nb; j++) f.run(vre[j], vim[j]);
        for (let r = 0; r < P; r++) {
          const rr = r <= P / 2 ? r : P - r, sy = r > P / 2 ? -1 : 1, o = r * H + c0, ko = rr * H + c0;
          for (let j = 0; j < nb; j++) {
            const a = bre[j * P + r], b = bim[j * P + r];
            const k0 = K0[ko + j], k1 = K1[ko + j], k2 = sy * K2[ko + j];
            w0[0][o + j] = a * k0; w0[1][o + j] = -(b * k0);          // conj(S K0)
            w1[0][o + j] = -b * k1; w1[1][o + j] = -(a * k1);         // conj(S i k1)
            w2[0][o + j] = -b * k2; w2[1][o + j] = -(a * k2);
          }
        }
      }
      // inverse columns (in place, still conjugated: the transform of conj(x) is conj(ifft(x)) * P)
      for (let k = 0; k < 3; k++) {
        const wr = this.w[k][0], wi = this.w[k][1];
        for (let c0 = 0; c0 < H; c0 += CB) {
          const nb = Math.min(CB, H - c0);
          for (let r = 0; r < P; r++) { const o = r * H + c0; for (let j = 0; j < nb; j++) { bre[j * P + r] = wr[o + j]; bim[j * P + r] = wi[o + j]; } }
          for (let j = 0; j < nb; j++) f.run(vre[j], vim[j]);
          for (let r = 0; r < W; r++) { const o = r * H + c0; for (let j = 0; j < nb; j++) { wr[o + j] = bre[j * P + r]; wi[o + j] = bim[j * P + r]; } }
        }
      }
      // inverse rows: T[r, P - c] = conj(T[r, c]) for a real output; here everything is conjugated once more.
      // (phi + i gx) in one transform: U = T0 + i T1, completed from the two half rows.
      for (let r = 0; r < W; r++) {
        const o = r * H;
        for (let c = 0; c < H; c++) {
          // conj(T0), conj(T1) are stored; conj(T0 + i T1) = conj(T0) - i conj(T1)
          const ar = w0[0][o + c], ai = w0[1][o + c], br = w1[0][o + c], bi = w1[1][o + c];
          tr[c] = ar + bi; ti[c] = ai - br;
          if (c > 0 && c < P / 2) { tr[P - c] = ar - bi; ti[P - c] = -ai - br; }   // conj(T0(P-c) + i T1(P-c)) with T(P-c) = conj(T(c))
        }
        f.run(tr, ti);
        for (let c = 0; c < W; c++) { this.out[0][r * W + c] = tr[c]; this.out[1][r * W + c] = -ti[c]; }
        for (let c = 0; c < H; c++) {
          const ar = w2[0][o + c], ai = w2[1][o + c];
          tr[c] = ar; ti[c] = ai;
          if (c > 0 && c < P / 2) { tr[P - c] = ar; ti[P - c] = -ai; }
        }
        f.run(tr, ti);
        for (let c = 0; c < W; c++) this.out[2][r * W + c] = tr[c];
      }
    }
  }

  // smallest 2^a 3^b >= need
  function fftSize(need) {
    let best = 1 << 30;
    for (let p2 = 1; p2 < (1 << 30); p2 *= 2) for (let v = p2; v < (1 << 30); v *= 3) if (v >= need && v < best) best = v;
    return best;
  }
  // largest 2^a 3^b <= n
  function fftSizeBelow(n) {
    let best = 1;
    for (let p2 = 1; p2 <= n; p2 *= 2) for (let v = p2; v <= n; v *= 3) if (v > best) best = v;
    return best;
  }

  // grid for an extent: spacing h (grown in 1.02 steps once the map outgrows the largest grid) and cells G.
  // `cur` is the grid in use: it is kept while it still fits and is less than 1.5 times the size needed,
  // because a change of G or h costs a new set of kernel spectra.
  function gridFor(ext, o, cur) {
    const Gmax = fftSizeBelow(Math.floor(o.maxGrid / 2));
    let h = o.h, need = Math.ceil(ext / h) + 3;
    if (need > Gmax) {
      const hh = ext / (Gmax - 3);
      h = o.h * Math.pow(1.02, Math.ceil(Math.log(hh / o.h) / Math.log(1.02)));
      need = Math.ceil(ext / h) + 3;
    }
    const G = Math.min(Gmax, Math.max(16, fftSize(need)));
    if (cur && cur.G) {
      const needCur = Math.ceil(ext / cur.h) + 3;
      if (needCur <= cur.G && cur.h >= h && cur.h <= h * 1.05 && cur.G >= G && G * 3 > cur.G * 2) return cur;
    }
    return { G, h };
  }

  // ---------------------------------------------------------------------------------------------
  // Optimisation on the CPU (run_tsne_cpu)
  // ---------------------------------------------------------------------------------------------
  async function runTsneCpu(Y, N, graph, mass, o, st, onFrame) {
    const { eoff, eidx, ew } = graph;
    const U = new Float32Array(2 * N), Gn = new Float32Array(2 * N).fill(1), A = new Float32Array(2 * N), Gp = new Float32Array(2 * N);
    const F = new FieldCPU();
    const lr = o.lr > 0 ? o.lr : Math.max(200, N / o.ee);
    const total = o.eeIters + o.iters;
    let tFrame = 0, tRep = 0, tAtt = 0, gcur = null;
    for (let it = 0; it < total; it++) {
      const ee = it < o.eeIters;
      const exag = ee ? o.ee : o.exag, mom = ee ? 0.5 : 0.8;
      const t0 = now();
      let xmn = 1e30, ymn = 1e30, xmx = -1e30, ymx = -1e30;
      for (let i = 0; i < N; i++) { const x = Y[2 * i], y = Y[2 * i + 1]; if (x < xmn) xmn = x; if (x > xmx) xmx = x; if (y < ymn) ymn = y; if (y > ymx) ymx = y; }
      const ext = Math.max(xmx - xmn, ymx - ymn);
      if (!isFinite(ext)) throw new Error("the embedding diverged");
      gcur = gridFor(ext, o, gcur);
      const { G, h } = gcur;
      F.setup(G, h);
      const W = G + 1, cx = 0.5 * (xmn + xmx), cy = 0.5 * (ymn + ymx);
      const x0 = cx - 0.5 * (G - 1) * h, y0 = cy - 0.5 * (G - 1) * h, ih = 1 / h;
      const grid = F.grid; grid.fill(0);
      const lim = G - 1.001;
      for (let i = 0; i < N; i++) {
        const u = Math.min(lim, Math.max(0, (Y[2 * i] - x0) * ih)), v = Math.min(lim, Math.max(0, (Y[2 * i + 1] - y0) * ih));
        const ix = Math.floor(u), iy = Math.floor(v), fx = u - ix, fy = v - iy, m = mass ? mass[i] : 1, g = iy * W + ix;
        grid[g] += m * (1 - fx) * (1 - fy); grid[g + 1] += m * fx * (1 - fy);
        grid[g + W] += m * (1 - fx) * fy; grid[g + W + 1] += m * fx * fy;
      }
      F.convolve(G);
      const [f0, f1, f2] = F.out;
      let Z = 0;
      const k10 = 1 / (1 + h * h), k11 = 1 / (1 + 2 * h * h);
      for (let i = 0; i < N; i++) {
        const u = Math.min(lim, Math.max(0, (Y[2 * i] - x0) * ih)), v = Math.min(lim, Math.max(0, (Y[2 * i + 1] - y0) * ih));
        const ix = Math.floor(u), iy = Math.floor(v), fx = u - ix, fy = v - iy, b = iy * W + ix;
        const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        const phi = w00 * f0[b] + w10 * f0[b + 1] + w01 * f0[b + W] + w11 * f0[b + W + 1];
        Gp[2 * i] = w00 * f1[b] + w10 * f1[b + 1] + w01 * f1[b + W] + w11 * f1[b + W + 1];
        Gp[2 * i + 1] = w00 * f2[b] + w10 * f2[b + 1] + w01 * f2[b + W] + w11 * f2[b + W + 1];
        const m = mass ? mass[i] : 1;
        const sx0 = (1 - fx) * (1 - fx) + fx * fx, sx1 = 2 * fx * (1 - fx), sy0 = (1 - fy) * (1 - fy) + fy * fy, sy1 = 2 * fy * (1 - fy);
        const self = sx0 * sy0 + (sx1 * sy0 + sx0 * sy1) * k10 + sx1 * sy1 * k11;
        Z += m * (phi - m * self);
      }
      const t1 = now();
      for (let i = 0; i < N; i++) {
        const yx = Y[2 * i], yy = Y[2 * i + 1];
        let ax = 0, ay = 0;
        for (let e = eoff[i], ee2 = eoff[i + 1]; e < ee2; e++) {
          const j = eidx[e], dx = yx - Y[2 * j], dy = yy - Y[2 * j + 1], f = ew[e] / (1 + dx * dx + dy * dy);
          ax += f * dx; ay += f * dy;
        }
        A[2 * i] = ax; A[2 * i + 1] = ay;
      }
      if (o.checkGrad > 0 && (it === o.eeIters - 1 || it === total - 1)) LOG(`grad check it ${it}: ${checkGrad(Y, N, mass, Gp, Z, o.checkGrad)} (h=${fmt(h, 3)}, P=${2 * G})`);
      for (let i = 0; i < N; i++) {
        const rs = 0.5 * (mass ? mass[i] : 1) / Z;
        for (let a = 0; a < 2; a++) {
          const k = 2 * i + a, g = exag * A[k] + rs * Gp[k];
          let u = U[k], gn = Gn[k];
          gn = (g < 0) !== (u < 0) ? gn + 0.2 : Math.max(gn * 0.8, 0.01);
          u = mom * u - lr * gn * g;
          Y[k] += u; U[k] = u; Gn[k] = gn;
        }
      }
      if (it === o.eeIters - 1) U.fill(0);
      const t2 = now();
      tRep += t1 - t0; tAtt += t2 - t1;
      if (it % 100 === 0 || it === total - 1)
        LOG(`iter ${it}  extent ${fmt(ext, 2)}  grid ${2 * G}  h ${fmt(h, 3)}  Z/N ${(Z / N).toPrecision(4)}  (${fmt(1e3 * (t2 - t0), 0)} ms/iter: repulsion ${fmt(1e3 * (t1 - t0), 0)}, attraction ${fmt(1e3 * (t2 - t1), 0)})`);
      if (t2 - tFrame > o.frameMs / 1000 || it === total - 1) {
        tFrame = t2;
        onFrame(Y, it + 1, total);
        await tick();
        if (st.cancel) throw new Error("cancelled");
      }
    }
    LOG(`optimisation time: repulsion ${fmt(tRep)}s, attraction ${fmt(tAtt)}s`);
  }

  // exact repulsion for a few points against the grid field (--check-grad)
  function checkGrad(Y, N, mass, Gp, Z, nq) {
    const r = rng32(7);
    let num = 0, den = 0, zsum = 0;
    nq = Math.min(nq, N);
    for (let t = 0; t < nq; t++) {
      const q = randInt(r, N);
      let z = 0, fx = 0, fy = 0;
      for (let j = 0; j < N; j++) {
        if (j === q) continue;
        const dx = Y[2 * q] - Y[2 * j], dy = Y[2 * q + 1] - Y[2 * j + 1], w = 1 / (1 + dx * dx + dy * dy), m = mass ? mass[j] : 1;
        z += m * w; fx += m * w * w * dx; fy += m * w * w * dy;
      }
      const ax = -0.5 * Gp[2 * q], ay = -0.5 * Gp[2 * q + 1];
      num += (ax - fx) * (ax - fx) + (ay - fy) * (ay - fy); den += fx * fx + fy * fy;
      zsum += (mass ? mass[q] : 1) * z;
    }
    return `rel. error of repulsive force ${Math.sqrt(num / den).toFixed(4)}, Z grid ${Z.toPrecision(4)} vs sampled exact ${(zsum / nq * N).toPrecision(4)}`;
  }

  // ---------------------------------------------------------------------------------------------
  // Placement of a new point: the minimum of the t-SNE attraction sum_j w_j log(1 + |y - y_j|^2) over its
  // reference neighbours; start at the best neighbour position, then 20 fixed-point steps (place_point)
  // ---------------------------------------------------------------------------------------------
  function placePoint(I, w, o, K, Yr, out, oo) {
    let best = Infinity, yx = NaN, yy = NaN;
    for (let a = 0; a < K; a++) {
      if (!(w[o + a] > 0)) continue;
      const cx = Yr[2 * I[o + a]], cy = Yr[2 * I[o + a] + 1];
      let obj = 0;
      for (let j = 0; j < K; j++) {
        if (!(w[o + j] > 0)) continue;
        const dx = cx - Yr[2 * I[o + j]], dy = cy - Yr[2 * I[o + j] + 1];
        obj += w[o + j] * Math.log1p(dx * dx + dy * dy);
      }
      if (obj < best) { best = obj; yx = cx; yy = cy; }
    }
    if (best !== Infinity) for (let it = 0; it < 20; it++) {
      let sx = 0, sy = 0, su = 0;
      for (let j = 0; j < K; j++) {
        if (!(w[o + j] > 0)) continue;
        const rx = Yr[2 * I[o + j]], ry = Yr[2 * I[o + j] + 1], dx = yx - rx, dy = yy - ry, u = w[o + j] / (1 + dx * dx + dy * dy);
        sx += u * rx; sy += u * ry; su += u;
      }
      yx = sx / su; yy = sy / su;
    }
    out[oo] = yx; out[oo + 1] = yy;
  }

  // ---------------------------------------------------------------------------------------------
  // WebGPU
  // ---------------------------------------------------------------------------------------------
  const WG = 64;   // workgroup size of the per-point shaders

  // Per-point shaders run as a 2D dispatch (the per-dimension workgroup count is limited): invocation index
  // = x + y * stride.
  function dims1(n) {
    const wx = Math.max(1, Math.min(Math.ceil(n / WG), 16384)), wy = Math.max(1, Math.ceil(n / (wx * WG)));
    return { wx, wy, stride: wx * WG };
  }

  const OP_STRUCT = `
struct OP {
  n: u32, G: u32, P: u32, stride: u32,
  nstrip: u32, flags: u32, a: u32, b: u32,
  h: f32, scale: f32, exag: f32, mom: f32,
  lr: f32, k10: f32, k11: f32, c: f32,
};`;

  const WGSL = {
    // min / max of the positions over strips of 1024 points, then over the strips
    bbox1: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> Y: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> part: array<vec4f>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let s = g.x; if (s >= p.nstrip) { return; }
  let a = s * 1024u; let b = min(a + 1024u, p.n);
  var mn = vec2f(1e30); var mx = vec2f(-1e30);
  for (var i = a; i < b; i++) { let y = Y[i]; mn = min(mn, y); mx = max(mx, y); }
  part[s] = vec4f(mn, mx);
}`,
    bbox2: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> part: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> red: array<f32>;
@compute @workgroup_size(1) fn main() {
  var mn = vec2f(1e30); var mx = vec2f(-1e30);
  for (var s = 0u; s < p.nstrip; s++) { let v = part[s]; mn = min(mn, v.xy); mx = max(mx, v.zw); }
  red[0] = mn.x; red[1] = mn.y; red[2] = mx.x; red[3] = mx.y;
}`,
    // Z = sum of ZM.x, the same way
    zsum1: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> ZM: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> part: array<vec4f>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let s = g.x; if (s >= p.nstrip) { return; }
  let a = s * 1024u; let b = min(a + 1024u, p.n);
  var z = 0.0;
  for (var i = a; i < b; i++) { z += ZM[i].x; }
  part[s] = vec4f(z, 0.0, 0.0, 0.0);
}`,
    zsum2: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> part: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> red: array<f32>;
@compute @workgroup_size(1) fn main() {
  var z = 0.0;
  for (var s = 0u; s < p.nstrip; s++) { z += part[s].x; }
  red[4] = z;
}`,
    // bilinear splat of the masses into fixed-point cells (WGSL has integer atomics only): scale = 2^31 / total
    // mass, so no cell can overflow and one unit is 2^-31 of the total mass
    splat: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> Y: array<vec2f>;
@group(0) @binding(2) var<storage, read> mass: array<f32>;
@group(0) @binding(3) var<storage, read> red: array<f32>;
@group(0) @binding(4) var<storage, read_write> grid: array<atomic<u32>>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.stride; if (i >= p.n) { return; }
  let org = 0.5 * (vec2f(red[0], red[1]) + vec2f(red[2], red[3])) - 0.5 * f32(p.G - 1u) * p.h;
  let uv = clamp((Y[i] - org) / p.h, vec2f(0.0), vec2f(f32(p.G) - 1.001));
  let fl = floor(uv); let f = uv - fl; let ic = vec2u(fl);
  let W = p.G + 1u; let b = ic.y * W + ic.x; let m = mass[i] * p.scale;
  atomicAdd(&grid[b], u32(m * (1.0 - f.x) * (1.0 - f.y) + 0.5));
  atomicAdd(&grid[b + 1u], u32(m * f.x * (1.0 - f.y) + 0.5));
  atomicAdd(&grid[b + W], u32(m * (1.0 - f.x) * f.y + 0.5));
  atomicAdd(&grid[b + W + 1u], u32(m * f.x * f.y + 0.5));
}`,
    // fixed-point cells -> the (zero-padded) P x P complex field
    load: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = g.x; let r = g.y; if (c >= p.P || r >= p.P) { return; }
  var v = 0.0;
  if (r <= p.G && c <= p.G) { v = f32(grid[r * (p.G + 1u) + c]) / p.scale; }
  dst[r * p.P + c] = vec4f(v, 0.0, 0.0, 0.0);
}`,
    // One Stockham pass (radix 4, 2 or 3; see FFT1) along one axis, out of place, no bit reversal. Each element
    // holds two complex numbers, transformed together. Lines are independent, so a transform whose input is
    // zero beyond row G (the density) runs its row passes on those rows only, and one whose output is needed up
    // to column G (the field) runs its column passes on those columns only: a quarter less work each.
    fft: `
struct FP { P: u32, axis: u32, s: u32, n: u32, radix: u32, nz: u32, x1: u32, x2: u32 };
@group(0) @binding(0) var<uniform> f: FP;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(3) var<storage, read> tw: array<vec2f>;
// element t of a line; elements from nz on count as zero (lines of the density that were never transformed)
fn at(line: u32, t: u32) -> vec4f { return select(vec4f(0.0), src[select(t * f.P + line, line * f.P + t, f.axis == 0u)], t < f.nz); }
fn cm(a: vec4f, w: vec2f) -> vec4f { return vec4f(a.x * w.x - a.y * w.y, a.x * w.y + a.y * w.x, a.z * w.x - a.w * w.y, a.z * w.y + a.w * w.x); }
fn mj(a: vec4f) -> vec4f { return vec4f(-a.y, a.x, -a.w, a.z); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = g.x; let r = g.y; if (c >= f.P || r >= f.P) { return; }
  let o = select(r, c, f.axis == 0u); let line = select(c, r, f.axis == 0u);
  let q = o % f.s; let Q = o / f.s;
  var res: vec4f;
  if (f.radix == 4u) {
    let pp = Q >> 2u; let rr = Q & 3u; let i0 = q + f.s * pp; let st = f.s * (f.n >> 2u); let t = pp * f.s;
    let a = at(line, i0); let b = at(line, i0 + st); let cc = at(line, i0 + 2u * st); let d = at(line, i0 + 3u * st);
    if (rr == 0u) { res = (a + cc) + (b + d); }
    else if (rr == 1u) { res = cm((a - cc) - mj(b - d), tw[t]); }
    else if (rr == 2u) { res = cm((a + cc) - (b + d), tw[2u * t]); }
    else { res = cm((a - cc) + mj(b - d), tw[3u * t]); }
  } else if (f.radix == 2u) {
    let pp = Q >> 1u; let rr = Q & 1u; let i0 = q + f.s * pp; let st = f.s * (f.n >> 1u);
    let a = at(line, i0); let b = at(line, i0 + st);
    if (rr == 0u) { res = a + b; } else { res = cm(a - b, tw[pp * f.s]); }
  } else {
    let pp = Q / 3u; let rr = Q % 3u; let i0 = q + f.s * pp; let st = f.s * (f.n / 3u); let t = pp * f.s;
    let a = at(line, i0); let b = at(line, i0 + st); let cc = at(line, i0 + 2u * st);
    let sm = -0.5 * (b + cc); let df = 0.8660254037844386 * mj(b - cc);   // w = exp(-2 pi i / 3): w b + w^2 c = sm - df
    if (rr == 0u) { res = a + b + cc; }
    else if (rr == 1u) { res = cm(a + sm - df, tw[t]); }
    else { res = cm(a + sm + df, tw[2u * t]); }
  }
  dst[r * f.P + c] = res;
}`,
    // real-space kernel k (0: 1/(1+r^2), 1: d/dx, 2: d/dy), wrapped
    kfill: `
struct KP { P: u32, k: u32, x0: u32, x1: u32, h: f32, sc: f32, y0: f32, y1: f32 };
@group(0) @binding(0) var<uniform> kp: KP;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = g.x; let r = g.y; if (c >= kp.P || r >= kp.P) { return; }
  let hp = kp.P / 2u;
  let x = (f32(c) - select(0.0, f32(kp.P), c >= hp)) * kp.h; let y = (f32(r) - select(0.0, f32(kp.P), r >= hp)) * kp.h;
  let w = 1.0 / (1.0 + x * x + y * y);
  var v = w;
  if (kp.k == 1u) { v = select(-2.0 * x * w * w, 0.0, c == hp); }
  if (kp.k == 2u) { v = select(-2.0 * y * w * w, 0.0, r == hp); }
  dst[r * kp.P + c] = vec4f(v, 0.0, 0.0, 0.0);
}`,
    // its spectrum is real (k = 0) or purely imaginary (k = 1, 2); keep frequencies 0..P/2 on both axes, / P^2
    kstore: `
struct KP { P: u32, k: u32, x0: u32, x1: u32, h: f32, sc: f32, y0: f32, y1: f32 };
@group(0) @binding(0) var<uniform> kp: KP;
@group(0) @binding(1) var<storage, read> spec: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> ktab: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let H = kp.P / 2u + 1u;
  let c = g.x; let r = g.y; if (c >= H || r >= H) { return; }
  let s = spec[r * kp.P + c];
  let i = r * H + c;
  if (kp.k == 0u) { ktab[i].x = s.x * kp.sc; } else if (kp.k == 1u) { ktab[i].y = s.y * kp.sc; } else { ktab[i].z = s.y * kp.sc; }
}`,
    // spectrum of the density times the three kernel spectra, packed as (phi + i dphi/dx, dphi/dy) and
    // conjugated, so that a forward transform gives the conjugate of the inverse
    mul: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> spec: array<vec4f>;
@group(0) @binding(2) var<storage, read> ktab: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = g.x; let r = g.y; if (c >= p.P || r >= p.P) { return; }
  let hp = p.P / 2u; let H = hp + 1u;
  let k = ktab[min(r, p.P - r) * H + min(c, p.P - c)];
  let k1 = select(k.y, -k.y, c > hp); let k2 = select(k.z, -k.z, r > hp);
  let s = spec[r * p.P + c].xy;
  let w1 = s * (k.x - k1);
  dst[r * p.P + c] = vec4f(w1.x, -w1.y, -s.y * k2, -s.x * k2);
}`,
    // per point: field values at its position (repulsion, and its term of Z) and the attraction over its edges
    force: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> Y: array<vec2f>;
@group(0) @binding(2) var<storage, read> mass: array<f32>;
@group(0) @binding(3) var<storage, read> red: array<f32>;
@group(0) @binding(4) var<storage, read> field: array<vec4f>;
@group(0) @binding(5) var<storage, read> eoff: array<u32>;
@group(0) @binding(6) var<storage, read> edges: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> F: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> ZM: array<vec2f>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.stride; if (i >= p.n) { return; }
  let y = Y[i];
  let org = 0.5 * (vec2f(red[0], red[1]) + vec2f(red[2], red[3])) - 0.5 * f32(p.G - 1u) * p.h;
  let uv = clamp((y - org) / p.h, vec2f(0.0), vec2f(f32(p.G) - 1.001));
  let fl = floor(uv); let f = uv - fl; let ic = vec2u(fl);
  let b = ic.y * p.P + ic.x;
  let v = (1.0 - f.x) * (1.0 - f.y) * field[b] + f.x * (1.0 - f.y) * field[b + 1u]
        + (1.0 - f.x) * f.y * field[b + p.P] + f.x * f.y * field[b + p.P + 1u];
  let m = mass[i];
  let s0 = (1.0 - f) * (1.0 - f) + f * f; let s1 = 2.0 * f * (1.0 - f);
  let own = s0.x * s0.y + (s1.x * s0.y + s0.x * s1.y) * p.k10 + s1.x * s1.y * p.k11;
  var a = vec2f(0.0);
  let e1 = eoff[i + 1u];
  for (var e = eoff[i]; e < e1; e++) {
    let ed = edges[e];
    let d = y - Y[ed.x];
    a += (bitcast<f32>(ed.y) / (1.0 + dot(d, d))) * d;
  }
  F[i] = vec4f(a, -v.y, v.z);
  ZM[i] = vec2f(m * (v.x - m * own), m);
}`,
    update: OP_STRUCT + `
@group(0) @binding(0) var<uniform> p: OP;
@group(0) @binding(1) var<storage, read> red: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<vec4f>;
@group(0) @binding(3) var<storage, read> ZM: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> UG: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> Y: array<vec2f>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.stride; if (i >= p.n) { return; }
  let fr = F[i];
  let gr = p.exag * fr.xy + (0.5 * ZM[i].y / red[4]) * fr.zw;
  let ug = UG[i]; var u = ug.xy; var gn = ug.zw;
  gn = select(max(gn * 0.8, vec2f(0.01)), gn + 0.2, (gr < vec2f(0.0)) != (u < vec2f(0.0)));
  u = p.mom * u - p.lr * gn * gr;
  Y[i] = Y[i] + u;
  if ((p.flags & 1u) != 0u) { u = vec2f(0.0); }
  UG[i] = vec4f(u, gn);
}`,
    // nearest centroid of each row
    assign: `
struct AP { n: u32, nc: u32, dpv: u32, stride: u32 };
@group(0) @binding(0) var<uniform> p: AP;
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read> C: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> out: array<vec2u>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.stride; if (i >= p.n) { return; }
  var best = 0u; var bv = 3.0e38;
  for (var k = 0u; k < p.nc; k++) {
    var acc = vec4f(0.0);
    for (var d = 0u; d < p.dpv; d++) { let e = X[i * p.dpv + d] - C[k * p.dpv + d]; acc += e * e; }
    let s = acc.x + acc.y + acc.z + acc.w;
    if (s < bv) { bv = s; best = k; }
  }
  out[i] = vec2u(best, bitcast<u32>(bv));
}`,
    // PCA projection: out[i, 4j..4j+3] = sum_k (x[i,k] - mu[k]) V[k, 4j..4j+3]
    project: `
struct PP { n: u32, D: u32, dpv: u32, stride: u32 };
@group(0) @binding(0) var<uniform> p: PP;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> mu: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4f>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let t = g.x + g.y * p.stride; if (t >= p.n * p.dpv) { return; }
  let i = t / p.dpv; let j = t % p.dpv;
  var acc = vec4f(0.0);
  for (var k = 0u; k < p.D; k++) { acc += (X[i * p.D + k] - mu[k]) * V[k * p.dpv + j]; }
  out[t] = acc;
}`,
  };

  // kNN scan: one invocation per query walks the candidates of its cluster's probe list and keeps the K best in
  // its own output row (insertion into the sorted row). `self`: the queries are the indexed points.
  const scanShader = (dpv, self) => `
struct SP { q0: u32, nq: u32, K: u32, np: u32, stride: u32, x0: u32, x1: u32, x2: u32 };
@group(0) @binding(0) var<uniform> s: SP;
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read> offs: array<u32>;
@group(0) @binding(3) var<storage, read> probes: array<u32>;
@group(0) @binding(4) var<storage, read> qc: array<u32>;
@group(0) @binding(5) var<storage, read_write> I: array<u32>;
@group(0) @binding(6) var<storage, read_write> D: array<f32>;
${self ? "" : "@group(0) @binding(7) var<storage, read> Q: array<vec4f>;"}
const DPV = ${dpv}u;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let qi = g.x + g.y * s.stride; if (qi >= s.nq) { return; }
  let q = s.q0 + qi;
  var qv: array<vec4f, ${dpv}>;
  for (var d = 0u; d < DPV; d++) { qv[d] = ${self ? "X" : "Q"}[q * DPV + d]; }
  let row = q * s.K;
  for (var j = 0u; j < s.K; j++) { D[row + j] = 1e30; I[row + j] = ${self ? "q" : "0u"}; }
  var thr = 1e30;
  let c = qc[q];
  for (var j = 0u; j < s.np; j++) {
    let pc = probes[c * s.np + j];
    let e = offs[pc + 1u];
    for (var t = offs[pc]; t < e; t++) {
      var acc = vec4f(0.0);
      let b = t * DPV;
      for (var d = 0u; d < DPV; d++) { let df = qv[d] - X[b + d]; acc += df * df; }
      let dd = acc.x + acc.y + acc.z + acc.w;
      if (dd < thr${self ? " && t != q" : ""}) {
        var pos = s.K - 1u;
        while (pos > 0u && D[row + pos - 1u] > dd) { D[row + pos] = D[row + pos - 1u]; I[row + pos] = I[row + pos - 1u]; pos--; }
        D[row + pos] = dd; I[row + pos] = t;
        thr = D[row + s.K - 1u];
      }
    }
  }
}`;

  // one NN-descent round, in place: the A nearest neighbours' A nearest neighbours as candidates. Rows of other
  // points may be read while their invocation rewrites them; any value read is a valid candidate.
  const refineShader = dpv => `
struct SP { q0: u32, nq: u32, K: u32, A: u32, stride: u32, x0: u32, x1: u32, x2: u32 };
@group(0) @binding(0) var<uniform> s: SP;
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;
const DPV = ${dpv}u;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let qi = g.x + g.y * s.stride; if (qi >= s.nq) { return; }
  let q = s.q0 + qi;
  var qv: array<vec4f, ${dpv}>;
  for (var d = 0u; d < DPV; d++) { qv[d] = X[q * DPV + d]; }
  let row = q * s.K;
  var thr = D[row + s.K - 1u];
  for (var a = 0u; a < s.A; a++) {
    let nb = I[row + a]; if (nb == q) { continue; }
    for (var b = 0u; b < s.A; b++) {
      let c = I[nb * s.K + b]; if (c == q) { continue; }
      var acc = vec4f(0.0);
      for (var d = 0u; d < DPV; d++) { let df = qv[d] - X[c * DPV + d]; acc += df * df; }
      let dd = acc.x + acc.y + acc.z + acc.w;
      if (dd >= thr) { continue; }
      var dup = false;
      for (var j = 0u; j < s.K; j++) { if (I[row + j] == c) { dup = true; break; } }
      if (dup) { continue; }
      var pos = s.K - 1u;
      while (pos > 0u && D[row + pos - 1u] > dd) { D[row + pos] = D[row + pos - 1u]; I[row + pos] = I[row + pos - 1u]; pos--; }
      D[row + pos] = dd; I[row + pos] = c;
      thr = D[row + s.K - 1u];
    }
  }
}`;

  class GPU {
    static async create() {
      const g = scope.navigator && scope.navigator.gpu;
      if (!g) return null;
      let adapter = null;
      try { adapter = await g.requestAdapter({ powerPreference: "high-performance" }); } catch (e) { return null; }
      if (!adapter) return null;
      const L = adapter.limits;
      if (L.maxStorageBuffersPerShaderStage < 8) return null;
      const device = await adapter.requestDevice({ requiredLimits: {
        maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
        maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension, maxStorageBuffersPerShaderStage: 8 } });
      const G = new GPU();
      G.device = device; G.q = device.queue;
      G.maxBuf = Math.min(L.maxBufferSize, L.maxStorageBufferBindingSize);
      const info = adapter.info || {};
      G.name = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ") || "WebGPU adapter";
      G.pipes = new Map(); G.lost = null; G.errors = [];
      device.lost.then(i => { G.lost = i.message || "device lost"; });
      device.onuncapturederror = e => { if (G.errors.length < 5) G.errors.push(e.error.message); };
      return G;
    }
    check() {
      if (this.lost) throw new Error("WebGPU device lost: " + this.lost);
      if (this.errors.length) { const m = this.errors.join("; "); this.errors = []; throw new Error("WebGPU error: " + m); }
    }
    buf(bytes, usage) {
      const size = Math.max(16, Math.ceil(bytes / 4) * 4);
      if (size > this.maxBuf) throw new Error(`needs a ${fmt(size / 1048576, 0)} MB GPU buffer; this adapter allows ${fmt(this.maxBuf / 1048576, 0)} MB`);
      return this.device.createBuffer({ size, usage });
    }
    write(buffer, arr, byteOffset = 0) {
      const CH = 32 << 20, bytes = arr.byteLength;
      for (let s = 0; s < bytes; s += CH) this.q.writeBuffer(buffer, byteOffset + s, arr.buffer, arr.byteOffset + s, Math.min(CH, bytes - s));
    }
    upload(arr, usage = GPUBufferUsage.STORAGE) {
      const b = this.buf(arr.byteLength, usage | GPUBufferUsage.COPY_DST);
      this.write(b, arr);
      return b;
    }
    // reads bytes [off, off + bytes) of a buffer into `out` (a typed array over the same range)
    async read(buffer, out, off = 0) {
      const CH = 64 << 20, bytes = out.byteLength;
      const st = this.device.createBuffer({ size: Math.min(CH, Math.ceil(bytes / 4) * 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const dst = new Uint8Array(out.buffer, out.byteOffset, bytes);
      for (let s = 0; s < bytes; s += CH) {
        const n = Math.min(CH, bytes - s), n4 = Math.ceil(n / 4) * 4;
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(buffer, off + s, st, 0, n4);
        this.q.submit([enc.finish()]);
        await st.mapAsync(GPUMapMode.READ, 0, n4);
        dst.set(new Uint8Array(st.getMappedRange(0, n4), 0, n), s);
        st.unmap();
      }
      st.destroy();
      this.check();
    }
    async pipe(code) {
      let p = this.pipes.get(code);
      if (!p) {
        const module = this.device.createShaderModule({ code });
        p = this.device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } }).catch(async e => {
          const info = await module.getCompilationInfo();
          throw new Error("shader: " + (info.messages.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ") || e.message));
        });
        this.pipes.set(code, p);
      }
      return p;
    }
    bind(pipe, bufs) {
      return this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    }
    uniform(bytes) { return this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); }
    // runs fn(base, count) -> (encodes and submits one dispatch) over [0, n) in batches sized to take about
    // `target` seconds each, so that no single submit runs long enough for the browser to reset the GPU
    async batched(n, first, target, st, stage, run) {
      let b = Math.max(WG, first), done = 0;
      while (done < n) {
        const m = Math.min(b, n - done), t0 = now();
        run(done, m);
        await this.q.onSubmittedWorkDone();
        this.check();
        const dt = Math.max(now() - t0, 1e-4);
        done += m;
        b = Math.max(WG, Math.min(Math.ceil(m * Math.min(4, target / dt) / WG) * WG, 1 << 22));
        if (stage) post({ type: "progress", stage, frac: done / n });
        if (st && st.cancel) throw new Error("cancelled");
      }
    }
    run1(pipe, bg, n) {
      const { wx, wy } = dims1(n);
      const enc = this.device.createCommandEncoder(), ps = enc.beginComputePass();
      ps.setPipeline(pipe); ps.setBindGroup(0, bg); ps.dispatchWorkgroups(wx, wy); ps.end();
      this.q.submit([enc.finish()]);
    }

    // nearest centroid of each row of X (n x DP), in chunks of rows; out: Int32Array, dmin optional
    async assign(X, n, DP, C, nc, out, dmin) {
      const dpv = DP / 4, pipe = await this.pipe(WGSL.assign);
      const rowsMax = Math.max(WG, Math.min(n, Math.floor(Math.min(64 << 20, this.maxBuf) / (DP * 4))));
      const bx = this.buf(rowsMax * DP * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST), bc = this.upload(C.subarray(0, nc * DP));
      const bo = this.buf(rowsMax * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC), u = this.uniform(16);
      const bg = this.bind(pipe, [u, bx, bc, bo]);
      const res = new Uint32Array(rowsMax * 2), rf = new Float32Array(res.buffer);
      // rows per dispatch from the work per row
      let per = Math.max(WG, Math.min(rowsMax, Math.floor(2e9 / (nc * DP) / WG) * WG));
      for (let s = 0; s < n; s += rowsMax) {
        const m = Math.min(rowsMax, n - s);
        this.write(bx, X.subarray(s * DP, (s + m) * DP));
        // each dispatch covers rows [b0, b0 + cnt) of the chunk by its own uniform and a view of the buffers
        for (let b0 = 0; b0 < m; b0 += per) {
          const cnt = Math.min(per, m - b0), { wx, wy, stride } = dims1(cnt);
          const uu = this.uniform(16);
          this.q.writeBuffer(uu, 0, new Uint32Array([cnt, nc, dpv, stride]));
          const bgv = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uu } }, { binding: 1, resource: { buffer: bx, offset: b0 * DP * 4, size: cnt * DP * 4 } },
            { binding: 2, resource: { buffer: bc } }, { binding: 3, resource: { buffer: bo, offset: b0 * 8, size: cnt * 8 } }] });
          const enc = this.device.createCommandEncoder(), ps = enc.beginComputePass();
          ps.setPipeline(pipe); ps.setBindGroup(0, bgv); ps.dispatchWorkgroups(wx, wy); ps.end();
          this.q.submit([enc.finish()]);
          const t0 = now();
          await this.q.onSubmittedWorkDone();
          uu.destroy();
          const dt = now() - t0;
          if (dt > 0.5) per = Math.max(WG, Math.floor(per / 2 / WG) * WG); else if (dt < 0.1) per = Math.min(rowsMax, per * 2);
        }
        await this.read(bo, res.subarray(0, m * 2));
        for (let i = 0; i < m; i++) { out[s + i] = res[2 * i]; if (dmin) dmin[s + i] = rf[2 * i + 1]; }
        post({ type: "progress", stage: "clustering", frac: (s + m) / n });
      }
      void bg; bx.destroy(); bc.destroy(); bo.destroy(); u.destroy();
      this.check();
    }

    // Y = (X - mu) V for all rows of the table, chunk by chunk
    async project(d, mu, Vp, DP, Y) {
      const D = d.D, dpv = DP / 4, pipe = await this.pipe(WGSL.project);
      const rowsMax = Math.max(1, Math.min(d.N, Math.floor(Math.min(48 << 20, this.maxBuf) / (Math.max(D, DP) * 4))));
      const bx = this.buf(rowsMax * D * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const bm = this.upload(mu), bv = this.upload(vkLayout(Vp, D, DP));
      const bo = this.buf(rowsMax * DP * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC), u = this.uniform(16);
      const bg = this.bind(pipe, [u, bx, bm, bv, bo]);
      let per = Math.max(1, Math.min(rowsMax, Math.floor(2e9 / (D * DP))));
      for (let c = 0; c < d.chunks.length; c++) {
        const rows = d.cstart[c + 1] - d.cstart[c];
        for (let r = 0; r < rows; r += per) {
          const m = Math.min(per, rows - r), { wx, wy, stride } = dims1(m * dpv);
          this.write(bx, d.chunks[c].subarray(r * D, (r + m) * D));
          this.q.writeBuffer(u, 0, new Uint32Array([m, D, dpv, stride]));
          const enc = this.device.createCommandEncoder(), ps = enc.beginComputePass();
          ps.setPipeline(pipe); ps.setBindGroup(0, bg); ps.dispatchWorkgroups(wx, wy); ps.end();
          this.q.submit([enc.finish()]);
          const t0 = now();
          await this.read(bo, Y.subarray((d.cstart[c] + r) * DP, (d.cstart[c] + r + m) * DP));
          const dt = now() - t0;
          if (dt > 0.5) per = Math.max(1, per >> 1); else if (dt < 0.1) per = Math.min(rowsMax, per * 2);
          post({ type: "progress", stage: "PCA projection", frac: (d.cstart[c] + r + m) / d.N });
        }
      }
      bx.destroy(); bm.destroy(); bv.destroy(); bo.destroy(); u.destroy();
      this.check();
    }

    // index buffers shared by the self scan and the query scan
    indexBuffers(X, offs, probes) {
      return { bx: this.upload(X), boffs: this.upload(new Uint32Array(offs.buffer, offs.byteOffset, offs.length)),
        bprobes: this.upload(new Uint32Array(probes.buffer, probes.byteOffset, probes.length)) };
    }

    // self kNN of the clustered points: I (N x K) and squared distances, nearest first
    async knnSelf(R, N, DP, K, o, st) {
      const dpv = DP / 4;
      const { probes, np } = buildProbes(R.C, R.nc, DP, o.nprobe);
      const ib = this.indexBuffers(R.X, R.offs, probes);
      const qc = new Uint32Array(N);
      for (let c = 0; c < R.nc; c++) qc.fill(c, R.offs[c], R.offs[c + 1]);
      const bqc = this.upload(qc);
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
      const bi = this.buf(N * K * 4, usage), bd = this.buf(N * K * 4, usage), u = this.uniform(32);
      const pipe = await this.pipe(scanShader(dpv, true));
      const bg = this.bind(pipe, [u, ib.bx, ib.boffs, ib.bprobes, bqc, bi, bd]);
      const t0 = now();
      await this.batched(N, 1024, 0.15, st, "kNN", (q0, m) => {
        const { stride } = dims1(m);
        this.q.writeBuffer(u, 0, new Uint32Array([q0, m, K, np, stride, 0, 0, 0]));
        this.run1(pipe, bg, m);
      });
      LOG(`kNN scan done (GPU, ${np} probes, ${fmt(now() - t0)}s)`);
      for (let r = 0; r < o.refine; r++) {
        const A = Math.min(K, o.refineA), rp = await this.pipe(refineShader(dpv)), rbg = this.bind(rp, [u, ib.bx, bi, bd]);
        await this.batched(N, 4096, 0.15, st, "kNN refinement", (q0, m) => {
          const { stride } = dims1(m);
          this.q.writeBuffer(u, 0, new Uint32Array([q0, m, K, A, stride, 0, 0, 0]));
          this.run1(rp, rbg, m);
        });
        LOG(`kNN refinement round ${r + 1} done`);
      }
      const I = new Int32Array(N * K), Dd = new Float32Array(N * K);
      await this.read(bi, I); await this.read(bd, Dd);
      for (const b of [ib.bx, ib.boffs, ib.bprobes, bqc, bi, bd, u]) b.destroy();
      return { I, Dd, probes, np };
    }

    // kNN of queries (sorted by cluster, qc = cluster of each) against an index
    async knnQuery(X, offs, probes, np, DP, Q, qc, n, K, st) {
      const dpv = DP / 4;
      const ib = this.indexBuffers(X, offs, probes);
      const bq = this.upload(Q), bqc = this.upload(qc);
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
      const bi = this.buf(n * K * 4, usage), bd = this.buf(n * K * 4, usage), u = this.uniform(32);
      const pipe = await this.pipe(scanShader(dpv, false));
      const bg = this.bind(pipe, [u, ib.bx, ib.boffs, ib.bprobes, bqc, bi, bd, bq]);
      await this.batched(n, 1024, 0.15, st, "kNN", (q0, m) => {
        const { stride } = dims1(m);
        this.q.writeBuffer(u, 0, new Uint32Array([q0, m, K, np, stride, 0, 0, 0]));
        this.run1(pipe, bg, m);
      });
      const I = new Int32Array(n * K), Dd = new Float32Array(n * K);
      await this.read(bi, I); await this.read(bd, Dd);
      for (const b of [ib.bx, ib.boffs, ib.bprobes, bq, bqc, bi, bd, u]) b.destroy();
      return { I, Dd };
    }

    // ---- the optimisation -----------------------------------------------------------------------
    // Field resources for a padded size P: two P x P buffers of two complex numbers per cell, the kernel table,
    // twiddles, and per FFT pass a uniform and bind groups for both directions.
    async makeField(P, pipes) {
      const dev = this.device, S = GPUBufferUsage.STORAGE;
      const f = { P, H: P / 2 + 1, h: 0, W8: Math.ceil(P / 8) };
      f.A = this.buf(P * P * 16, S); f.B = this.buf(P * P * 16, S);
      f.ktab = this.buf(f.H * f.H * 16, S);
      const tw = new Float32Array(2 * P);
      for (let t = 0; t < P; t++) { tw[2 * t] = Math.cos(2 * Math.PI * t / P); tw[2 * t + 1] = -Math.sin(2 * Math.PI * t / P); }
      f.tw = this.upload(tw);
      f.passes = [];
      const G1 = P / 2 + 1;   // rows / columns of the density and of the field that is read back
      f.L8 = Math.ceil(G1 / 8);
      for (let axis = 0; axis < 2; axis++) {
        const list = fftPasses(P);
        for (let j = 0; j < list.length; j++) {
          const { r, n, s } = list[j], i = f.passes.length, ps = { axis, odd: i & 1, us: [] };
          const mk = nz => {
            const u = this.uniform(32); ps.us.push(u);
            this.q.writeBuffer(u, 0, new Uint32Array([P, axis, s, n, r, nz, 0, 0]));
            return { ab: this.bind(pipes.fft, [u, f.A, f.B, f.tw]), ba: this.bind(pipes.fft, [u, f.B, f.A, f.tw]) };
          };
          ps.full = mk(P);
          // first column pass after row passes that ran on rows < 8 * L8 only: rows from G + 1 on read as zero
          ps.masked = axis === 1 && j === 0 ? mk(G1) : ps.full;
          f.passes.push(ps);
        }
      }
      if (f.passes.length & 1) throw new Error("odd number of FFT passes");
      f.ku = [0, 1, 2].map(() => this.uniform(32));
      f.kfill = f.ku.map(u => this.bind(pipes.kfill, [u, f.A]));
      f.kstore = f.ku.map(u => this.bind(pipes.kstore, [u, f.A, f.ktab]));
      f.destroy = () => { for (const b of [f.A, f.B, f.ktab, f.tw, ...f.ku, ...f.passes.flatMap(p => p.us)]) b.destroy(); };
      void dev;
      return f;
    }

    // Y: positions (cluster order, updated in place at the end), graph: merged CSR, mass: Float32Array or null
    async tsne(Y, N, graph, mass, o, st, onFrame) {
      const dev = this.device, S = GPUBufferUsage.STORAGE, SRC = GPUBufferUsage.COPY_SRC;
      const names = ["bbox1", "bbox2", "zsum1", "zsum2", "splat", "load", "fft", "kfill", "kstore", "mul", "force", "update"];
      const pl = {};
      await Promise.all(names.map(async n => { pl[n] = await this.pipe(WGSL[n]); }));
      const E = graph.eidx.length;
      const edges = new Uint32Array(2 * E), ewb = new Uint32Array(graph.ew.buffer, graph.ew.byteOffset, E);
      for (let e = 0; e < E; e++) { edges[2 * e] = graph.eidx[e]; edges[2 * e + 1] = ewb[e]; }
      const bEdges = this.upload(edges), bEoff = this.upload(graph.eoff);
      let mtot = N;
      if (mass) { mtot = 0; for (let i = 0; i < N; i++) mtot += mass[i]; }
      const bMass = this.upload(mass || new Float32Array(N).fill(1));
      const bY = this.upload(Y, S | SRC);
      const ug = new Float32Array(4 * N); for (let i = 0; i < N; i++) { ug[4 * i + 2] = 1; ug[4 * i + 3] = 1; }
      const bUG = this.upload(ug);
      const bF = this.buf(N * 16, S | SRC), bZM = this.buf(N * 8, S);
      const nstrip = Math.ceil(N / 1024);
      const bPart = this.buf(nstrip * 16, S), bRed = this.buf(32, S | SRC | GPUBufferUsage.COPY_DST);
      const uOP = this.uniform(64);
      const d1 = dims1(N), ws = Math.ceil(nstrip / WG);
      const bg = {
        bbox1: this.bind(pl.bbox1, [uOP, bY, bPart]), bbox2: this.bind(pl.bbox2, [uOP, bPart, bRed]),
        zsum1: this.bind(pl.zsum1, [uOP, bZM, bPart]), zsum2: this.bind(pl.zsum2, [uOP, bPart, bRed]),
        update: this.bind(pl.update, [uOP, bRed, bF, bZM, bUG, bY]),
      };
      const own = [bEdges, bEoff, bMass, bY, bUG, bF, bZM, bPart, bRed, uOP];
      let field = null, bGrid = null, gridCells = 0, gbg = null;
      const opData = new ArrayBuffer(64), opU = new Uint32Array(opData), opF = new Float32Array(opData);
      const lr = o.lr > 0 ? o.lr : Math.max(200, N / o.ee);
      const total = o.eeIters + o.iters;
      const scale = 2147483648 / mtot;
      const rbPool = [];
      const getRb = () => rbPool.pop() || dev.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const bboxPasses = ps => {
        ps.setPipeline(pl.bbox1); ps.setBindGroup(0, bg.bbox1); ps.dispatchWorkgroups(ws);
        ps.setPipeline(pl.bbox2); ps.setBindGroup(0, bg.bbox2); ps.dispatchWorkgroups(1);
      };
      // mode 0: all lines; 1: forward transform of the density (input rows > G are zero); 2: transform whose
      // output is read at columns <= G only
      const fftRun = (ps, f, fromA, mode) => {
        ps.setPipeline(pl.fft);
        for (const p of f.passes) {
          const bgs = mode === 1 ? p.masked : p.full;
          ps.setBindGroup(0, (p.odd ? !fromA : fromA) ? bgs.ab : bgs.ba);
          if (mode === 1 && p.axis === 0) ps.dispatchWorkgroups(f.W8, f.L8);
          else if (mode === 2 && p.axis === 1) ps.dispatchWorkgroups(f.L8, f.W8);
          else ps.dispatchWorkgroups(f.W8, f.W8);
        }
      };
      const readRed = async rb => {
        await rb.mapAsync(GPUMapMode.READ);
        const v = new Float32Array(rb.getMappedRange().slice(0));
        rb.unmap(); rbPool.push(rb);
        return v;
      };
      try {
        // bounding box of the start positions
        opU.set([N, 16, 32, d1.stride, nstrip, 0, 0, 0]); this.q.writeBuffer(uOP, 0, opData);
        { const enc = dev.createCommandEncoder(), ps = enc.beginComputePass(); bboxPasses(ps); ps.end();
          const rb = getRb(); enc.copyBufferToBuffer(bRed, 0, rb, 0, 32); this.q.submit([enc.finish()]);
          var known = await readRed(rb); }
        const extOf = v => Math.max(v[2] - v[0], v[3] - v[1]);
        let ext = extOf(known), growth = 1, Zlast = 0;
        const inflight = [];
        let gcur = null, tFrame = 0, framePending = false, tLog = now(), itLog = 0;
        const frameBuf = dev.createBuffer({ size: Math.ceil(N * 8 / 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        own.push(frameBuf);
        const lag = Math.max(0, o.lag | 0);
        for (let it = 0; it < total; it++) {
          // with lag 0 every iteration waits for the bounding box the previous one left; with lag L up to L
          // iterations are in flight and the grid is sized for the extent predicted from the last known ones
          while (inflight.length > lag) {
            const v = await inflight.shift();
            const e2 = extOf(v);
            if (!isFinite(e2) || !isFinite(v[4])) throw new Error("the embedding diverged");
            growth = Math.max(1, e2 / Math.max(ext, 1e-12)); ext = e2; Zlast = v[4];
            this.check();
          }
          if (st.cancel) throw new Error("cancelled");
          const ee = it < o.eeIters;
          const pred = lag ? ext * Math.pow(Math.min(growth, 1.5), inflight.length + 1) * 1.1 : ext;
          gcur = gridFor(pred, o, gcur);
          const { G, h } = gcur, P = 2 * G;
          let kdirty = false;
          if (!field || field.P !== P) {
            // a larger grid may not fit in GPU memory: then the largest that did stays, and h grows instead
            const old = field;
            dev.pushErrorScope("out-of-memory");
            let nf = null, err = null;
            try { nf = await this.makeField(P, pl); } catch (e) { err = e; }
            const oom = await dev.popErrorScope();
            if ((oom || err) && old && P > old.P) {
              if (nf) nf.destroy();
              o.maxGrid = old.P;
              LOG(`a ${P} x ${P} grid does not fit on this GPU (${oom ? "out of memory" : err.message}): staying at ${old.P}, h grows instead`);
              gcur = gridFor(pred, o, null);
              it--; continue;
            }
            if (err) throw err;
            if (oom) throw new Error("out of GPU memory for the " + P + " x " + P + " grid");
            if (old) old.destroy();
            field = nf; gbg = null;
          }
          if ((G + 1) * (G + 1) > gridCells) {
            if (bGrid) bGrid.destroy();
            gridCells = (G + 1) * (G + 1);
            bGrid = this.buf(gridCells * 4, S | GPUBufferUsage.COPY_DST);
            gbg = null;
          }
          if (!gbg) gbg = {
            splat: this.bind(pl.splat, [uOP, bY, bMass, bRed, bGrid]), load: this.bind(pl.load, [uOP, bGrid, field.A]),
            mul: this.bind(pl.mul, [uOP, field.A, field.ktab, field.B]),
            force: this.bind(pl.force, [uOP, bY, bMass, bRed, field.B, bEoff, bEdges, bF, bZM]),
          };
          if (field.h !== h) {
            field.h = h; kdirty = true;
            for (let k = 0; k < 3; k++) {
              const kb = new ArrayBuffer(32); new Uint32Array(kb).set([P, k, 0, 0]); new Float32Array(kb).set([h, 1 / (P * P), 0, 0], 4);
              this.q.writeBuffer(field.ku[k], 0, kb);
            }
          }
          const enc = dev.createCommandEncoder();
          opU.set([N, G, P, d1.stride, nstrip, it === o.eeIters - 1 ? 1 : 0, 0, 0]);
          opF.set([h, scale, ee ? o.ee : o.exag, ee ? 0.5 : 0.8, lr, 1 / (1 + h * h), 1 / (1 + 2 * h * h), 0], 8);
          this.q.writeBuffer(uOP, 0, opData);
          enc.clearBuffer(bGrid, 0, (G + 1) * (G + 1) * 4);
          let ps = enc.beginComputePass();
          if (kdirty) for (let k = 0; k < 3; k++) {
            ps.setPipeline(pl.kfill); ps.setBindGroup(0, field.kfill[k]); ps.dispatchWorkgroups(field.W8, field.W8);
            fftRun(ps, field, true, 0);
            ps.setPipeline(pl.kstore); ps.setBindGroup(0, field.kstore[k]); ps.dispatchWorkgroups(Math.ceil(field.H / 8), Math.ceil(field.H / 8));
          }
          ps.setPipeline(pl.splat); ps.setBindGroup(0, gbg.splat); ps.dispatchWorkgroups(d1.wx, d1.wy);
          ps.setPipeline(pl.load); ps.setBindGroup(0, gbg.load); ps.dispatchWorkgroups(field.W8, field.L8);
          fftRun(ps, field, true, 1);
          ps.setPipeline(pl.mul); ps.setBindGroup(0, gbg.mul); ps.dispatchWorkgroups(field.W8, field.W8);
          fftRun(ps, field, false, 2);
          ps.setPipeline(pl.force); ps.setBindGroup(0, gbg.force); ps.dispatchWorkgroups(d1.wx, d1.wy);
          ps.setPipeline(pl.zsum1); ps.setBindGroup(0, bg.zsum1); ps.dispatchWorkgroups(ws);
          ps.setPipeline(pl.zsum2); ps.setBindGroup(0, bg.zsum2); ps.dispatchWorkgroups(1);
          const chk = o.checkGrad > 0 && (it === o.eeIters - 1 || it === total - 1);
          let cy = null, cf = null, cr = null;
          if (chk) {   // positions and field forces before the update, for the exact comparison
            ps.end();
            const mk = n => dev.createBuffer({ size: n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            cy = mk(N * 8); cf = mk(N * 16); cr = mk(32);
            enc.copyBufferToBuffer(bY, 0, cy, 0, N * 8); enc.copyBufferToBuffer(bF, 0, cf, 0, N * 16); enc.copyBufferToBuffer(bRed, 0, cr, 0, 32);
            ps = enc.beginComputePass();
          }
          ps.setPipeline(pl.update); ps.setBindGroup(0, bg.update); ps.dispatchWorkgroups(d1.wx, d1.wy);
          bboxPasses(ps);
          ps.end();
          const rb = getRb();
          enc.copyBufferToBuffer(bRed, 0, rb, 0, 32);
          const tn = now();
          const wantFrame = !framePending && (tn - tFrame > o.frameMs / 1000 || it === total - 1);
          if (wantFrame) enc.copyBufferToBuffer(bY, 0, frameBuf, 0, N * 8);
          this.q.submit([enc.finish()]);
          inflight.push(readRed(rb));
          if (wantFrame) {
            framePending = true; tFrame = tn;
            const itf = it + 1;
            frameBuf.mapAsync(GPUMapMode.READ).then(() => {
              const y = new Float32Array(frameBuf.getMappedRange().slice(0, N * 8));
              frameBuf.unmap(); framePending = false;
              onFrame(y, itf, total);
            }).catch(() => { framePending = false; });
          }
          if (chk) {
            await Promise.all([cy.mapAsync(GPUMapMode.READ), cf.mapAsync(GPUMapMode.READ), cr.mapAsync(GPUMapMode.READ)]);
            const yy = new Float32Array(cy.getMappedRange().slice(0)), ff = new Float32Array(cf.getMappedRange().slice(0)), rr = new Float32Array(cr.getMappedRange().slice(0));
            const gp = new Float32Array(2 * N); for (let i = 0; i < N; i++) { gp[2 * i] = ff[4 * i + 2]; gp[2 * i + 1] = ff[4 * i + 3]; }
            LOG(`grad check it ${it}: ${checkGrad(yy, N, mass, gp, rr[4], o.checkGrad)} (h=${fmt(h, 3)}, P=${P})`);
            cy.destroy(); cf.destroy(); cr.destroy();
          }
          if (it % 100 === 0 || it === total - 1) {
            // timing over the iterations since the last line (submits are asynchronous)
            const v = await inflight[inflight.length - 1];
            const t = now(), dt = (t - tLog) / Math.max(1, it - itLog); tLog = t; itLog = it;
            LOG(`iter ${it}  extent ${fmt(extOf(v), 2)}  grid ${P}  h ${fmt(h, 3)}  Z/N ${(v[4] / N).toPrecision(4)}  (${fmt(1e3 * dt, 1)} ms/iter)`);
          }
        }
        while (inflight.length) await inflight.shift();
        while (framePending) await tick();
        await this.read(bY, Y);
        void Zlast;
      } finally {
        for (const b of own) b.destroy();
        if (bGrid) bGrid.destroy();
        if (field) field.destroy();
        for (const b of rbPool) b.destroy();
      }
    }
  }

  // ---------------------------------------------------------------------------------------------
  // The session: files in, a map and a model out; later files are placed on the model
  // ---------------------------------------------------------------------------------------------
  const S = { cancel: false, busy: false, helpers: null, gpu: undefined, model: null, pts: null, files: [], qix: null };

  async function getGpu(o) {
    if (o.backend === "cpu") return null;
    if (S.gpu === undefined || (S.gpu && S.gpu.lost)) {
      try { S.gpu = await GPU.create(); } catch (e) { S.gpu = null; LOG("WebGPU unavailable: " + (e.message || e)); }
    }
    return S.gpu;
  }

  function capDims(DP, N, gpu) {
    // the PCA coordinates are one GPU buffer: fewer dimensions if N x DP does not fit
    if (!gpu) return DP;
    const fit = Math.floor(gpu.maxBuf / (4 * N) / 8) * 8;
    if (fit < 8) throw new Error(`${N} points do not fit this GPU's buffer limit`);
    if (fit < DP) { LOG(`PCA dimensions reduced from ${DP} to ${fit} to fit the GPU buffer limit (${fmt(gpu.maxBuf / 1048576, 0)} MB)`); return fit; }
    return DP;
  }

  function postPoints(extra) {
    const p = S.pts;
    post(Object.assign({ type: "points", N: p.N, pos: p.pos.slice(), fileOf: p.fileOf.slice(), kind: p.kind.slice(), files: S.files.slice(), hasModel: !!S.model }, extra || {}));
  }

  async function build(files, opts, names) {
    const o = Object.assign({}, DEFAULTS, opts || {});
    const st = S; st.cancel = false;
    const gpu = await getGpu(o);
    const tAll = now();
    post({ type: "status", backend: gpu ? "WebGPU: " + gpu.name : "CPU (no WebGPU adapter)" , gpu: !!gpu });
    LOG(`fastsne web: ${gpu ? "WebGPU (" + gpu.name + ")" : "CPU"}; reading ${files.length} file${files.length > 1 ? "s" : ""}, ${fmt(files.reduce((s, f) => s + f.size, 0) / 1e6)} MB`);
    const d = await readInputs(files, f => post({ type: "progress", stage: "reading", frac: f }), o, names);
    const N = d.N, D = d.D;
    LOG(`parsed ${N} rows x ${D} cols (${d.bad} lines skipped)`);
    if (N < 8) throw new Error("need at least 8 rows");
    if (st.cancel) throw new Error("cancelled");
    const K = Math.min(o.k, N - 1);
    let DP = Math.max(8, Math.ceil(Math.min(o.pca, D) / 8) * 8);
    DP = capDims(DP, N, gpu);
    if (DP < o.pca) o.pca = Math.min(o.pca, DP);
    const mode = o.transform === "clr" ? 0 : o.transform === "sqrt" ? 1 : 2;
    // largest padded grid: on the GPU two buffers of 16 bytes per cell (4096^2: 2 x 268 MB), on the CPU by time
    if (o.maxGrid <= 0) o.maxGrid = gpu ? (gpu.maxBuf >= 4096 * 4096 * 16 ? 4096 : gpu.maxBuf >= 2048 * 2048 * 16 ? 2048 : 1024) : 2048;
    const { Y: Yp, mu, Vp } = await transformPca(d, o, DP, mode, gpu);
    d.chunks = null;
    LOG(`transform + PCA done (${DP} dims)`);
    if (st.cancel) throw new Error("cancelled");
    const R = await clusterPoints(Yp, N, DP, o, gpu);
    S.files = files.map((f, i) => ({ name: (names && names[i]) || f.name || "file " + (i + 1), rows: d.rowsPerFile[i], kind: "reference" }));
    S.model = null; S.qix = null;
    S.pts = { N, ids: d.ids, idoff: d.idoff, fileOf: d.fileOf, kind: new Uint8Array(N), pos: new Float32Array(2 * N), nn: null };
    post({ type: "points", N, pos: null, fileOf: d.fileOf.slice(), kind: S.pts.kind.slice(), files: S.files.slice(), hasModel: false, building: true });
    const tk = now();
    const kn = gpu ? await gpu.knnSelf(R, N, DP, K, o, st) : await knnCpu(R, N, DP, K, o, st);
    LOG(`kNN done in ${fmt(now() - tk)}s`);
    if (o.checkKnn > 0) LOG(`kNN recall@${K} = ${fmt(checkKnn(R.X, N, DP, K, kn.I, Math.min(o.checkKnn, N), o.seed), 3)} (${Math.min(o.checkKnn, N)} queries)`);
    const mass = await affinities(kn.I, kn.Dd, N, K, o);
    const graph = mergedGraph(kn.I, kn.Dd, N, K);
    kn.I = kn.Dd = null;
    LOG(`graph: ${graph.eidx.length} edges (${fmt(graph.eidx.length / N)} per point)`);
    // init: first two PCs scaled to std 1e-4
    const Y = new Float32Array(2 * N);
    let sd = 0;
    for (let i = 0; i < N; i++) sd += R.X[i * DP] * R.X[i * DP];
    const sc = 1e-4 / Math.max(Math.sqrt(sd / N), 1e-12);
    for (let i = 0; i < N; i++) { Y[2 * i] = R.X[i * DP] * sc; Y[2 * i + 1] = R.X[i * DP + 1] * sc; }
    const perm = R.perm;
    const unperm = y => { const p = new Float32Array(2 * N); for (let i = 0; i < N; i++) { const r = perm[i]; p[2 * r] = y[2 * i]; p[2 * r + 1] = y[2 * i + 1]; } return p; };
    const onFrame = (y, it, total) => { const p = unperm(y); post({ type: "frame", pos: p, it, total }, [p.buffer]); };
    const to = now();
    if (gpu) await gpu.tsne(Y, N, graph, mass, o, st, onFrame); else await runTsneCpu(Y, N, graph, mass, o, st, onFrame);
    LOG(`optimisation done in ${fmt(now() - to)}s`);
    S.model = { N, D, DP, nc: R.nc, mode, mu, Vp, C: R.C, offs: R.offs, X: R.X, Y, perm, probes: kn.probes, np: kn.np };
    S.pts.pos = unperm(Y);
    postPoints();
    LOG(`done: ${N} points in ${fmt(now() - tAll)}s`);
  }

  // new files onto the model: same transform + PCA, nearest reference cluster, kNN against the reference's
  // inverted file, then each point goes to the attraction minimum over its neighbours' positions
  async function place(files, opts, names) {
    const o = Object.assign({}, DEFAULTS, opts || {});
    const m = S.model, st = S; st.cancel = false;
    if (!m) throw new Error("no map to place on");
    const gpu = await getGpu(o);
    const t0 = now();
    // sequences are counted with the k of the map's table (136 columns: 4-mers)
    const d = await readInputs(files, f => post({ type: "progress", stage: "reading", frac: f }), { kmer: kmerOfColumns(m.D) || o.kmer, minLen: o.minLen }, names, true);
    const fileRows = (f, i) => ({ name: (names && names[i]) || f.name || "file", rows: d.rowsPerFile[i], kind: "placed" });
    if (d.N === 0) {
      LOG(`nothing to place: no rows in ${files.length > 1 ? "these files" : (names && names[0]) || files[0].name}`);
      files.forEach((f, i) => S.files.push(fileRows(f, i)));
      postPoints({ justPlaced: true });
      return;
    }
    if (d.D !== m.D) throw new Error(`input has ${d.D} columns, the map expects ${m.D}`);
    const n = d.N, DP = m.DP, nc = m.nc, K = Math.min(o.projK, m.N);
    LOG(`placing ${n} rows on the map (${m.N} reference points)`);
    for (let c = 0; c < d.chunks.length; c++) transformRows(d.chunks[c], d.cstart[c + 1] - d.cstart[c], d.D, m.mode);
    const Q = await pcaProject(d, m.mu, m.Vp, DP, gpu);
    d.chunks = null;
    const a = new Int32Array(n);
    if (gpu) await gpu.assign(Q, n, DP, m.C, nc, a, null);
    else for (let s = 0; s < n; s += 4096) { assignPoints(Q.subarray(s * DP, Math.min(n, s + 4096) * DP), null, Math.min(4096, n - s), DP, m.C, nc, a.subarray(s), null); post({ type: "progress", stage: "nearest cluster", frac: s / n }); await tick(); if (st.cancel) throw new Error("cancelled"); }
    const qoffs = new Int32Array(nc + 1);
    for (let i = 0; i < n; i++) qoffs[a[i] + 1]++;
    for (let c = 0; c < nc; c++) qoffs[c + 1] += qoffs[c];
    const pm = new Int32Array(n), qc = new Uint32Array(n);
    { const cur = qoffs.slice(0, nc); for (let i = 0; i < n; i++) { const p = cur[a[i]]++; pm[p] = i; qc[p] = a[i]; } }
    const Qs = new Float32Array(n * DP);
    for (let i = 0; i < n; i++) Qs.set(Q.subarray(pm[i] * DP, (pm[i] + 1) * DP), i * DP);
    if (!m.probes || m.np !== Math.min(o.nprobe, nc)) { const b = buildProbes(m.C, nc, DP, o.nprobe); m.probes = b.probes; m.np = b.np; }
    let I, Dd;
    if (gpu) ({ I, Dd } = await gpu.knnQuery(m.X, m.offs, m.probes, m.np, DP, Qs, qc, n, K, st));
    else {
      if (!S.qix) S.qix = makeScanIndex(m.X, m.offs, nc, DP);
      I = new Int32Array(n * K); Dd = new Float32Array(n * K);
      const nh = Helpers.count(S.qix.X.byteLength + S.qix.Xt.byteLength);
      if (nh >= 2 && n > 2000) {
        const H = new Helpers(nh); st.helpers = H;
        await H.start(S.qix, m.probes, m.np);
        const jobs = clusterJobs(c => qoffs[c + 1] - qoffs[c], nc, Math.max(500, Math.ceil(n / (nh * 16))));
        let done = 0;
        await H.run(jobs, j => {
          const q = Qs.slice(qoffs[j.c0] * DP, qoffs[j.c1] * DP), qo = new Int32Array(j.c1 - j.c0 + 1);
          for (let c = j.c0; c <= j.c1; c++) qo[c - j.c0] = qoffs[c] - qoffs[j.c0];
          return [{ type: "query", c0: j.c0, c1: j.c1, K, Q: q, qoffs: qo }, [q.buffer]];
        }, (j, r) => { I.set(r.I, qoffs[j.c0] * K); Dd.set(r.Dd, qoffs[j.c0] * K); done += qoffs[j.c1] - qoffs[j.c0]; post({ type: "progress", stage: "kNN", frac: done / n }); });
        H.stop(); st.helpers = null;
      } else {
        let tl = now();
        for (let c = 0; c < nc; c++) {
          scanCluster(S.qix, m.probes, m.np, c, Qs, qoffs[c], qoffs[c + 1], K, -1, I, Dd, qoffs[c]);
          if (now() - tl > 0.1) { tl = now(); post({ type: "progress", stage: "kNN", frac: qoffs[c + 1] / n }); await tick(); if (st.cancel) throw new Error("cancelled"); }
        }
      }
    }
    const pos = new Float32Array(2 * n), nn = new Float32Array(n), lp = Math.log(o.projPerp);
    for (let i = 0; i < n; i++) {
      nn[pm[i]] = Math.sqrt(Dd[i * K]);
      perplexityRow(Dd, i * K, K, lp, false, 1);
      placePoint(I, Dd, i * K, K, m.Y, pos, 2 * pm[i]);
    }
    // append to the points
    const p = S.pts, N0 = p.N, N1 = N0 + n, f0 = S.files.length;
    const cat = (T, a0, a1) => { const r = new T(a0.length + a1.length); r.set(a0); r.set(a1, a0.length); return r; };
    const idoff = new Float64Array(N1 + 1); idoff.set(p.idoff.subarray(0, N0 + 1));
    for (let i = 1; i <= n; i++) idoff[N0 + i] = p.idoff[N0] + d.idoff[i];
    const fileOf = new Uint32Array(N1); fileOf.set(p.fileOf); for (let i = 0; i < n; i++) fileOf[N0 + i] = f0 + d.fileOf[i];
    const kind = new Uint8Array(N1); kind.set(p.kind); kind.fill(1, N0);
    const nnAll = new Float32Array(N1).fill(NaN); if (p.nn) nnAll.set(p.nn); nnAll.set(nn, N0);
    S.pts = { N: N1, ids: cat(Uint8Array, p.ids.subarray(0, p.idoff[N0]), d.ids), idoff, fileOf, kind, pos: cat(Float32Array, p.pos, pos), nn: nnAll };
    files.forEach((f, i) => S.files.push(fileRows(f, i)));
    postPoints({ justPlaced: true });
    LOG(`placed ${n} points in ${fmt(now() - t0)}s (${fmt(n / (now() - t0), 0)} points/s)`);
  }

  // a model saved by the native builds (--save-model) or by this page: the reference points have no ids
  async function loadModel(file) {
    const hd = new DataView(await file.slice(0, 52).arrayBuffer());
    const mg = String.fromCharCode(...new Uint8Array(hd.buffer, 0, 8));
    if (mg === "FSNEMDL2") throw new Error("spherical models are not supported in the browser yet");
    if (mg !== "FSNEMDL1") throw new Error(`${file.name} is not a fastsne model`);
    const h = i => Number(hd.getBigInt64(8 + 8 * i, true));
    const N = h(0), D = h(1), DP = h(2), nc = h(3), mode = h(4);
    let off = 48;
    const rd = async (T, n) => { const a = new T(await file.slice(off, off + n * 4).arrayBuffer()); off += n * 4; if (a.length !== n) throw new Error("model file truncated"); return a; };
    const mu = await rd(Float32Array, D), Vp = await rd(Float32Array, D * DP), C = await rd(Float32Array, nc * DP), offs = await rd(Int32Array, nc + 1);
    const X = await rd(Float32Array, N * DP), Y = await rd(Float32Array, N * 2);
    S.model = { N, D, DP, nc, mode, mu, Vp, C, offs, X, Y, perm: null, probes: null, np: 0 };
    S.qix = null;
    S.files = [{ name: file.name, rows: N, kind: "reference" }];
    S.pts = { N, ids: new Uint8Array(0), idoff: new Float64Array(N + 1), fileOf: new Uint32Array(N), kind: new Uint8Array(N), pos: Y.slice(), nn: null };
    LOG(`model: ${N} reference points, ${D} -> ${DP} dims, ${nc} clusters`);
    postPoints();
  }

  function modelBlob() {
    const m = S.model;
    const hdr = new ArrayBuffer(48);
    new Uint8Array(hdr).set([..."FSNEMDL1"].map(c => c.charCodeAt(0)));
    const dv = new DataView(hdr);
    [m.N, m.D, m.DP, m.nc, m.mode].forEach((v, i) => dv.setBigInt64(8 + 8 * i, BigInt(v), true));
    return new Blob([hdr, m.mu, m.Vp, m.C, m.offs, m.X, m.Y], { type: "application/octet-stream" });
  }

  // id x y [file] [nn_dist]
  function tsvBlob() {
    const p = S.pts, multi = S.files.length > 1, placed = !!p.nn;
    const enc = new TextEncoder(), parts = [];
    let buf = new Uint8Array(1 << 20), n = 0;
    const flush = () => { parts.push(buf.slice(0, n)); n = 0; };
    const puts = s => { for (let i = 0; i < s.length; i++) buf[n++] = s.charCodeAt(i); };
    const fnames = S.files.map(f => enc.encode("\t" + f.name.replace(/[\t\n]/g, " ")));
    puts("id\tx\ty" + (multi ? "\tfile" : "") + (placed ? "\tnn_dist" : "") + "\n");
    for (let i = 0; i < p.N; i++) {
      const a = p.idoff[i], b = p.idoff[i + 1];
      if (n + (b - a) + 512 > buf.length) { flush(); if (b - a + 512 > buf.length) buf = new Uint8Array(b - a + (1 << 20)); }
      if (b > a) { buf.set(p.ids.subarray(a, b), n); n += b - a; } else puts("ref" + (i + 1));
      puts("\t" + p.pos[2 * i].toFixed(4) + "\t" + p.pos[2 * i + 1].toFixed(4));
      if (multi) { const f = fnames[p.fileOf[i]].subarray(0, 256); buf.set(f, n); n += f.length; }
      if (placed) puts("\t" + (p.kind[i] ? p.nn[i].toPrecision(4) : ""));
      buf[n++] = 10;
    }
    flush();
    return new Blob(parts, { type: "text/tab-separated-values" });
  }

  // a colouring: id<TAB>value. Values that are all numbers (more than 20 distinct) become 64 steps of a ramp.
  async function labels(file) {
    const p = S.pts;
    if (!p) throw new Error("no points to colour yet");
    const map = new Map();
    const dec = new TextDecoder();
    let carry = "";
    const eat = (text, last) => {
      const lines = (carry + text).split("\n");
      carry = last ? "" : lines.pop();
      for (const l0 of lines) {
        const l = l0.endsWith("\r") ? l0.slice(0, -1) : l0;
        const t = l.indexOf("\t"); if (t < 0) continue;
        const t2 = l.indexOf("\t", t + 1);
        map.set(l.slice(0, t), t2 < 0 ? l.slice(t + 1) : l.slice(t + 1, t2));
      }
    };
    for await (const ch of fileChunks(file, 16 << 20)) eat(dec.decode(ch, { stream: true }), false);
    eat(dec.decode(), true);
    const vals = new Array(p.N);
    let hit = 0;
    for (let i = 0; i < p.N; i++) {
      const v = map.get(dec.decode(p.ids.subarray(p.idoff[i], p.idoff[i + 1])));
      if (v !== undefined && v !== "" && v !== "NA") { vals[i] = v; hit++; }
    }
    if (!hit) throw new Error(`${file.name}: none of its ids match the points`);
    const distinct = new Map();
    let numeric = true;
    for (let i = 0; i < p.N; i++) { const v = vals[i]; if (v === undefined) continue; distinct.set(v, (distinct.get(v) || 0) + 1); if (numeric && !isFinite(Number(v))) numeric = false; }
    const cat = new Uint32Array(p.N);
    let names, counts, ramp = false;
    if (numeric && distinct.size > 20) {
      let mn = Infinity, mx = -Infinity;
      for (const v of distinct.keys()) { const x = Number(v); if (x < mn) mn = x; if (x > mx) mx = x; }
      const nb = 64, w = (mx - mn) / nb || 1;
      counts = new Array(nb).fill(0); names = [];
      for (let b = 0; b < nb; b++) names.push(`${(mn + b * w).toPrecision(3)} – ${(mn + (b + 1) * w).toPrecision(3)}`);
      for (let i = 0; i < p.N; i++) { if (vals[i] === undefined) continue; const b = Math.min(nb - 1, Math.floor((Number(vals[i]) - mn) / w)); cat[i] = b + 1; counts[b]++; }
      ramp = true;
    } else {
      const order = [...distinct.entries()].sort((a, b) => b[1] - a[1]);
      const idx = new Map(order.map((e, i) => [e[0], i + 1]));
      names = order.map(e => e[0]); counts = order.map(e => e[1]);
      for (let i = 0; i < p.N; i++) if (vals[i] !== undefined) cat[i] = idx.get(vals[i]);
    }
    LOG(`${file.name}: ${hit} of ${p.N} points labelled, ${names.length} ${ramp ? "bins" : "categories"}`);
    post({ type: "labels", name: file.name, cat, names, counts, ramp, N: p.N }, [cat.buffer]);
  }

  function idOf(i) {
    const p = S.pts;
    if (!p || i < 0 || i >= p.N) return "";
    return p.idoff[i + 1] > p.idoff[i] ? new TextDecoder().decode(p.ids.subarray(p.idoff[i], p.idoff[i + 1])) : "ref" + (i + 1);
  }

  let chain = Promise.resolve();
  async function handle(m) {
    try {
      if (m.type === "cancel") { S.cancel = true; if (S.helpers) { S.helpers.stop(); S.helpers = null; } return; }
      if (m.type === "id") { post({ type: "id", i: m.i, id: idOf(m.i), nn: S.pts && S.pts.nn ? S.pts.nn[m.i] : NaN }); return; }
      // only peeks at the files, so it is answered during a run too (a drop then offers to restart)
      if (m.type === "classify") { post({ type: "classified", token: m.token, kinds: await Promise.all(m.files.map(classify)) }); return; }
      // everything else runs one at a time
      chain = chain.then(async () => {
        S.busy = true;
        try {
          if (m.type === "probe") { const g = await getGpu(Object.assign({}, DEFAULTS, m.opts)); post({ type: "status", backend: g ? "WebGPU: " + g.name : "CPU (no WebGPU adapter)", gpu: !!g }); }
          else if (m.type === "build") { await build(m.files, m.opts, m.names); post({ type: "done", what: "build", run: m.run }); }
          else if (m.type === "place") { await place(m.files, m.opts, m.names); post({ type: "done", what: "place", run: m.run }); }
          else if (m.type === "model") { await loadModel(m.file); post({ type: "done", what: "model", run: m.run }); }
          else if (m.type === "labels") await labels(m.file);
          else if (m.type === "export") post({ type: "blob", name: m.what === "model" ? "fastsne.model" : "tsne.tsv", blob: m.what === "model" ? modelBlob() : tsvBlob() });
        } catch (e) {
          if (S.helpers) { S.helpers.stop(); S.helpers = null; }
          const msg = String(e && e.message || e);
          post({ type: msg === "cancelled" ? "cancelled" : "error", msg, what: m.type, run: m.run });
        }
        S.busy = false;
      });
    } catch (e) { post({ type: "error", msg: String(e && e.message || e) }); }
  }
  if (role !== "lib") {
    helperSrc = fastsneEngine.toString();
    scope.onmessage = e => handle(e.data);
  }

  return { DEFAULTS, Gunzip, canonicalCols, fileChunks, seqKind, readInputs, classify, transformRows, transformPca, symEigen, jacobiEigen, clusterPoints, buildProbes, makeScanIndex,
    scanCluster, refineRange, knnCpu, checkKnn, perplexityRow, affinities, mergedGraph, FFT1, fftPasses, fftSize, FieldCPU, gridFor, runTsneCpu, checkGrad,
    placePoint, rng32, GPU, WGSL, build, place, labels, loadModel, modelBlob, tsvBlob, handle, state: S,
    setPost: f => { post = f; }, setHelperSrc: s => { helperSrc = s; } };
}

if (typeof module !== "undefined" && module.exports) module.exports = fastsneEngine;
