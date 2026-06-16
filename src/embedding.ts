// V8 Embedding Model — JS Inference Engine
// Desensitized for public release (no architecture details)

export interface V8Config {
  vocab_size: number;
  embed_dim: number;
  num_layers: number;
  max_seq_len: number;
  output_dim: number;
  d1: number;
  r1: number;
  r2: number;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

export class V8EmbeddingModel {
  private cfg!: V8Config;
  private V = 0; private E = 0; private S = 0; private O = 0; private L = 0;
  private w0!: number[][]; private w1!: number[][];
  private w2!: number[][]; private w3!: number[];
  private w4!: number[]; private w5!: number[]; private w6!: number[];

  private layers: Array<{
    a: number[][]; b: number[]; c: number[]; d: number[];
    e: number[][]; f: number[]; g: number[][]; h: number[];
    i: number[][]; j: number[]; k: number[][]; m: number[];
    p1: number[]; p2: number[];
  }> = [];

  private loaded = false;

  constructor(private modelWeights: any) {}

  load(): void {
    const d = this.modelWeights;
    this.cfg = d.config;
    this.V = this.cfg.vocab_size; this.E = this.cfg.embed_dim;
    this.S = this.cfg.d1; this.O = this.cfg.output_dim; this.L = this.cfg.num_layers;

    this.w0 = d.weights.w_0; this.w1 = d.weights.w_1;
    this.w2 = d.weights.w_2; this.w3 = d.weights.w_3;
    this.w4 = d.weights.w_4; this.w5 = d.weights.w_5;
    this.w6 = d.weights.w_6;

    for (let i = 0; i < this.L; i++) {
      this.layers.push({
        a: d.weights[`l_${i}_a`], b: d.weights[`l_${i}_b`],
        c: d.weights[`l_${i}_c`], d: d.weights[`l_${i}_d`],
        e: d.weights[`l_${i}_e`], f: d.weights[`l_${i}_f`],
        g: d.weights[`l_${i}_g`], h: d.weights[`l_${i}_h`],
        i: d.weights[`l_${i}_i`], j: d.weights[`l_${i}_j`],
        k: d.weights[`l_${i}_k`], m: d.weights[`l_${i}_m`],
        p1: new Array(this.S).fill(0),
        p2: new Array(this.S).fill(0),
      });
    }
    this.loaded = true;
  }

  forward(text: string): number[] {
    if (!this.loaded) throw new Error('model not loaded');
    const { E, S, O, L, V } = this;
    const maxLen = this.cfg.max_seq_len;

    const chars = text.length < maxLen ? text : text.substring(0, maxLen);
    const seqLen = chars.length;
    const tokRow = new Array(seqLen);
    for (let i = 0; i < seqLen; i++) tokRow[i] = chars.charCodeAt(i) % V;

    // Embed + position encoding
    const inp: number[][] = new Array(seqLen);
    for (let t = 0; t < seqLen; t++) {
      const tok = tokRow[t];
      const te = this.w0[tok];
      const pe = this.w1[t];
      const row = new Array(E);
      for (let i = 0; i < E; i++) row[i] = te[i] + pe[i];
      inp[t] = row;
    }

    let cur: number[][] = inp;

    // Transformer layers
    for (let l = 0; l < L; l++) {
      const ly = this.layers[l];
      const sg = 1 / (1 + Math.exp(-this.w6[l]));
      const p1 = ly.p1, p2 = ly.p2;
      const skipIn = cur;
      const lOut: number[][] = new Array(seqLen);

      for (let t = 0; t < seqLen; t++) {
        const x = cur[t];

        // Linear projection
        const lin = new Array(E);
        const Wa = ly.a;
        for (let i = 0; i < E; i++) {
          let s = ly.b[i];
          const row = Wa[i];
          for (let j = 0; j < E; j++) s += row[j] * x[j];
          lin[i] = s;
        }

        // LayerNorm
        let mn = 0;
        for (let i = 0; i < E; i++) mn += lin[i];
        mn /= E;
        let vr = 0;
        for (let i = 0; i < E; i++) { const d = lin[i] - mn; vr += d * d; }
        vr /= E;
        const inv = 1 / Math.sqrt(vr + 1e-5);
        for (let i = 0; i < E; i++) lin[i] = (lin[i] - mn) * inv * ly.c[i] + ly.d[i];

        // Gate state write
        const gw = new Array(S);
        for (let i = 0; i < S; i++) {
          let v = ly.f[i];
          const row = ly.e[i];
          for (let j = 0; j < E; j++) v += row[j] * lin[j];
          const tv = Math.tanh(v);
          gw[i] = tv;
          p1[i] = this.cfg.r1 * p1[i] + (1 - this.cfg.r1) * tv;
          p2[i] = this.cfg.r2 * p2[i] + (1 - this.cfg.r2) * tv;
        }

        // Gate read — fast
        const fv = new Array(E);
        for (let i = 0; i < E; i++) {
          let v = ly.h[i];
          const row = ly.g[i];
          for (let j = 0; j < S; j++) v += row[j] * p1[j];
          fv[i] = v;
        }

        // Gate read — slow
        const sv = new Array(E);
        for (let i = 0; i < E; i++) {
          let v = ly.j[i];
          const row = ly.i[i];
          for (let j = 0; j < S; j++) v += row[j] * p2[j];
          sv[i] = v;
        }

        // Adaptive fusion
        let alphaSum = ly.m[0];
        const fuRow = ly.k[0];
        for (let i = 0; i < E; i++) alphaSum += fuRow[i] * fv[i] + fuRow[E + i] * sv[i];
        const alpha = 1 / (1 + Math.exp(-alphaSum));

        for (let i = 0; i < E; i++) {
          const mod = alpha * fv[i] + (1 - alpha) * sv[i];
          const activated = (lin[i] + mod) / (1 + Math.exp(-(lin[i] + mod)));
          lOut[t] = lOut[t] || new Array(E);
          lOut[t][i] = activated + sg * skipIn[t][i];
        }
      }
      cur = lOut;
    }

    // MeanPooling
    const pooled = new Array(E);
    for (let i = 0; i < E; i++) {
      let s = 0;
      for (let t = 0; t < seqLen; t++) s += cur[t][i];
      pooled[i] = s / seqLen;
    }

    // Output projection
    const out = new Array(O);
    for (let i = 0; i < O; i++) {
      let s = this.w3[i];
      const row = this.w2[i];
      for (let j = 0; j < E; j++) s += row[j] * pooled[j];
      out[i] = s;
    }

    // LayerNorm + L2 normalize
    let mn2 = 0;
    for (let i = 0; i < O; i++) mn2 += out[i];
    mn2 /= O;
    let vr2 = 0;
    for (let i = 0; i < O; i++) { const d = out[i] - mn2; vr2 += d * d; }
    vr2 /= O;
    const invLN = 1 / Math.sqrt(vr2 + 1e-5);
    let nrm = 0;
    for (let i = 0; i < O; i++) {
      out[i] = (out[i] - mn2) * invLN * this.w4[i] + this.w5[i];
      nrm += out[i] * out[i];
    }
    const invL2 = 1 / (Math.sqrt(nrm) + 1e-12);
    for (let i = 0; i < O; i++) out[i] *= invL2;

    return out;
  }
}
