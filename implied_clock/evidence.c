/* Evidence search over all candidate times.
   For each time: remove the reference phase from every harmonic, sum short blocks coherently, then for each clock offset
   sum blocks with that offset, convert each harmonic's gain to log-evidence by a lookup table, add the clock prior, and
   average over clock offsets. Arrays are row-major. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define KMAX 160
#define BMAX 256
#define EMAX 512
#define CHUNK 256
int evidence_search(const float *zr, const float *zi,      /* K x m clip baseband                               */
                    const float *pr, const float *pi,      /* K x step x (L/step+1) reference phasors exp(-j h phi), sample t at [t % step][t / step] */
                    int K, long L, int n, int B, int step, /* n samples per block, B blocks, time step          */
                    int E, const float *cr, const float *ci, /* K x B x E clock rotation at block centres       */
                    const float *w, const float *lp,       /* K x B block weights (1/noise), E log prior        */
                    const float *tab, int nt, float dx,    /* K x nt evidence as a function of sqrt(gain), step */
                    const float *rival,                    /* K: evidence of the rival explanation that needs no grid; a channel never counts below it */
                    float *best, float *offset)            /* per time: log-evidence, index of best offset      */
{
  if (K > KMAX || B > BMAX || E > EMAX) return 1;
  float S[EMAX], den[KMAX], *Cr, *Ci; long np = L / step; int m = n * B; long nl = (L - m) / step + 1;
  for (int k = 0; k < K; k++) { den[k] = 0; for (int b = 0; b < B; b++) den[k] += w[k * B + b] * n; }
  Cr = malloc(sizeof(float) * K * B * CHUNK); Ci = malloc(sizeof(float) * K * B * CHUNK);
  if (!Cr || !Ci) { free(Cr); free(Ci); return 2; }
  for (long q0 = 0; q0 < nl; q0 += CHUNK) {
   int nq = nl - q0 < CHUNK ? (int)(nl - q0) : CHUNK;
   for (int k = 0; k < K; k++) for (int b = 0; b < B; b++) {
     float *x = Cr + ((size_t)k * B + b) * CHUNK, *y = Ci + ((size_t)k * B + b) * CHUNK, g = w[k * B + b];
     memset(x, 0, sizeof(float) * CHUNK); memset(y, 0, sizeof(float) * CHUNK);
#define AT(u) (((size_t)k * step + (u) % step) * (np + 1) + (u) / step + q0)
     int t = b * n, end = (b + 1) * n; const float *zk = zr + (long)k * m, *yk = zi + (long)k * m;
     for (; t + 4 <= end; t += 4) {                /* four samples at a time */
       const float *r0 = pr + AT(t), *r1 = pr + AT(t + 1), *r2 = pr + AT(t + 2), *r3 = pr + AT(t + 3);
       const float *s0 = pi + AT(t), *s1 = pi + AT(t + 1), *s2 = pi + AT(t + 2), *s3 = pi + AT(t + 3);
       float a0 = zk[t] * g, a1 = zk[t + 1] * g, a2 = zk[t + 2] * g, a3 = zk[t + 3] * g, c0 = yk[t] * g, c1 = yk[t + 1] * g, c2 = yk[t + 2] * g, c3 = yk[t + 3] * g;
       for (int j = 0; j < nq; j++) {
         x[j] += a0 * r0[j] - c0 * s0[j] + a1 * r1[j] - c1 * s1[j] + a2 * r2[j] - c2 * s2[j] + a3 * r3[j] - c3 * s3[j];
         y[j] += a0 * s0[j] + c0 * r0[j] + a1 * s1[j] + c1 * r1[j] + a2 * s2[j] + c2 * r2[j] + a3 * s3[j] + c3 * r3[j];
       }
     }
     for (; t < end; t++) {
       const float *r = pr + AT(t), *s = pi + AT(t); float a = zk[t] * g, c = yk[t] * g;
       for (int j = 0; j < nq; j++) { x[j] += a * r[j] - c * s[j]; y[j] += a * s[j] + c * r[j]; }
     }
   }
   for (int j = 0; j < nq; j++) { long q = q0 + j;
    for (int e = 0; e < E; e++) S[e] = lp[e];
    for (int k = 0; k < K; k++) {
      float x[EMAX] = {0}, y[EMAX] = {0}; const float *tk = tab + (long)k * nt, g = 1 / (sqrtf(den[k]) * dx);
      const float *ck = cr + (long)k * B * E, *dk = ci + (long)k * B * E, *P = Cr + (size_t)k * B * CHUNK + j, *R = Ci + (size_t)k * B * CHUNK + j;
      int b = 0;
      for (; b + 4 <= B; b += 4) {                 /* four blocks at a time, to save memory traffic */
        const float *c0 = ck + (long)b * E, *c1 = c0 + E, *c2 = c1 + E, *c3 = c2 + E, *d0 = dk + (long)b * E, *d1 = d0 + E, *d2 = d1 + E, *d3 = d2 + E;
        float p0 = P[b * CHUNK], p1 = P[(b + 1) * CHUNK], p2 = P[(b + 2) * CHUNK], p3 = P[(b + 3) * CHUNK];
        float r0 = R[b * CHUNK], r1 = R[(b + 1) * CHUNK], r2 = R[(b + 2) * CHUNK], r3 = R[(b + 3) * CHUNK];
        for (int e = 0; e < E; e++) {
          x[e] += p0 * c0[e] - r0 * d0[e] + p1 * c1[e] - r1 * d1[e] + p2 * c2[e] - r2 * d2[e] + p3 * c3[e] - r3 * d3[e];
          y[e] += p0 * d0[e] + r0 * c0[e] + p1 * d1[e] + r1 * c1[e] + p2 * d2[e] + r2 * c2[e] + p3 * d3[e] + r3 * c3[e];
        }
      }
      for (; b < B; b++) {
        const float *c = ck + (long)b * E, *d = dk + (long)b * E, p = P[b * CHUNK], r = R[b * CHUNK];
        for (int e = 0; e < E; e++) { x[e] += p * c[e] - r * d[e]; y[e] += p * d[e] + r * c[e]; }
      }
      for (int e = 0; e < E; e++) {
        float u = sqrtf(x[e] * x[e] + y[e] * y[e]) * g; int i = (int)u; i = i > nt - 2 ? nt - 2 : i; u -= i;
        float v = tk[i] * (1 - u) + tk[i + 1] * u;
        S[e] += v > rival[k] ? v : rival[k];
      }
    }
    float top = -1e30f; int at = 0;
    for (int e = 0; e < E; e++) if (S[e] > top) { top = S[e]; at = e; }
    float z = 0; for (int e = 0; e < E; e++) if (S[e] > top - 16) z += expf(S[e] - top);
    best[q] = top + logf(z); offset[q] = (float)at;
   }
  }
  free(Cr); free(Ci);
  return 0;
}
