/* Truncated squared distance after removing the median offset, for every start time. */
#include <string.h>
static float kth(float *a, int n, int k) {
  int l = 0, r = n - 1;
  while (l < r) { float x = a[k]; int i = l, j = r;
    do { while (a[i] < x) i++; while (x < a[j]) j--; if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } } while (i <= j);
    if (j < k) l = i; if (k < i) r = j; }
  return a[k];
}
void dynamic_match(const float *q, int m, const float *r, long n, float cut, float *out) {
  float d[2048], e[2048];
  for (long s = 0; s + m <= n; s++) {
    for (int t = 0; t < m; t++) d[t] = q[t] - r[s + t];
    memcpy(e, d, m * sizeof(float));
    float md = kth(e, m, m / 2), z = 0;
    for (int t = 0; t < m; t++) { float v = (d[t] - md) * (d[t] - md); z += v < cut * cut ? v : cut * cut; }
    out[s] = -z / m;
  }
}

/* Share of samples closer than `near` to the reference for every start time, and the sum of the distances (cut at 0.1) for ties. */
void bitwise_match(const double *q, const unsigned char *use, int m, const double *r, long L, double near, double *share, double *distance) {
  for (long s = 0; s < L; s++) share[s] = distance[s] = 0;
  for (int i = 0; i < m; i++) {
    if (!use[i]) continue;
    const double *p = r + i, x = q[i];
    for (long s = 0; s < L; s++) { double d = p[s] - x; d = d < 0 ? -d : d; share[s] += d < near; distance[s] += d < 0.1 ? d : 0.1; }
  }
}
