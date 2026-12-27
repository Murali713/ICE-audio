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
