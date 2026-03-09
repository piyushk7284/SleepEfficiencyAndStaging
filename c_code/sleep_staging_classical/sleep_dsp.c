/**
 * @file sleep_dsp.c
 * @brief Implementation of DSP utilities for sleep staging.
 */
#include "sleep_dsp.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 *  Internal helpers
 * ═══════════════════════════════════════════════════════════════════════════
 */

static int _cmp_float(const void *a, const void *b) {
  float fa = *(const float *)a, fb = *(const float *)b;
  return (fa > fb) - (fa < fb);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  SOS Butterworth filter design
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * @brief Design a single 2nd-order lowpass Butterworth section using the
 *        bilinear transform.
 *
 * For an Nth-order Butterworth, the analog prototype has N poles on the
 * unit circle.  For a 2nd-order section with pole angle θ:
 *   s-domain:  H(s) = ω₀² / (s² + 2·cos(θ)·ω₀·s + ω₀²)
 *
 * We use the BLT:  s = 2·fs · (z−1)/(z+1)
 * with pre-warping:  ω₀_analog = 2·fs · tan(π·fc/fs)
 */
static void _design_lp_sos_section(SOSCoeffs *c, float fc, float fs,
                                   float cos_theta) {
  float wa =
      2.0f * fs * tanf((float)M_PI * fc / fs); /* pre-warped analog freq */
  float wa2 = wa * wa;
  float k = 2.0f * fs;
  float k2 = k * k;
  float d = k2 + 2.0f * cos_theta * wa * k + wa2;

  c->b0 = wa2 / d;
  c->b1 = 2.0f * wa2 / d;
  c->b2 = wa2 / d;
  c->a1 = (2.0f * wa2 - 2.0f * k2) / d;
  c->a2 = (k2 - 2.0f * cos_theta * wa * k + wa2) / d;
}

static void _design_hp_sos_section(SOSCoeffs *c, float fc, float fs,
                                   float cos_theta) {
  float wa = 2.0f * fs * tanf((float)M_PI * fc / fs);
  float wa2 = wa * wa;
  float k = 2.0f * fs;
  float k2 = k * k;
  float d = k2 + 2.0f * cos_theta * wa * k + wa2;

  c->b0 = k2 / d;
  c->b1 = -2.0f * k2 / d;
  c->b2 = k2 / d;
  c->a1 = (2.0f * wa2 - 2.0f * k2) / d;
  c->a2 = (k2 - 2.0f * cos_theta * wa * k + wa2) / d;
}

/**
 * @brief Design a bandpass biquad section from analog prototype pole angle.
 *
 * Approach: design a lowpass prototype, then apply the LP→BP transform
 * in the s-domain before bilinear transform.
 *
 * For simplicity we cascade a LP and HP section for each biquad order.
 */

int sos_design_butter(SOSFilter *filt, FilterType type, int order, float fc1,
                      float fc2, float fs) {
  if (!filt)
    return -1;
  memset(filt, 0, sizeof(*filt));

  /**
   * Number of 2nd-order sections needed:
   *   LP or HP of order N → ceil(N/2) sections, but each section is 2nd order.
   *   For odd order, one section is really 1st order (we still store as biquad
   *   with b2=a2=0 effectively, or we pair them).
   *
   * For simplicity we only support even orders for LP/HP.
   * For BP, we cascade LP(order) + HP(order) → order sections total on each
   * side.
   */

  if (type == FILTER_BANDPASS) {
    /* Cascade: HP at fc1, then LP at fc2 */
    int n_lp = (order + 1) / 2;
    int n_hp = (order + 1) / 2;
    int total = n_lp + n_hp;
    if (total > MAX_SOS_STAGES)
      return -1;

    filt->n_stages = total;
    int idx = 0;

    /* HP sections */
    for (int i = 0; i < n_hp; i++) {
      float theta;
      if (order % 2 == 1 && i == n_hp - 1) {
        /* Odd order: last section is 1st order → pole at angle π */
        theta = (float)M_PI;
      } else {
        int k = (order % 2 == 0) ? (2 * i + 1) : (2 * i + 1);
        theta = (float)M_PI * k / (2.0f * order);
      }
      _design_hp_sos_section(&filt->coeffs[idx], fc1, fs, cosf(theta));
      idx++;
    }

    /* LP sections */
    for (int i = 0; i < n_lp; i++) {
      float theta;
      if (order % 2 == 1 && i == n_lp - 1) {
        theta = (float)M_PI;
      } else {
        int k = (order % 2 == 0) ? (2 * i + 1) : (2 * i + 1);
        theta = (float)M_PI * k / (2.0f * order);
      }
      _design_lp_sos_section(&filt->coeffs[idx], fc2, fs, cosf(theta));
      idx++;
    }

    return 0;
  }

  /* LP or HP */
  int n_sections = (order + 1) / 2;
  if (n_sections > MAX_SOS_STAGES)
    return -1;
  filt->n_stages = n_sections;

  for (int i = 0; i < n_sections; i++) {
    float theta;
    if (order % 2 == 1 && i == n_sections - 1) {
      /* For odd order, last section has a real pole: angle = π/2
       * Actually, the Butterworth pole angles for order N are:
       *   θ_k = π(2k+1) / (2N),  k = 0, ..., N-1
       * For a 2nd-order section combining conjugate pairs:
       *   cos(θ_k) */
      /* Single real pole: implement as 1st order within biquad frame */
      float wa = 2.0f * fs * tanf((float)M_PI * fc1 / fs);
      float k_val = 2.0f * fs;
      float d = k_val + wa;
      if (type == FILTER_LOWPASS) {
        filt->coeffs[i].b0 = wa / d;
        filt->coeffs[i].b1 = wa / d;
        filt->coeffs[i].b2 = 0.0f;
        filt->coeffs[i].a1 = (wa - k_val) / d;
        filt->coeffs[i].a2 = 0.0f;
      } else {
        filt->coeffs[i].b0 = k_val / d;
        filt->coeffs[i].b1 = -k_val / d;
        filt->coeffs[i].b2 = 0.0f;
        filt->coeffs[i].a1 = (wa - k_val) / d;
        filt->coeffs[i].a2 = 0.0f;
      }
    } else {
      int pair_idx = i;
      int k = 2 * pair_idx + 1;
      theta = (float)M_PI * k / (2.0f * order);
      float ct = cosf(theta);
      if (type == FILTER_LOWPASS) {
        _design_lp_sos_section(&filt->coeffs[i], fc1, fs, ct);
      } else {
        _design_hp_sos_section(&filt->coeffs[i], fc1, fs, ct);
      }
    }
  }

  return 0;
}

void sos_reset(SOSFilter *filt) {
  if (!filt)
    return;
  for (int i = 0; i < filt->n_stages; i++) {
    filt->state[i].w1 = 0.0f;
    filt->state[i].w2 = 0.0f;
  }
}

void sos_filter(SOSFilter *filt, float *x, int n) {
  for (int s = 0; s < filt->n_stages; s++) {
    SOSCoeffs *c = &filt->coeffs[s];
    SOSState *st = &filt->state[s];
    for (int i = 0; i < n; i++) {
      float w0 = x[i] - c->a1 * st->w1 - c->a2 * st->w2;
      x[i] = c->b0 * w0 + c->b1 * st->w1 + c->b2 * st->w2;
      st->w2 = st->w1;
      st->w1 = w0;
    }
  }
}

void sos_filter_copy(SOSFilter *filt, const float *in, float *out, int n) {
  memcpy(out, in, n * sizeof(float));
  sos_filter(filt, out, n);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Peak detection
 * ═══════════════════════════════════════════════════════════════════════════
 */

int find_peaks(const float *signal, int n, float min_height, int min_distance,
               PeakResult *result) {
  result->count = 0;
  if (n < 3)
    return 0;

  /* Pass 1: find all local maxima above min_height */
  for (int i = 1; i < n - 1 && result->count < MAX_PEAKS; i++) {
    if (signal[i] > signal[i - 1] && signal[i] >= signal[i + 1]) {
      if (signal[i] >= min_height) {
        result->indices[result->count++] = i;
      }
    }
  }

  /* Pass 2: enforce min_distance by keeping the tallest peak in each window */
  if (min_distance > 1 && result->count > 1) {
    /* Priority-based: iterate and remove too-close, lower peaks */
    /* Simple greedy: iterate left-to-right, remove any peak within
     * min_distance of a previously accepted peak that is shorter. */
    int write = 0;
    for (int read = 0; read < result->count; read++) {
      /* Check against the last accepted peak */
      if (write > 0) {
        int last = result->indices[write - 1];
        int curr = result->indices[read];
        if (curr - last < min_distance) {
          /* Keep the taller one */
          if (signal[curr] > signal[last]) {
            result->indices[write - 1] = curr; /* replace */
          }
          continue;
        }
      }
      result->indices[write++] = result->indices[read];
    }
    result->count = write;
  }

  return result->count;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Peak widths at relative height
 * ═══════════════════════════════════════════════════════════════════════════
 */

void peak_widths(const float *signal, int n, const int *peak_indices,
                 int n_peaks, float *widths_out, float rel_height) {
  for (int p = 0; p < n_peaks; p++) {
    int pk = peak_indices[p];
    float peak_val = signal[pk];

    /* Find the prominence by looking at the bounding minimums */
    float left_min = peak_val;
    for (int j = pk - 1; j >= 0; j--) {
      if (signal[j] < left_min)
        left_min = signal[j];
      if (signal[j] > peak_val)
        break;
    }
    float right_min = peak_val;
    for (int j = pk + 1; j < n; j++) {
      if (signal[j] < right_min)
        right_min = signal[j];
      if (signal[j] > peak_val)
        break;
    }
    float base = (left_min > right_min) ? left_min : right_min;
    float prominence = peak_val - base;
    float height_line = peak_val - prominence * rel_height;

    /* Find left intersection with height_line */
    float left_ip = (float)pk;
    for (int j = pk - 1; j >= 0; j--) {
      if (signal[j] <= height_line) {
        /* Linear interpolation */
        float frac =
            (height_line - signal[j]) / (signal[j + 1] - signal[j] + 1e-12f);
        left_ip = (float)j + frac;
        break;
      }
    }

    /* Find right intersection with height_line */
    float right_ip = (float)pk;
    for (int j = pk + 1; j < n; j++) {
      if (signal[j] <= height_line) {
        float frac =
            (height_line - signal[j]) / (signal[j - 1] - signal[j] + 1e-12f);
        right_ip = (float)j - frac;
        break;
      }
    }

    widths_out[p] = right_ip - left_ip;
    if (widths_out[p] < 0.0f)
      widths_out[p] = 0.0f;
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  PCHIP interpolation
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Compute PCHIP slopes using the Fritsch-Carlson method.
 * Ensures monotonicity preservation.
 */
static void _pchip_slopes(const float *x, const float *y, int n, float *d) {
  if (n < 2)
    return;

  float *delta = (float *)malloc((n - 1) * sizeof(float));
  float *h = (float *)malloc((n - 1) * sizeof(float));

  for (int i = 0; i < n - 1; i++) {
    h[i] = x[i + 1] - x[i];
    delta[i] = (h[i] > 1e-15f) ? (y[i + 1] - y[i]) / h[i] : 0.0f;
  }

  if (n == 2) {
    d[0] = delta[0];
    d[1] = delta[0];
    free(delta);
    free(h);
    return;
  }

  /* Interior points */
  for (int i = 1; i < n - 1; i++) {
    if (delta[i - 1] * delta[i] <= 0.0f) {
      d[i] = 0.0f;
    } else {
      float w1 = 2.0f * h[i] + h[i - 1];
      float w2 = h[i] + 2.0f * h[i - 1];
      d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
    }
  }

  /* Endpoints: one-sided shape-preserving */
  d[0] = ((2.0f * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
  if (d[0] * delta[0] < 0.0f)
    d[0] = 0.0f;
  else if (delta[0] * delta[1] < 0.0f && fabsf(d[0]) > fabsf(3.0f * delta[0]))
    d[0] = 3.0f * delta[0];

  int e = n - 2;
  d[n - 1] = ((2.0f * h[e] + h[e - 1]) * delta[e] - h[e] * delta[e - 1]) /
             (h[e] + h[e - 1]);
  if (d[n - 1] * delta[e] < 0.0f)
    d[n - 1] = 0.0f;
  else if (delta[e] * delta[e - 1] < 0.0f &&
           fabsf(d[n - 1]) > fabsf(3.0f * delta[e]))
    d[n - 1] = 3.0f * delta[e];

  free(delta);
  free(h);
}

void pchip_interpolate(const float *x_known, const float *y_known, int n_known,
                       const float *x_query, float *y_out, int n_query) {
  if (n_known < 2) {
    for (int i = 0; i < n_query; i++)
      y_out[i] = (n_known == 1) ? y_known[0] : 0.0f;
    return;
  }

  float *d = (float *)malloc(n_known * sizeof(float));
  _pchip_slopes(x_known, y_known, n_known, d);

  int seg = 0;
  for (int q = 0; q < n_query; q++) {
    float xq = x_query[q];

    /* Find segment: x_known[seg] <= xq < x_known[seg+1] */
    while (seg < n_known - 2 && xq > x_known[seg + 1])
      seg++;
    if (seg > 0 && xq < x_known[seg])
      seg = 0; /* safety reset */
    while (seg < n_known - 2 && xq > x_known[seg + 1])
      seg++;

    float h_seg = x_known[seg + 1] - x_known[seg];
    if (h_seg < 1e-15f) {
      y_out[q] = y_known[seg];
      continue;
    }

    float t = (xq - x_known[seg]) / h_seg;
    float t2 = t * t;
    float t3 = t2 * t;

    /* Hermite basis functions */
    float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
    float h10 = t3 - 2.0f * t2 + t;
    float h01 = -2.0f * t3 + 3.0f * t2;
    float h11 = t3 - t2;

    y_out[q] = h00 * y_known[seg] + h10 * h_seg * d[seg] +
               h01 * y_known[seg + 1] + h11 * h_seg * d[seg + 1];
  }

  free(d);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  MAD outlier removal
 * ═══════════════════════════════════════════════════════════════════════════
 */

int remove_outliers_mad(const float *time_in, const float *values_in, int n_in,
                        float *time_out, float *values_out, float threshold) {
  if (n_in == 0)
    return 0;

  /* Compute median */
  float *tmp = (float *)malloc(n_in * sizeof(float));
  memcpy(tmp, values_in, n_in * sizeof(float));
  float med = median_inplace(tmp, n_in);

  /* Compute MAD */
  for (int i = 0; i < n_in; i++)
    tmp[i] = fabsf(values_in[i] - med);
  float mad = median_inplace(tmp, n_in);
  if (mad == 0.0f) {
    /* Use mean absolute deviation instead */
    float sum = 0.0f;
    for (int i = 0; i < n_in; i++)
      sum += fabsf(values_in[i] - med);
    mad = sum / n_in;
    if (mad == 0.0f)
      mad = 1.0f;
  }

  int count = 0;
  for (int i = 0; i < n_in; i++) {
    float modified_z = 0.6745f * fabsf(values_in[i] - med) / mad;
    if (modified_z <= threshold) {
      time_out[count] = time_in[i];
      values_out[count] = values_in[i];
      count++;
    }
  }

  free(tmp);
  return count;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  FFT (in-place, radix-2, Cooley–Tukey)
 * ═══════════════════════════════════════════════════════════════════════════
 */

void fft_complex(float *re, float *im, int n, bool inv) {
  /* Bit-reversal permutation */
  for (int i = 1, j = 0; i < n; i++) {
    int bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      float t;
      t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }

  /* Butterfly passes */
  for (int len = 2; len <= n; len <<= 1) {
    float ang = 2.0f * (float)M_PI / len * (inv ? -1.0f : 1.0f);
    float wre = cosf(ang), wim = sinf(ang);
    for (int i = 0; i < n; i += len) {
      float cur_re = 1.0f, cur_im = 0.0f;
      for (int j = 0; j < len / 2; j++) {
        float u_re = re[i + j], u_im = im[i + j];
        float v_re = re[i + j + len / 2], v_im = im[i + j + len / 2];
        /* Twiddle multiply: v * w */
        float tw_re = v_re * cur_re - v_im * cur_im;
        float tw_im = v_re * cur_im + v_im * cur_re;
        re[i + j] = u_re + tw_re;
        im[i + j] = u_im + tw_im;
        re[i + j + len / 2] = u_re - tw_re;
        im[i + j + len / 2] = u_im - tw_im;
        /* Update twiddle */
        float tmp = cur_re * wre - cur_im * wim;
        cur_im = cur_re * wim + cur_im * wre;
        cur_re = tmp;
      }
    }
  }

  if (inv) {
    for (int i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Welch PSD
 * ═══════════════════════════════════════════════════════════════════════════
 */

int welch_psd(const float *signal, int n, float fs, int nfft, float overlap,
              float *psd_out, float *freqs_out, int *n_out) {
  /* Check nfft is power of 2 */
  if (nfft <= 0 || (nfft & (nfft - 1)) != 0)
    return -1;
  if (n < nfft)
    return -1;

  int n_freqs = nfft / 2 + 1;
  *n_out = n_freqs;

  int step = (int)(nfft * (1.0f - overlap));
  if (step < 1)
    step = 1;

  /* Zero output */
  for (int i = 0; i < n_freqs; i++) {
    psd_out[i] = 0.0f;
    freqs_out[i] = (float)i * fs / nfft;
  }

  /* Hann window & normalization */
  float *win = (float *)malloc(nfft * sizeof(float));
  float win_ss = 0.0f; /* sum of squares for scaling */
  for (int i = 0; i < nfft; i++) {
    win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / nfft));
    win_ss += win[i] * win[i];
  }

  float *re = (float *)malloc(nfft * sizeof(float));
  float *im = (float *)calloc(nfft, sizeof(float));

  int n_segments = 0;
  for (int start = 0; start + nfft <= n; start += step) {
    /* Window the segment */
    for (int i = 0; i < nfft; i++) {
      re[i] = signal[start + i] * win[i];
      im[i] = 0.0f;
    }

    fft_complex(re, im, nfft, false);

    /* Accumulate |X(f)|² */
    for (int i = 0; i < n_freqs; i++) {
      float mag2 = re[i] * re[i] + im[i] * im[i];
      psd_out[i] += mag2;
    }
    n_segments++;
  }

  /* Normalize: PSD = mean(|X|²) / (fs * S)  where S = sum(win²) */
  if (n_segments > 0) {
    float scale = 1.0f / (n_segments * fs * win_ss);
    for (int i = 0; i < n_freqs; i++) {
      psd_out[i] *= scale;
    }
    /* Double one-sided (except DC and Nyquist) */
    for (int i = 1; i < n_freqs - 1; i++) {
      psd_out[i] *= 2.0f;
    }
  }

  free(win);
  free(re);
  free(im);
  return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Utility: median, percentile, sort
 * ═══════════════════════════════════════════════════════════════════════════
 */

void sort_float(float *data, int n) {
  qsort(data, n, sizeof(float), _cmp_float);
}

float median_inplace(float *data, int n) {
  if (n == 0)
    return 0.0f;
  sort_float(data, n);
  if (n % 2 == 0)
    return 0.5f * (data[n / 2 - 1] + data[n / 2]);
  else
    return data[n / 2];
}

float percentile_inplace(float *data, int n, float p) {
  if (n == 0)
    return 0.0f;
  if (n == 1)
    return data[0];
  sort_float(data, n);

  float rank = p / 100.0f * (n - 1);
  int lo = (int)rank;
  int hi = lo + 1;
  if (hi >= n)
    hi = n - 1;
  float frac = rank - lo;
  return data[lo] + frac * (data[hi] - data[lo]);
}
