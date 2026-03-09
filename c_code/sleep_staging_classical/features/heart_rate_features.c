/**
 * @file heart_rate_features.c
 * @brief Implementation of HRV feature extraction from PPG.
 */
#include "heart_rate_features.h"
#include "../constants.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

#ifndef NAN
#define NAN (0.0f / 0.0f)
#endif

/* ── Max NN intervals we handle in one window ─────────────────────────── */
#define MAX_NN_INTERVALS 4096

/* ═══════════════════════════════════════════════════════════════════════════
 *  Internal: compute NN intervals from peak indices
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Convert peak indices to NN intervals in milliseconds.
 * @return number of NN intervals (= n_peaks - 1).
 */
static int _peaks_to_nn(const int *peaks, int n_peaks, int sampling_rate,
                        float *nn_ms) {
  if (n_peaks < 2)
    return 0;
  for (int i = 0; i < n_peaks - 1; i++) {
    nn_ms[i] =
        1000.0f * (float)(peaks[i + 1] - peaks[i]) / (float)sampling_rate;
  }
  return n_peaks - 1;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  HRV Time Domain
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Compute RMSSD from NN intervals (ms).
 */
static float _hrv_rmssd(const float *nn, int n) {
  if (n < 2)
    return NAN;
  float sum_sq = 0.0f;
  for (int i = 0; i < n - 1; i++) {
    float diff = nn[i + 1] - nn[i];
    sum_sq += diff * diff;
  }
  return sqrtf(sum_sq / (n - 1));
}

/**
 * Compute MeanNN → invert to Rate (bpm-like = 1000/MeanNN * 60).
 * Actually the Python code does HRV_Rate = 1000 / HRV_MeanNN (ms →
 * beats-per-x).
 */
static float _hrv_rate(const float *nn, int n) {
  if (n < 1)
    return NAN;
  float sum = 0.0f;
  for (int i = 0; i < n; i++)
    sum += nn[i];
  float mean_nn = sum / n;
  if (mean_nn == 0.0f)
    return NAN;
  return 1000.0f / mean_nn;
}

/**
 * Compute percentile of NN intervals, then invert to rate.
 *   Rate_80 = 1000 / Prc80NN,  Rate_20 = 1000 / Prc20NN.
 */
static float _hrv_rate_percentile(const float *nn, int n, float percentile) {
  if (n < 1)
    return NAN;
  float *tmp = (float *)malloc(n * sizeof(float));
  memcpy(tmp, nn, n * sizeof(float));
  float prc = percentile_inplace(tmp, n, percentile);
  free(tmp);
  if (prc == 0.0f)
    return NAN;
  return 1000.0f / prc;
}

/**
 * Compute pNN50 or pNN20: fraction of successive NN differences > threshold
 * (ms).
 */
static float _hrv_pnn(const float *nn, int n, float threshold_ms) {
  if (n < 2)
    return NAN;
  int count = 0;
  for (int i = 0; i < n - 1; i++) {
    if (fabsf(nn[i + 1] - nn[i]) > threshold_ms)
      count++;
  }
  return 100.0f * (float)count / (float)(n - 1);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  HRV Nonlinear Domain (Poincaré plot)
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Compute SD1, SD2, SD1SD2, CSI, CVI, CSI_Modified from NN intervals.
 *
 * Poincaré plot:  x = NN[i],  y = NN[i+1]
 *   SD1 = std of (y - x) / sqrt(2)   ≈ RMSSD / sqrt(2)
 *   SD2 = std of (y + x) / sqrt(2)
 *   CSI = SD2 / SD1
 *   CVI = log(SD1 * SD2)
 *   CSI_Modified = (SD2^2) / SD1
 */
typedef struct {
  float sd1, sd2, sd1sd2, csi, cvi, csi_modified;
} PoincareResults;

static void _hrv_poincare(const float *nn, int n, PoincareResults *out) {
  out->sd1 = NAN;
  out->sd2 = NAN;
  out->sd1sd2 = NAN;
  out->csi = NAN;
  out->cvi = NAN;
  out->csi_modified = NAN;

  if (n < 2)
    return;

  int m = n - 1;                                  /* number of Poincaré pairs */
  float *d1 = (float *)malloc(m * sizeof(float)); /* (y - x) / sqrt(2) */
  float *d2 = (float *)malloc(m * sizeof(float)); /* (y + x) / sqrt(2) */

  float sqrt2 = sqrtf(2.0f);
  for (int i = 0; i < m; i++) {
    d1[i] = (nn[i + 1] - nn[i]) / sqrt2;
    d2[i] = (nn[i + 1] + nn[i]) / sqrt2;
  }

  /* SD1 = std(d1) */
  float mean_d1 = 0.0f, mean_d2 = 0.0f;
  for (int i = 0; i < m; i++) {
    mean_d1 += d1[i];
    mean_d2 += d2[i];
  }
  mean_d1 /= m;
  mean_d2 /= m;

  float var_d1 = 0.0f, var_d2 = 0.0f;
  for (int i = 0; i < m; i++) {
    var_d1 += (d1[i] - mean_d1) * (d1[i] - mean_d1);
    var_d2 += (d2[i] - mean_d2) * (d2[i] - mean_d2);
  }
  if (m > 1) {
    var_d1 /= (m - 1);
    var_d2 /= (m - 1);
  }

  out->sd1 = sqrtf(var_d1);
  out->sd2 = sqrtf(var_d2);
  out->sd1sd2 = (out->sd2 > 1e-12f) ? out->sd1 / out->sd2 : NAN;
  out->csi = (out->sd1 > 1e-12f) ? out->sd2 / out->sd1 : NAN;
  out->cvi = (out->sd1 > 1e-12f && out->sd2 > 1e-12f)
                 ? logf(out->sd1 * out->sd2)
                 : NAN;
  out->csi_modified =
      (out->sd1 > 1e-12f) ? (out->sd2 * out->sd2) / out->sd1 : NAN;

  free(d1);
  free(d2);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  HRV Frequency Domain (Welch PSD on NN intervals)
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Compute LF, HF, TP power from NN interval series.
 *
 * The NN intervals are first resampled to a uniform time grid (4 Hz),
 * then Welch PSD is computed.
 *
 * Frequency bands:
 *   LF: 0.04 – 0.15 Hz
 *   HF: 0.15 – 0.4  Hz
 *   TP: 0.0    – 0.4  Hz (includes VLF + LF + HF)
 */
typedef struct {
  float lf, hf, tp;
} FreqDomainResults;

static void _hrv_frequency(const int *peaks, int n_peaks, int sampling_rate,
                           FreqDomainResults *out) {
  out->lf = NAN;
  out->hf = NAN;
  out->tp = NAN;

  if (n_peaks < 4)
    return;

  int n_nn = n_peaks - 1;
  float *nn_ms = (float *)malloc(n_nn * sizeof(float));
  float *nn_times = (float *)malloc(n_nn * sizeof(float));

  /* NN intervals in ms, and their timestamps (midpoint of each interval) */
  for (int i = 0; i < n_nn; i++) {
    nn_ms[i] =
        1000.0f * (float)(peaks[i + 1] - peaks[i]) / (float)sampling_rate;
    nn_times[i] = (float)(peaks[i] + peaks[i + 1]) / (2.0f * sampling_rate);
  }

  /* Resample NN to uniform 4 Hz using PCHIP */
  float resample_fs = 4.0f;
  float t_start = nn_times[0];
  float t_end = nn_times[n_nn - 1];
  float duration = t_end - t_start;
  int n_resamp = (int)(duration * resample_fs) + 1;

  if (n_resamp < WELCH_NFFT || n_resamp < 8) {
    free(nn_ms);
    free(nn_times);
    return;
  }

  float *t_uniform = (float *)malloc(n_resamp * sizeof(float));
  float *nn_resamp = (float *)malloc(n_resamp * sizeof(float));

  for (int i = 0; i < n_resamp; i++)
    t_uniform[i] = t_start + (float)i / resample_fs;

  pchip_interpolate(nn_times, nn_ms, n_nn, t_uniform, nn_resamp, n_resamp);

  /* Remove mean (detrend) */
  float mean_val = 0.0f;
  for (int i = 0; i < n_resamp; i++)
    mean_val += nn_resamp[i];
  mean_val /= n_resamp;
  for (int i = 0; i < n_resamp; i++)
    nn_resamp[i] -= mean_val;

  /* Welch PSD */
  int n_psd = WELCH_NFFT / 2 + 1;
  float *psd = (float *)malloc(n_psd * sizeof(float));
  float *freqs = (float *)malloc(n_psd * sizeof(float));
  int n_out_psd;
  int ret = welch_psd(nn_resamp, n_resamp, resample_fs, WELCH_NFFT,
                      WELCH_OVERLAP, psd, freqs, &n_out_psd);

  if (ret == 0) {
    /* Integrate PSD in frequency bands */
    float df = freqs[1] - freqs[0];
    float lf_sum = 0.0f, hf_sum = 0.0f, tp_sum = 0.0f;

    for (int i = 0; i < n_out_psd; i++) {
      float f = freqs[i];
      if (f <= 0.4f) {
        tp_sum += psd[i] * df;
        if (f >= 0.04f && f < 0.15f)
          lf_sum += psd[i] * df;
        if (f >= 0.15f && f <= 0.4f)
          hf_sum += psd[i] * df;
      }
    }

    /* Convert from ms² to standard units */
    out->lf = lf_sum;
    out->hf = hf_sum;
    out->tp = tp_sum;
  }

  free(psd);
  free(freqs);
  free(t_uniform);
  free(nn_resamp);
  free(nn_ms);
  free(nn_times);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Helper: compute all time + nonlinear features for a given set of peaks
 * ═══════════════════════════════════════════════════════════════════════════
 */

typedef struct {
  float rmssd;
  float rate;
  float rate_80;
  float rate_20;
  float pnn50;
  float pnn20;
  float sd1, sd2, sd1sd2, csi, cvi, csi_modified;
} HRVWindowResults;

static void _compute_hrv_for_peaks(const int *peaks, int n_peaks,
                                   int sampling_rate, HRVWindowResults *res) {
  /* Initialize all to NAN */
  res->rmssd = NAN;
  res->rate = NAN;
  res->rate_80 = NAN;
  res->rate_20 = NAN;
  res->pnn50 = NAN;
  res->pnn20 = NAN;
  res->sd1 = NAN;
  res->sd2 = NAN;
  res->sd1sd2 = NAN;
  res->csi = NAN;
  res->cvi = NAN;
  res->csi_modified = NAN;

  if (n_peaks < 2)
    return;

  float nn_ms[MAX_NN_INTERVALS];
  int n_nn = _peaks_to_nn(peaks, n_peaks, sampling_rate, nn_ms);
  if (n_nn < 1)
    return;

  res->rmssd = _hrv_rmssd(nn_ms, n_nn);
  res->rate = _hrv_rate(nn_ms, n_nn);
  res->rate_80 = _hrv_rate_percentile(nn_ms, n_nn, 80.0f);
  res->rate_20 = _hrv_rate_percentile(nn_ms, n_nn, 20.0f);
  res->pnn50 = _hrv_pnn(nn_ms, n_nn, 50.0f);
  res->pnn20 = _hrv_pnn(nn_ms, n_nn, 20.0f);

  PoincareResults poincare;
  _hrv_poincare(nn_ms, n_nn, &poincare);
  res->sd1 = poincare.sd1;
  res->sd2 = poincare.sd2;
  res->sd1sd2 = poincare.sd1sd2;
  res->csi = poincare.csi;
  res->cvi = poincare.cvi;
  res->csi_modified = poincare.csi_modified;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Public API
 * ═══════════════════════════════════════════════════════════════════════════
 */

int hr_filter_state_init(HRFilterState *state, int ppg_fs) {
  memset(state, 0, sizeof(*state));

  /* Bandpass 0.5–8 Hz, order 2 (Elgendi-style) */
  if (sos_design_butter(&state->ppg_bandpass, FILTER_BANDPASS, PPG_CLEAN_ORDER,
                        PPG_CLEAN_LOW_HZ, PPG_CLEAN_HIGH_HZ,
                        (float)ppg_fs) != 0)
    return -1;

  state->initialized = 1;
  return 0;
}

int extract_hrv_features(const float *ppg, int ppg_samples, int ppg_fs,
                         HeartRateNightCache *cache,
                         HRFilterState *filter_state, HRVFeatures *features) {
  /* Initialize all features to NAN */
  float *fptr = (float *)features;
  int n_fields = sizeof(HRVFeatures) / sizeof(float);
  for (int i = 0; i < n_fields; i++)
    fptr[i] = NAN;

  /* ── Step 1: Clean PPG (bandpass filter, Elgendi) ── */
  float *ppg_clean = (float *)malloc(ppg_samples * sizeof(float));
  memcpy(ppg_clean, ppg, ppg_samples * sizeof(float));
  sos_filter(&filter_state->ppg_bandpass, ppg_clean, ppg_samples);

  /* ── Step 2: Find peaks ── */
  PeakResult peak_result;
  /* Compute min_height as mean + 0.5*std of the cleaned signal */
  float sum = 0.0f, sum2 = 0.0f;
  for (int i = 0; i < ppg_samples; i++) {
    sum += ppg_clean[i];
    sum2 += ppg_clean[i] * ppg_clean[i];
  }
  float mean_val = sum / ppg_samples;
  float std_val = sqrtf(sum2 / ppg_samples - mean_val * mean_val);
  float min_height = mean_val + 0.3f * std_val;

  int min_dist =
      (int)(ppg_fs * 0.4f); /* min ~0.4s between peaks (150 bpm max) */
  find_peaks(ppg_clean, ppg_samples, min_height, min_dist, &peak_result);

  /* ── Step 3: Push peaks into cache ── */
  hr_cache_push_epoch(cache, peak_result.indices, peak_result.count,
                      ppg_samples);

  free(ppg_clean);

  /* ── Step 4: Extract features over different windows ── */
  /*
   * Windows are centred on sleep_stage_calculation_epoch, which is
   * FEATURE_DELAY_EPOCHS * EPOCH_DURATION_SEC seconds behind the current time.
   *
   * Current total time = cache->total_samples_seen / sampling_rate
   * sleep_stage_calc_time = current_time - FEATURE_DELAY_EPOCHS *
   * EPOCH_DURATION_SEC
   *
   * For each window size, we get peaks within
   *   [calc_centre - win/2, calc_centre + win/2)
   */
  float current_time_sec = (float)cache->total_samples_seen / (float)ppg_fs;
  float calc_centre =
      current_time_sec - (float)(FEATURE_DELAY_EPOCHS * EPOCH_DURATION_SEC);

  if (calc_centre < 0.0f) {
    return -1; /* Not enough data accumulated */
  }

  /* Window definitions for HR features:
   * Python uses annotation_window_extensions: [0, 0.5, 1.5, 4.5, 9.5]
   * → window sizes: 30, 60, 120, 300, 600 seconds */
  typedef struct {
    int win_sec;
  } WinDef;
  WinDef wins[] = {{30}, {60}, {120}, {300}, {600}};
  int n_wins = 5;

  int *win_peaks = (int *)malloc(CACHE_HR_MAX_PEAKS * sizeof(int));

  for (int w = 0; w < n_wins; w++) {
    float half = (float)wins[w].win_sec / 2.0f;
    float t_start = calc_centre - half;
    float t_end = calc_centre + half;
    if (t_start < 0.0f)
      t_start = 0.0f;

    int start_sample = (int)(t_start * ppg_fs);
    int end_sample = (int)(t_end * ppg_fs);

    int n_win_peaks = hr_cache_get_peaks_in_range(
        cache, start_sample, end_sample, win_peaks, CACHE_HR_MAX_PEAKS);

    HRVWindowResults res;
    _compute_hrv_for_peaks(win_peaks, n_win_peaks, ppg_fs, &res);

    switch (wins[w].win_sec) {
    case 30:
      features->HRV_RMSSD_30s = res.rmssd;
      features->HRV_SD1_30s = res.sd1;
      break;
    case 60:
      features->HRV_RMSSD_60s = res.rmssd;
      features->HRV_SD1_60s = res.sd1;
      break;
    case 120:
      features->HRV_RMSSD_120s = res.rmssd;
      features->HRV_Rate_120s = res.rate;
      features->HRV_Rate_80_120s = res.rate_80;
      features->HRV_Rate_20_120s = res.rate_20;
      features->HRV_SD1_120s = res.sd1;
      features->HRV_SD2_120s = res.sd2;
      features->HRV_CVI_120s = res.cvi;
      break;
    case 300:
      features->HRV_Rate_300s = res.rate;
      features->HRV_Rate_80_300s = res.rate_80;
      features->HRV_pNN50_300s = res.pnn50;
      features->HRV_pNN20_300s = res.pnn20;
      features->HRV_CSI_300s = res.csi;
      features->HRV_CVI_300s = res.cvi;
      break;
    case 600:
      features->HRV_RMSSD_600s = res.rmssd;
      features->HRV_Rate_600s = res.rate;
      features->HRV_Rate_80_600s = res.rate_80;
      features->HRV_pNN50_600s = res.pnn50;
      features->HRV_SD1_600s = res.sd1;
      features->HRV_SD2_600s = res.sd2;
      features->HRV_SD1SD2_600s = res.sd1sd2;
      features->HRV_CSI_600s = res.csi;
      features->HRV_CVI_600s = res.cvi;
      features->HRV_CSI_Modified_600s = res.csi_modified;
      break;
    }
  }

  /* Frequency-domain features (only for 600s window) */
  {
    float half = 300.0f;
    float t_start = calc_centre - half;
    float t_end = calc_centre + half;
    if (t_start < 0.0f)
      t_start = 0.0f;

    int start_sample = (int)(t_start * ppg_fs);
    int end_sample = (int)(t_end * ppg_fs);

    int n_win_peaks = hr_cache_get_peaks_in_range(
        cache, start_sample, end_sample, win_peaks, CACHE_HR_MAX_PEAKS);

    FreqDomainResults freq;
    _hrv_frequency(win_peaks, n_win_peaks, ppg_fs, &freq);
    features->HRV_HF_600s = freq.hf;
    features->HRV_LF_600s = freq.lf;
    features->HRV_TP_600s = freq.tp;
  }

  free(win_peaks);
  return 0;
}
