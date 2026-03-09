/**
 * @file respiratory_features.c
 * @brief Implementation of respiratory feature extraction from PPG.
 */
#include "respiratory_features.h"
#include "../constants.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef NAN
#define NAN (0.0f / 0.0f)
#endif

/* ── Max values for internal buffers ──────────────────────────────────── */
#define RESP_MAX_WIN_PEAKS 2048
#define RESP_MAX_RESAMP 4096

/* ═══════════════════════════════════════════════════════════════════════════
 *  Internal: RRV time-domain metrics (matching Python _rsp_rrv_time)
 * ═══════════════════════════════════════════════════════════════════════════
 */

typedef struct {
  float mean_bb;
  float median_bb;
  float sdbb;
  float cvbb;
  float rmssd;
} RRVTimeResults;

static void _rrv_time_domain(const float *bbi_ms, int n, RRVTimeResults *out) {
  out->mean_bb = NAN;
  out->median_bb = NAN;
  out->sdbb = NAN;
  out->cvbb = NAN;
  out->rmssd = NAN;

  if (n < 1)
    return;

  /* Mean */
  float sum = 0.0f;
  for (int i = 0; i < n; i++)
    sum += bbi_ms[i];
  float mean_val = sum / n;
  out->mean_bb = mean_val;

  /* Median */
  float *tmp = (float *)malloc(n * sizeof(float));
  memcpy(tmp, bbi_ms, n * sizeof(float));
  out->median_bb = median_inplace(tmp, n);
  free(tmp);

  /* SDBB (sample std) */
  if (n > 1) {
    float var_sum = 0.0f;
    for (int i = 0; i < n; i++) {
      float d = bbi_ms[i] - mean_val;
      var_sum += d * d;
    }
    float sdbb = sqrtf(var_sum / (n - 1));
    out->sdbb = sdbb;
    out->cvbb = (mean_val > 1e-12f) ? sdbb / mean_val : NAN;
  }

  /* RMSSD */
  if (n > 1) {
    float sq_sum = 0.0f;
    for (int i = 0; i < n - 1; i++) {
      float d = bbi_ms[i + 1] - bbi_ms[i];
      sq_sum += d * d;
    }
    out->rmssd = sqrtf(sq_sum / (n - 1));
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Internal: Extract respiratory signal from window of cached peaks/widths
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Given peak times and widths from the cache, produce a respiratory signal
 * by outlier removal → PCHIP resample → bandpass → find resp peaks → BBI.
 *
 * @param peak_times    Peak times in seconds.
 * @param peak_widths_in Peak widths.
 * @param n_peaks       Number of peaks.
 * @param resp_bp       Bandpass filter for respiratory band (fresh state each
 * call).
 * @param bbi_out       Output BBI (breath-to-breath intervals) in ms.
 * @param max_bbi       Max capacity of bbi_out.
 * @return              Number of BBIs, or -1 on failure.
 */
static int _extract_resp_bbi(const float *peak_times,
                             const float *peak_widths_in, int n_peaks,
                             float *bbi_out, int max_bbi) {
  if (n_peaks < 3)
    return -1;

  /* 1. Remove outliers from peak widths */
  float *clean_times = (float *)malloc(n_peaks * sizeof(float));
  float *clean_widths = (float *)malloc(n_peaks * sizeof(float));

  int n_clean =
      remove_outliers_mad(peak_times, peak_widths_in, n_peaks, clean_times,
                          clean_widths, RESP_OUTLIER_THRESHOLD);
  if (n_clean < 3) {
    free(clean_times);
    free(clean_widths);
    return -1;
  }

  /* 2. Resample to uniform grid at RESP_TARGET_FREQ Hz using PCHIP */
  float t_start = clean_times[0];
  float t_end = clean_times[n_clean - 1];
  float duration = t_end - t_start;
  int n_resamp = (int)(duration * RESP_TARGET_FREQ) + 1;
  if (n_resamp < 4 || n_resamp > RESP_MAX_RESAMP) {
    free(clean_times);
    free(clean_widths);
    return -1;
  }

  float *t_uniform = (float *)malloc(n_resamp * sizeof(float));
  float *resp_raw = (float *)malloc(n_resamp * sizeof(float));

  for (int i = 0; i < n_resamp; i++)
    t_uniform[i] = t_start + (float)i / RESP_TARGET_FREQ;

  pchip_interpolate(clean_times, clean_widths, n_clean, t_uniform, resp_raw,
                    n_resamp);

  free(clean_times);
  free(clean_widths);

  /* 3. Bandpass filter (respiratory band 0.067–1 Hz at RESP_TARGET_FREQ) */
  SOSFilter bp;
  sos_design_butter(&bp, FILTER_BANDPASS, 4, RESP_BP_LOW, RESP_BP_HIGH,
                    RESP_TARGET_FREQ);
  sos_filter(&bp, resp_raw, n_resamp);

  /* 4. Find respiratory peaks (troughs = inhalation onsets) */
  PeakResult resp_peaks;
  /* Min distance for resp: assume max 60 breaths/min → 1s → 12 samples at 12Hz
   */
  int resp_min_dist = (int)(RESP_TARGET_FREQ * 1.0f);
  find_peaks(resp_raw, n_resamp, -FLT_MAX, resp_min_dist, &resp_peaks);

  /* 5. Compute breath-to-breath intervals (BBI) in ms */
  int n_bbi = 0;
  for (int i = 0; i < resp_peaks.count - 1 && n_bbi < max_bbi; i++) {
    float dt = (float)(resp_peaks.indices[i + 1] - resp_peaks.indices[i]) /
               RESP_TARGET_FREQ;
    bbi_out[n_bbi++] = dt * 1000.0f; /* ms */
  }

  free(t_uniform);
  free(resp_raw);

  return n_bbi;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Public API
 * ═══════════════════════════════════════════════════════════════════════════
 */

int resp_filter_state_init(RespFilterState *state, int ppg_fs) {
  memset(state, 0, sizeof(*state));

  /* Highpass 0.067 Hz, order 4 */
  if (sos_design_butter(&state->ppg_hp, FILTER_HIGHPASS, 4, RESP_HP_FREQ, 0,
                        (float)ppg_fs) != 0)
    return -1;

  /* Lowpass 35 Hz, order 4 */
  if (sos_design_butter(&state->ppg_lp, FILTER_LOWPASS, 4, RESP_LP_FREQ, 0,
                        (float)ppg_fs) != 0)
    return -1;

  /* Bandpass 0.067–1 Hz at resp target freq (used freshly per window) */
  if (sos_design_butter(&state->resp_bp, FILTER_BANDPASS, 4, RESP_BP_LOW,
                        RESP_BP_HIGH, RESP_TARGET_FREQ) != 0)
    return -1;

  state->initialized = 1;
  return 0;
}

int extract_rrv_features(const float *ppg, int ppg_samples, int ppg_fs,
                         RespiratoryNightCache *cache,
                         RespFilterState *filter_state, RRVFeatures *features) {
  /* Initialize all to NAN */
  float *fptr = (float *)features;
  int n_fields = sizeof(RRVFeatures) / sizeof(float);
  for (int i = 0; i < n_fields; i++)
    fptr[i] = NAN;

  /* ── Step 1: Pre-process PPG (highpass → lowpass) ── */
  float *ppg_filt = (float *)malloc(ppg_samples * sizeof(float));
  memcpy(ppg_filt, ppg, ppg_samples * sizeof(float));
  sos_filter(&filter_state->ppg_hp, ppg_filt, ppg_samples);
  sos_filter(&filter_state->ppg_lp, ppg_filt, ppg_samples);

  /* ── Step 2: Find PPG peaks ── */
  PeakResult peak_result;
  int min_dist = (int)(ppg_fs * 0.4f);
  /* Use adaptive threshold */
  float sum = 0.0f, sum2 = 0.0f;
  for (int i = 0; i < ppg_samples; i++) {
    sum += ppg_filt[i];
    sum2 += ppg_filt[i] * ppg_filt[i];
  }
  float mean_val = sum / ppg_samples;
  float std_val = sqrtf(sum2 / ppg_samples - mean_val * mean_val);
  float min_height = mean_val + 0.3f * std_val;

  find_peaks(ppg_filt, ppg_samples, min_height, min_dist, &peak_result);

  /* ── Step 3: Compute peak widths ── */
  float *widths = (float *)malloc(peak_result.count * sizeof(float));
  if (peak_result.count > 0) {
    peak_widths(ppg_filt, ppg_samples, peak_result.indices, peak_result.count,
                widths, 0.5f);
  }

  /* ── Step 4: Push into respiratory cache ── */
  resp_cache_push_epoch(cache, peak_result.indices, widths, peak_result.count,
                        ppg_samples);

  free(ppg_filt);
  free(widths);

  /* ── Step 5: Extract RRV features over different windows ── */
  float current_time_sec = (float)cache->total_samples_seen / (float)ppg_fs;
  float calc_centre =
      current_time_sec - (float)(FEATURE_DELAY_EPOCHS * EPOCH_DURATION_SEC);

  if (calc_centre < 0.0f) {
    return -1;
  }

  /* Window definitions for resp features:
   * Python uses annotation_window_extensions: [0, 0.5, 1.5, 4.5, 9.5]
   * → window sizes: 30, 60, 120, 300, 600 seconds
   * But only 120, 300, 600 are used by LDA features */
  typedef struct {
    int win_sec;
  } WinDef;
  WinDef wins[] = {{120}, {300}, {600}};
  int n_wins = 3;

  float *win_times = (float *)malloc(CACHE_RESP_MAX_PEAKS * sizeof(float));
  float *win_widths = (float *)malloc(CACHE_RESP_MAX_PEAKS * sizeof(float));
  float *bbi_buf = (float *)malloc(RESP_MAX_WIN_PEAKS * sizeof(float));

  for (int w = 0; w < n_wins; w++) {
    float half = (float)wins[w].win_sec / 2.0f;
    float t_start = calc_centre - half;
    float t_end = calc_centre + half;
    if (t_start < 0.0f)
      t_start = 0.0f;

    int n_win_peaks = resp_cache_get_peaks_in_range(
        cache, t_start, t_end, win_times, win_widths, CACHE_RESP_MAX_PEAKS);

    int n_bbi = _extract_resp_bbi(win_times, win_widths, n_win_peaks, bbi_buf,
                                  RESP_MAX_WIN_PEAKS);

    RRVTimeResults rrv;
    if (n_bbi > 0) {
      _rrv_time_domain(bbi_buf, n_bbi, &rrv);
    } else {
      rrv.mean_bb = NAN;
      rrv.median_bb = NAN;
      rrv.sdbb = NAN;
      rrv.cvbb = NAN;
      rrv.rmssd = NAN;
    }

    switch (wins[w].win_sec) {
    case 120:
      features->RRV_MeanBB_120s = rrv.mean_bb;
      features->RRV_SDBB_120s = rrv.sdbb;
      features->RRV_CVBB_120s = rrv.cvbb;
      break;
    case 300:
      features->RRV_MeanBB_300s = rrv.mean_bb;
      features->RRV_MedianBB_300s = rrv.median_bb;
      features->RRV_CVBB_300s = rrv.cvbb;
      break;
    case 600:
      features->RRV_MeanBB_600s = rrv.mean_bb;
      break;
    }
  }

  free(win_times);
  free(win_widths);
  free(bbi_buf);

  return 0;
}
