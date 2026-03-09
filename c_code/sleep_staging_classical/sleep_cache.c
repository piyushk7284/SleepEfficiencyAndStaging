/**
 * @file sleep_cache.c
 * @brief Implementation of circular-buffer caches.
 */
#include "sleep_cache.h"
#include <string.h>

/* ═══════════════════════════════════════════════════════════════════════════
 *  Motion Night Cache
 * ═══════════════════════════════════════════════════════════════════════════
 */

void motion_cache_init(MotionNightCache *cache) {
  memset(cache, 0, sizeof(*cache));
}

void motion_cache_push(MotionNightCache *cache, float pim_fmpre,
                       float tim_fmpre, float pim_fmpost, float tim_fmpost) {
  int idx = cache->head;
  cache->pim_fmpre[idx] = pim_fmpre;
  cache->tim_fmpre[idx] = tim_fmpre;
  cache->pim_fmpost[idx] = pim_fmpost;
  cache->tim_fmpost[idx] = tim_fmpost;

  cache->head = (idx + 1) % CACHE_MOTION_MAX_WINDOWS;
  if (cache->count < CACHE_MOTION_MAX_WINDOWS)
    cache->count++;
}

int motion_cache_sum_window(const MotionNightCache *cache, int epochs_back,
                            int half_span, float *sum_pim_fmpre,
                            float *sum_tim_fmpre, float *sum_pim_fmpost,
                            float *sum_tim_fmpost) {
  /* Centre of the window is `epochs_back` positions before the most recent
   * entry. The window extends half_span on each side → total (1 + 2*half_span)
   * epochs. The most recent entry is at (head - 1) mod MAX. */

  int total_epochs = 1 + 2 * half_span;
  int start_back =
      epochs_back + half_span; /* oldest epoch needed (relative to head - 1) */

  if (start_back >= cache->count)
    return -1;

  *sum_pim_fmpre = 0.0f;
  *sum_tim_fmpre = 0.0f;
  *sum_pim_fmpost = 0.0f;
  *sum_tim_fmpost = 0.0f;

  for (int i = 0; i < total_epochs; i++) {
    int back = start_back - i;
    if (back < 0 || back >= cache->count)
      continue;

    /* Index in the circular buffer:
     * head - 1 is the most recent, head - 1 - back is `back` steps before that
     */
    int idx = (cache->head - 1 - back + CACHE_MOTION_MAX_WINDOWS * 2) %
              CACHE_MOTION_MAX_WINDOWS;

    *sum_pim_fmpre += cache->pim_fmpre[idx];
    *sum_tim_fmpre += cache->tim_fmpre[idx];
    *sum_pim_fmpost += cache->pim_fmpost[idx];
    *sum_tim_fmpost += cache->tim_fmpost[idx];
  }

  return 0;
}

void motion_cache_destroy(MotionNightCache *cache) {
  (void)cache; /* No-op for stack/static allocation */
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Heart Rate Night Cache
 * ═══════════════════════════════════════════════════════════════════════════
 */

void hr_cache_init(HeartRateNightCache *cache, int sampling_rate) {
  memset(cache, 0, sizeof(*cache));
  cache->sampling_rate = sampling_rate;
}

void hr_cache_push_epoch(HeartRateNightCache *cache, const int *local_peaks,
                         int n_peaks, int epoch_samples) {
  int offset = cache->total_samples_seen;

  for (int i = 0; i < n_peaks; i++) {
    int global_idx = offset + local_peaks[i];
    int pos = cache->head;
    cache->peak_indices[pos] = global_idx;
    cache->head = (pos + 1) % CACHE_HR_MAX_PEAKS;
    if (cache->count < CACHE_HR_MAX_PEAKS)
      cache->count++;
  }

  cache->total_samples_seen += epoch_samples;
}

int hr_cache_get_peaks_in_range(const HeartRateNightCache *cache,
                                int start_sample, int end_sample,
                                int *out_peaks, int max_out) {
  int result_count = 0;

  /* Iterate over all valid entries in the circular buffer */
  for (int i = 0; i < cache->count && result_count < max_out; i++) {
    int idx = (cache->head - cache->count + i + CACHE_HR_MAX_PEAKS) %
              CACHE_HR_MAX_PEAKS;
    int peak = cache->peak_indices[idx];
    if (peak >= start_sample && peak < end_sample) {
      out_peaks[result_count++] = peak;
    }
  }

  return result_count;
}

void hr_cache_destroy(HeartRateNightCache *cache) { (void)cache; }

/* ═══════════════════════════════════════════════════════════════════════════
 *  Respiratory Night Cache
 * ═══════════════════════════════════════════════════════════════════════════
 */

void resp_cache_init(RespiratoryNightCache *cache, int sampling_rate) {
  memset(cache, 0, sizeof(*cache));
  cache->sampling_rate = sampling_rate;
}

void resp_cache_push_epoch(RespiratoryNightCache *cache,
                           const int *local_peak_indices,
                           const float *local_widths, int n_peaks,
                           int epoch_samples) {
  int offset = cache->total_samples_seen;
  float fs = (float)cache->sampling_rate;

  for (int i = 0; i < n_peaks; i++) {
    int global_idx = offset + local_peak_indices[i];
    float peak_time = (float)global_idx / fs;

    int pos = cache->head;
    cache->peak_indices[pos] = global_idx;
    cache->peak_widths[pos] = local_widths[i];
    cache->peak_times[pos] = peak_time;
    cache->head = (pos + 1) % CACHE_RESP_MAX_PEAKS;
    if (cache->count < CACHE_RESP_MAX_PEAKS)
      cache->count++;
  }

  cache->total_samples_seen += epoch_samples;
}

int resp_cache_get_peaks_in_range(const RespiratoryNightCache *cache,
                                  float start_time_sec, float end_time_sec,
                                  float *out_times, float *out_widths,
                                  int max_out) {
  int result_count = 0;

  for (int i = 0; i < cache->count && result_count < max_out; i++) {
    int idx = (cache->head - cache->count + i + CACHE_RESP_MAX_PEAKS) %
              CACHE_RESP_MAX_PEAKS;
    float t = cache->peak_times[idx];
    if (t >= start_time_sec && t < end_time_sec) {
      out_times[result_count] = t;
      out_widths[result_count] = cache->peak_widths[idx];
      result_count++;
    }
  }

  return result_count;
}

void resp_cache_destroy(RespiratoryNightCache *cache) { (void)cache; }
