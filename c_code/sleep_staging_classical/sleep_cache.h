/**
 * @file sleep_cache.h
 * @brief Circular-buffer caches for motion, heart-rate, and respiratory data.
 *
 * All caches use fixed-size arrays (no dynamic allocation after init).
 * They operate as circular queues sized by the constants in constants.h.
 */
#ifndef SLEEP_CACHE_H
#define SLEEP_CACHE_H

#include "constants.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 *  Motion Night Cache
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Stores per-30-s-window activity counts for FMPre and FMPost signals.
 *
 * Circular queue: newest data at (head - 1), oldest at
 * (head - count) mod MAX_WINDOWS.
 *
 * Fields stored per window (matching the LDA feature requirements):
 *   - pim_fmpre, tim_fmpre   (PIM, TIM for FMPre signal)
 *   - pim_fmpost, tim_fmpost (PIM, TIM for FMPost signal)
 */
typedef struct {
  float pim_fmpre[CACHE_MOTION_MAX_WINDOWS];
  float tim_fmpre[CACHE_MOTION_MAX_WINDOWS];
  float pim_fmpost[CACHE_MOTION_MAX_WINDOWS];
  float tim_fmpost[CACHE_MOTION_MAX_WINDOWS];

  int head;  /**< Next write position (0 .. MAX_WINDOWS - 1). */
  int count; /**< Number of valid entries (0 .. MAX_WINDOWS). */
} MotionNightCache;

/**
 * Initialize (zero-out) a MotionNightCache.
 */
void motion_cache_init(MotionNightCache *cache);

/**
 * Push one epoch's activity counts into the cache.
 */
void motion_cache_push(MotionNightCache *cache, float pim_fmpre,
                       float tim_fmpre, float pim_fmpost, float tim_fmpost);

/**
 * Sum cached values over a range of epochs relative to the current head.
 *
 * @param cache         The motion cache.
 * @param epochs_back   How many epochs back from the most recently pushed
 *                      epoch is the *centre* of the window. For the
 *                      sleep_stage_calculation_epoch, this is
 * FEATURE_DELAY_EPOCHS.
 * @param half_span     Number of epochs on *each side* of the centre to
 * include. total window = (1 + 2*half_span) epochs.
 * @param sum_pim_fmpre     Output: sum of pim_fmpre values in window.
 * @param sum_tim_fmpre     Output: sum of tim_fmpre values in window.
 * @param sum_pim_fmpost    Output: sum of pim_fmpost values in window.
 * @param sum_tim_fmpost    Output: sum of tim_fmpost values in window.
 * @return              0 on success, -1 if not enough data in cache.
 */
int motion_cache_sum_window(const MotionNightCache *cache, int epochs_back,
                            int half_span, float *sum_pim_fmpre,
                            float *sum_tim_fmpre, float *sum_pim_fmpost,
                            float *sum_tim_fmpost);

/**
 * Destroy / cleanup (no-op for stack-allocated, provided for API consistency).
 */
void motion_cache_destroy(MotionNightCache *cache);

/* ═══════════════════════════════════════════════════════════════════════════
 *  Heart Rate Night Cache
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Stores detected PPG peak sample-indices across epochs in a circular buffer.
 *
 * Each peak index is stored as a *global* sample offset (cumulative across
 * all epochs processed so far), so that NN-interval computation works
 * across epoch boundaries.
 */
typedef struct {
  int peak_indices[CACHE_HR_MAX_PEAKS]; /**< Global sample indices of peaks. */
  int head;               /**< Next write position in peak_indices. */
  int count;              /**< Number of valid peaks (0 .. MAX_PEAKS). */
  int total_samples_seen; /**< Cumulative sample count across all epochs. */
  int sampling_rate;      /**< PPG sampling rate (Hz). */
} HeartRateNightCache;

/**
 * Initialize a HeartRateNightCache.
 */
void hr_cache_init(HeartRateNightCache *cache, int sampling_rate);

/**
 * Push peak indices from one epoch.  The indices must be relative to the
 * *current epoch start* (0 .. PPG_EPOCH_SAMPLES-1).  They will be
 * converted to global sample offsets internally.
 *
 * @param cache         The HR cache.
 * @param local_peaks   Peak indices relative to current epoch start.
 * @param n_peaks       Number of peaks to push.
 * @param epoch_samples Number of samples in this epoch (for advancing the
 * counter).
 */
void hr_cache_push_epoch(HeartRateNightCache *cache, const int *local_peaks,
                         int n_peaks, int epoch_samples);

/**
 * Retrieve peak indices that fall within a sample range.
 *
 * @param cache             The HR cache.
 * @param start_sample      Start of range (global sample index, inclusive).
 * @param end_sample        End of range (global sample index, exclusive).
 * @param out_peaks         Output array for matching peak indices.
 * @param max_out           Max capacity of out_peaks.
 * @return                  Number of peaks in the range.
 */
int hr_cache_get_peaks_in_range(const HeartRateNightCache *cache,
                                int start_sample, int end_sample,
                                int *out_peaks, int max_out);

void hr_cache_destroy(HeartRateNightCache *cache);

/* ═══════════════════════════════════════════════════════════════════════════
 *  Respiratory Night Cache
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Stores PPG peak indices, peak widths, and peak times for respiratory
 * feature extraction.
 */
typedef struct {
  int peak_indices[CACHE_RESP_MAX_PEAKS]; /**< Global sample indices. */
  float
      peak_widths[CACHE_RESP_MAX_PEAKS]; /**< Width at half-height (samples). */
  float peak_times[CACHE_RESP_MAX_PEAKS]; /**< Peak time in seconds (global). */
  int head;
  int count;
  int total_samples_seen;
  int sampling_rate;
} RespiratoryNightCache;

/**
 * Initialize a RespiratoryNightCache.
 */
void resp_cache_init(RespiratoryNightCache *cache, int sampling_rate);

/**
 * Push peaks from one epoch into the respiratory cache.
 *
 * @param cache             The respiratory cache.
 * @param local_peak_indices Peak indices relative to epoch start.
 * @param local_widths      Peak widths (in samples) for each peak.
 * @param n_peaks           Number of peaks.
 * @param epoch_samples     Samples in this epoch (for advancing counter).
 */
void resp_cache_push_epoch(RespiratoryNightCache *cache,
                           const int *local_peak_indices,
                           const float *local_widths, int n_peaks,
                           int epoch_samples);

/**
 * Retrieve peaks within a time range.
 *
 * @param cache           The respiratory cache.
 * @param start_time_sec  Start time (seconds, inclusive).
 * @param end_time_sec    End time (seconds, exclusive).
 * @param out_times       Output peak times.
 * @param out_widths      Output peak widths.
 * @param max_out         Capacity of output arrays.
 * @return                Number of peaks in range.
 */
int resp_cache_get_peaks_in_range(const RespiratoryNightCache *cache,
                                  float start_time_sec, float end_time_sec,
                                  float *out_times, float *out_widths,
                                  int max_out);

void resp_cache_destroy(RespiratoryNightCache *cache);

#ifdef __cplusplus
}
#endif

#endif /* SLEEP_CACHE_H */
