/**
 * @file motion_features.c
 * @brief Implementation of motion feature extraction.
 */
#include "motion_features.h"
#include "../constants.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ── Internal: Activity count metrics ─────────────────────────────────── */

/**
 * Garmin-style Zero Crossing Mode: count sign changes where |signal| ≥
 * threshold.
 */
static int _garmin_zcm(const float *signal, int n, float threshold) {
  int count = 0;
  for (int i = 1; i < n; i++) {
    if (fabsf(signal[i]) >= threshold) {
      int cur_sign = (signal[i] >= 0.0f) ? 1 : -1;
      int prev_sign = (signal[i - 1] >= 0.0f) ? 1 : -1;
      if (cur_sign != prev_sign)
        count++;
    }
  }
  return count;
}

/**
 * Time Above Threshold: total time (seconds) the signal exceeds threshold.
 */
static float _time_above_threshold(const float *signal, int n, float threshold,
                                   float fs) {
  int count = 0;
  for (int i = 0; i < n; i++) {
    if (signal[i] > threshold)
      count++;
  }
  return (float)count / fs;
}

/**
 * Proportional Integration Mode: trapezoidal integral of |signal|.
 */
static float _proportional_integration_mode(const float *signal, int n,
                                            float fs) {
  if (n <= 1)
    return 0.0f;
  float dt = 1.0f / fs;
  float total = 0.0f;
  for (int i = 0; i < n - 1; i++) {
    total += (fabsf(signal[i]) + fabsf(signal[i + 1])) * 0.5f * dt;
  }
  return total;
}

/* ── Filter state initialization ──────────────────────────────────────── */

int motion_filter_state_init(MotionFilterState *state, float fs) {
  memset(state, 0, sizeof(*state));

  /* Gravity removal: highpass Butterworth at MOTION_GRAVITY_CUTOFF Hz */
  int order = MOTION_GRAVITY_ORDER;
  float cutoff = MOTION_GRAVITY_CUTOFF;

  /* We actually need a lowpass to estimate gravity, then subtract.
   * But it's equivalent to just highpass the signal to remove gravity.
   * The Python code does: gravity = lowpass(acc); dyn = acc - gravity
   * which is the same as: dyn = highpass(acc) for a complementary filter pair.
   * We'll use highpass directly. */
  if (sos_design_butter(&state->gravity_hp_x, FILTER_HIGHPASS, order, cutoff, 0,
                        fs) != 0)
    return -1;
  if (sos_design_butter(&state->gravity_hp_y, FILTER_HIGHPASS, order, cutoff, 0,
                        fs) != 0)
    return -1;
  if (sos_design_butter(&state->gravity_hp_z, FILTER_HIGHPASS, order, cutoff, 0,
                        fs) != 0)
    return -1;
  if (sos_design_butter(&state->gravity_hp_mag, FILTER_HIGHPASS, order, cutoff,
                        0, fs) != 0)
    return -1;

  state->initialized = 1;
  return 0;
}

/* ── Main feature extraction ──────────────────────────────────────────── */

int extract_motion_features(const float *acc_xyz, int accel_samples, float fs,
                            MotionNightCache *cache,
                            MotionFilterState *filter_state,
                            MotionFeatures *features) {
  /* Temporary buffers for this epoch */
  float *ax = (float *)malloc(accel_samples * sizeof(float));
  float *ay = (float *)malloc(accel_samples * sizeof(float));
  float *az = (float *)malloc(accel_samples * sizeof(float));
  float *fmpre = (float *)malloc(accel_samples * sizeof(float));
  float *fmpost = (float *)malloc(accel_samples * sizeof(float));

  /* De-interleave acc_xyz → separate axes */
  for (int i = 0; i < accel_samples; i++) {
    ax[i] = acc_xyz[i * 3 + 0];
    ay[i] = acc_xyz[i * 3 + 1];
    az[i] = acc_xyz[i * 3 + 2];
  }

  /* ── FMPre: Filter each axis (remove gravity), then compute magnitude ── */
  /* Copy and filter each axis with the persistent HP filters */
  float *ax_filt = (float *)malloc(accel_samples * sizeof(float));
  float *ay_filt = (float *)malloc(accel_samples * sizeof(float));
  float *az_filt = (float *)malloc(accel_samples * sizeof(float));

  memcpy(ax_filt, ax, accel_samples * sizeof(float));
  memcpy(ay_filt, ay, accel_samples * sizeof(float));
  memcpy(az_filt, az, accel_samples * sizeof(float));

  sos_filter(&filter_state->gravity_hp_x, ax_filt, accel_samples);
  sos_filter(&filter_state->gravity_hp_y, ay_filt, accel_samples);
  sos_filter(&filter_state->gravity_hp_z, az_filt, accel_samples);

  for (int i = 0; i < accel_samples; i++) {
    fmpre[i] = sqrtf(ax_filt[i] * ax_filt[i] + ay_filt[i] * ay_filt[i] +
                     az_filt[i] * az_filt[i]);
  }

  /* ── FMPost: Compute magnitude first, then remove gravity baseline ── */
  for (int i = 0; i < accel_samples; i++) {
    fmpost[i] = sqrtf(ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]);
  }
  sos_filter(&filter_state->gravity_hp_mag, fmpost, accel_samples);

  /* ── Compute activity counts for this epoch ── */
  float pim_fmpre_val =
      _proportional_integration_mode(fmpre, accel_samples, fs);
  float tim_fmpre_val =
      _time_above_threshold(fmpre, accel_samples, MOTION_THRESHOLD, fs);
  float pim_fmpost_val =
      _proportional_integration_mode(fmpost, accel_samples, fs);
  float tim_fmpost_val =
      _time_above_threshold(fmpost, accel_samples, MOTION_THRESHOLD, fs);

  /* Push into cache */
  motion_cache_push(cache, pim_fmpre_val, tim_fmpre_val, pim_fmpost_val,
                    tim_fmpost_val);

  /* ── Extract features for sleep_stage_calculation_epoch ── */
  /*
   * The sleep_stage_calculation_epoch is FEATURE_DELAY_EPOCHS epochs behind
   * the current epoch. Features are sums of cached values centred on that
   * epoch.
   *
   * Window sizes used:
   *   90s  → 3 epochs,  half_span = 1
   *   210s → 7 epochs,  half_span = 3
   *   450s → 15 epochs, half_span = 7
   *   570s → 19 epochs, half_span = 9
   */
  int delay = FEATURE_DELAY_EPOCHS;

  /* Feature window definitions: (half_span, window_seconds) */
  typedef struct {
    int half_span;
    int win_sec;
  } WinDef;
  WinDef wins[] = {
      {1, 90},
      {3, 210},
      {7, 450},
      {9, 570},
  };
  int n_wins = 4;

  /* Intermediate accumulators */
  float pim_fmpre_sums[4], tim_fmpre_sums[4];
  float pim_fmpost_sums[4], tim_fmpost_sums[4];

  int ret = 0;
  for (int w = 0; w < n_wins; w++) {
    float sp, st, spx, stx;
    int r = motion_cache_sum_window(cache, delay, wins[w].half_span, &sp, &st,
                                    &spx, &stx);
    if (r != 0) {
      ret = -1; /* Not enough data yet */
      break;
    }
    pim_fmpre_sums[w] = sp;
    tim_fmpre_sums[w] = st;
    pim_fmpost_sums[w] = spx;
    tim_fmpost_sums[w] = stx;
  }

  if (ret == 0) {
    /* Map window indices: 0=90s, 1=210s, 2=450s, 3=570s */
    features->fmpre_pim_90s = pim_fmpre_sums[0];
    features->fmpre_pim_210s = pim_fmpre_sums[1];
    features->fmpre_pim_570s = pim_fmpre_sums[3];
    features->fmpre_tim_450s = tim_fmpre_sums[2];
    features->fmpre_tim_570s = tim_fmpre_sums[3];

    features->fmpost_pim_210s = pim_fmpost_sums[1];
    features->fmpost_pim_450s = pim_fmpost_sums[2];
    features->fmpost_pim_570s = pim_fmpost_sums[3];
  }

  /* Cleanup */
  free(ax);
  free(ay);
  free(az);
  free(ax_filt);
  free(ay_filt);
  free(az_filt);
  free(fmpre);
  free(fmpost);

  return ret;
}
