/**
 * @file test_sleep_features.c
 * @brief Test harness for the sleep feature extraction C library.
 *
 * Generates synthetic accelerometer + PPG data, feeds 25 epochs (750 s)
 * to the engine, and validates that features are produced correctly
 * after the warm-up period.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "constants.h"
#include "sleep_features.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ── Synthetic signal generation ──────────────────────────────────────── */

static void generate_accel_epoch(float *buf, int n_samples, float fs,
                                 int epoch_idx) {
  float t_offset = epoch_idx * EPOCH_DURATION_SEC;
  for (int i = 0; i < n_samples; i++) {
    float t = t_offset + (float)i / fs;
    /* Gravity on z + small motion on x,y */
    buf[i * 3 + 0] = 0.05f * sinf(2.0f * (float)M_PI * 0.5f * t) +
                     0.01f * ((float)rand() / RAND_MAX - 0.5f);
    buf[i * 3 + 1] = 0.03f * sinf(2.0f * (float)M_PI * 0.3f * t) +
                     0.01f * ((float)rand() / RAND_MAX - 0.5f);
    buf[i * 3 + 2] = 1.0f + 0.02f * sinf(2.0f * (float)M_PI * 0.7f * t) +
                     0.01f * ((float)rand() / RAND_MAX - 0.5f);
  }
}

static void generate_ppg_epoch(float *buf, int n_samples, float fs,
                               int epoch_idx) {
  float t_offset = epoch_idx * EPOCH_DURATION_SEC;
  for (int i = 0; i < n_samples; i++) {
    float t = t_offset + (float)i / fs;
    /* Heart-rate like signal (~1 Hz) + harmonics + respiratory modulation */
    buf[i] = sinf(2.0f * (float)M_PI * 1.0f * t) +
             0.5f * sinf(2.0f * (float)M_PI * 2.0f * t) +
             0.2f * sinf(2.0f * (float)M_PI * 0.25f * t) +
             0.1f * ((float)rand() / RAND_MAX - 0.5f);
  }
}

/* ── Main ─────────────────────────────────────────────────────────────── */

int main(void) {
  printf("═══════════════════════════════════════════════════\n");
  printf("  Sleep Feature Extraction Library – Test Harness\n");
  printf("═══════════════════════════════════════════════════\n\n");

  int accel_fs = ACCEL_SAMPLING_RATE;
  int ppg_fs = PPG_SAMPLING_RATE;
  int accel_samples = ACCEL_EPOCH_SAMPLES;
  int ppg_samples = PPG_EPOCH_SAMPLES;

  printf("Configuration:\n");
  printf("  Accel FS:    %d Hz\n", accel_fs);
  printf("  PPG FS:      %d Hz\n", ppg_fs);
  printf("  Epoch:       %d s\n", EPOCH_DURATION_SEC);
  printf("  Accel/epoch: %d samples\n", accel_samples);
  printf("  PPG/epoch:   %d samples\n", ppg_samples);
  printf("  Feature delay: %d epochs (%d s)\n", FEATURE_DELAY_EPOCHS,
         FEATURE_DELAY_EPOCHS * EPOCH_DURATION_SEC);
  printf("  Total features: %d\n\n", SLEEP_FEATURES_COUNT);

  /* Initialize engine */
  SleepEngine *engine = sleep_engine_init(accel_fs, ppg_fs);
  if (!engine) {
    fprintf(stderr, "ERROR: Failed to initialize sleep engine.\n");
    return 1;
  }
  printf("✓ Engine initialized.\n\n");

  /* Allocate epoch buffers */
  float *accel_buf = (float *)malloc(accel_samples * 3 * sizeof(float));
  float *ppg_buf = (float *)malloc(ppg_samples * sizeof(float));
  SleepFeatures features;

  int n_epochs = 25;
  int first_valid_epoch = -1;

  srand(42);

  for (int e = 0; e < n_epochs; e++) {
    generate_accel_epoch(accel_buf, accel_samples, (float)accel_fs, e);
    generate_ppg_epoch(ppg_buf, ppg_samples, (float)ppg_fs, e);

    int ret = sleep_engine_process_epoch(engine, accel_buf, accel_samples,
                                         ppg_buf, ppg_samples, &features);

    printf("Epoch %2d (t=%3d–%3ds): ", e, e * EPOCH_DURATION_SEC,
           (e + 1) * EPOCH_DURATION_SEC);

    if (ret == 0) {
      if (first_valid_epoch < 0)
        first_valid_epoch = e;
      printf("OK – features computed\n");
    } else {
      printf("WARMING UP (not enough data)\n");
    }
  }

  printf("\n");

  /* ── Validate features from the last epoch ── */
  if (first_valid_epoch < 0) {
    fprintf(stderr, "ERROR: No valid features produced after %d epochs!\n",
            n_epochs);
    free(accel_buf);
    free(ppg_buf);
    sleep_engine_destroy(engine);
    return 1;
  }

  printf("First valid features at epoch %d (after %d s warm-up).\n\n",
         first_valid_epoch, first_valid_epoch * EPOCH_DURATION_SEC);

  /* Print all feature values from the last epoch */
  printf("Features from final epoch (%d):\n", n_epochs - 1);
  printf("─────────────────────────────────────────────────\n");

  const float *fvals = sleep_features_as_array(&features);
  int n_nan = 0, n_valid = 0, n_negative = 0;

  for (int i = 0; i < SLEEP_FEATURES_COUNT; i++) {
    printf("  [%2d] %-35s = ", i, SLEEP_FEATURE_NAMES[i]);
    if (isnan(fvals[i])) {
      printf("NaN\n");
      n_nan++;
    } else {
      printf("%12.6f\n", fvals[i]);
      n_valid++;
      if (fvals[i] < 0.0f)
        n_negative++;
    }
  }

  printf("\n─────────────────────────────────────────────────\n");
  printf("Summary: %d valid, %d NaN, %d negative\n", n_valid, n_nan,
         n_negative);

  /* Basic sanity checks */
  int pass = 1;

  if (n_valid == 0) {
    printf("✗ FAIL: All features are NaN!\n");
    pass = 0;
  } else {
    printf("✓ PASS: At least some features produced.\n");
  }

  /* Motion PIM should be ≥ 0 */
  if (!isnan(features.motion.fmpre_pim_90s) &&
      features.motion.fmpre_pim_90s >= 0.0f) {
    printf("✓ PASS: motion_fmpre_pim_90s ≥ 0 (%.6f)\n",
           features.motion.fmpre_pim_90s);
  } else if (!isnan(features.motion.fmpre_pim_90s)) {
    printf("✗ FAIL: motion_fmpre_pim_90s < 0 (%.6f)\n",
           features.motion.fmpre_pim_90s);
    pass = 0;
  }

  /* HR RMSSD should be > 0 if computed */
  if (!isnan(features.hr.HRV_RMSSD_600s) && features.hr.HRV_RMSSD_600s > 0.0f) {
    printf("✓ PASS: hr_HRV_RMSSD_600s > 0 (%.6f)\n",
           features.hr.HRV_RMSSD_600s);
  } else if (!isnan(features.hr.HRV_RMSSD_600s)) {
    printf("✗ FAIL: hr_HRV_RMSSD_600s ≤ 0 (%.6f)\n",
           features.hr.HRV_RMSSD_600s);
    pass = 0;
  }

  /* Resp MeanBB should be > 0 if computed */
  if (!isnan(features.resp.RRV_MeanBB_600s) &&
      features.resp.RRV_MeanBB_600s > 0.0f) {
    printf("✓ PASS: resp_RRV_MeanBB_600s > 0 (%.6f)\n",
           features.resp.RRV_MeanBB_600s);
  } else if (!isnan(features.resp.RRV_MeanBB_600s)) {
    printf("✗ FAIL: resp_RRV_MeanBB_600s ≤ 0 (%.6f)\n",
           features.resp.RRV_MeanBB_600s);
    pass = 0;
  }

  printf("\n═══════════════════════════════════════════════════\n");
  printf("  Overall: %s\n", pass ? "PASS ✓" : "FAIL ✗");
  printf("═══════════════════════════════════════════════════\n");

  /* Cleanup */
  free(accel_buf);
  free(ppg_buf);
  sleep_engine_destroy(engine);

  return pass ? 0 : 1;
}
