/**
 * @file constants.h
 * @brief Configurable constants for the sleep staging feature extraction library.
 *
 * Adjust these values to match your edge-device hardware configuration.
 */
#ifndef SLEEP_CONSTANTS_H
#define SLEEP_CONSTANTS_H

/* ── Sampling rates ─────────────────────────────────────────────────────── */
/** Accelerometer sampling rate in Hz. */
#define ACCEL_SAMPLING_RATE     25

/** PPG (photoplethysmography) sampling rate in Hz. */
#define PPG_SAMPLING_RATE       64

/* ── Epoch configuration ────────────────────────────────────────────────── */
/** Duration of one annotation / prediction epoch in seconds. */
#define EPOCH_DURATION_SEC      30

/** Number of accel samples per epoch = ACCEL_SAMPLING_RATE * EPOCH_DURATION_SEC */
#define ACCEL_EPOCH_SAMPLES     (ACCEL_SAMPLING_RATE * EPOCH_DURATION_SEC)

/** Number of PPG samples per epoch = PPG_SAMPLING_RATE * EPOCH_DURATION_SEC */
#define PPG_EPOCH_SAMPLES       (PPG_SAMPLING_RATE * EPOCH_DURATION_SEC)

/** Delay (in epochs) before we can produce features.
 *  With a max window of 600 s = 20 epochs, centred → need 10 epochs ahead.
 *  We output features for the epoch that was 10 epochs ago. */
#define FEATURE_DELAY_EPOCHS    10

/* ── Cache sizes ────────────────────────────────────────────────────────── */
/** Motion cache: max number of 30-s windows to keep. 25 covers 750 s. */
#define CACHE_MOTION_MAX_WINDOWS  25

/** Max number of PPG peaks to store in the HR circular buffer. */
#define CACHE_HR_MAX_PEAKS        8192

/** Max number of PPG peaks to store in the respiratory circular buffer. */
#define CACHE_RESP_MAX_PEAKS      8192

/* ── Motion feature parameters ──────────────────────────────────────────── */
/** Gravity removal: Butterworth HP cutoff (Hz). */
#define MOTION_GRAVITY_CUTOFF   0.05f

/** Gravity removal: Butterworth filter order. */
#define MOTION_GRAVITY_ORDER    2

/** Activity count threshold (g). */
#define MOTION_THRESHOLD        0.1f

/* ── Heart rate parameters ──────────────────────────────────────────────── */
/** PPG clean (Elgendi): bandpass low cutoff (Hz). */
#define PPG_CLEAN_LOW_HZ        0.5f

/** PPG clean (Elgendi): bandpass high cutoff (Hz). */
#define PPG_CLEAN_HIGH_HZ       8.0f

/** PPG clean: Butterworth filter order. */
#define PPG_CLEAN_ORDER         2

/* ── Respiratory parameters ─────────────────────────────────────────────── */
/** Respiratory pre-processing: highpass cutoff (Hz). */
#define RESP_HP_FREQ            0.067f

/** Respiratory pre-processing: lowpass cutoff (Hz). */
#define RESP_LP_FREQ            35.0f

/** Respiratory band-pass: low cutoff (Hz). */
#define RESP_BP_LOW             0.067f

/** Respiratory band-pass: high cutoff (Hz). */
#define RESP_BP_HIGH            1.0f

/** Respiratory target resampling frequency (Hz). */
#define RESP_TARGET_FREQ        12.0f

/** MAD outlier threshold for peak width cleaning. */
#define RESP_OUTLIER_THRESHOLD  3.5f

/* ── FFT / Welch configuration ──────────────────────────────────────────── */
/** FFT segment length for Welch PSD (must be power of 2). */
#define WELCH_NFFT              256

/** Welch overlap fraction (0.5 = 50%). */
#define WELCH_OVERLAP           0.5f

/* ── Peak detection defaults ────────────────────────────────────────────── */
/** Minimum distance between peaks (samples) for PPG peak detection.
 *  At 64 Hz, 0.4 s ≈ 26 samples (max ~150 bpm). */
#define PPG_PEAK_MIN_DISTANCE   ((int)(PPG_SAMPLING_RATE * 0.4f))

/* ── DSP buffer sizes ───────────────────────────────────────────────────── */
/** Max number of SOS (second-order-section) stages we support. */
#define MAX_SOS_STAGES          8

/** Max samples we can process in one DSP call. */
#define DSP_MAX_SAMPLES         4096

/** Max peaks find_peaks can return in one call. */
#define MAX_PEAKS               2048

#endif /* SLEEP_CONSTANTS_H */
