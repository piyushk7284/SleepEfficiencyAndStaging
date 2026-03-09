/**
 * @file sleep_dsp.h
 * @brief Digital signal processing utilities for sleep staging.
 *
 * Provides Butterworth IIR filter design & application, peak detection,
 * peak width measurement, PCHIP interpolation, MAD outlier removal,
 * radix-2 FFT, and Welch PSD estimation.
 */
#ifndef SLEEP_DSP_H
#define SLEEP_DSP_H

#include "constants.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 *  Second-Order Section (SOS / biquad) IIR filter
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Coefficients for one biquad stage:
 *   H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)
 */
typedef struct {
  float b0, b1, b2;
  float a1, a2; /* a0 is always 1 */
} SOSCoeffs;

/** State for one biquad stage (Direct-Form II Transposed). */
typedef struct {
  float w1, w2; /* delay elements */
} SOSState;

/** Complete SOS filter: up to MAX_SOS_STAGES biquad cascades. */
typedef struct {
  SOSCoeffs coeffs[MAX_SOS_STAGES];
  SOSState state[MAX_SOS_STAGES];
  int n_stages;
} SOSFilter;

/** Filter type for design functions. */
typedef enum { FILTER_LOWPASS, FILTER_HIGHPASS, FILTER_BANDPASS } FilterType;

/**
 * Design a Butterworth filter as cascaded second-order sections.
 *
 * @param filt    Output filter struct.
 * @param type    FILTER_LOWPASS, FILTER_HIGHPASS, or FILTER_BANDPASS.
 * @param order   Filter order (e.g. 2 or 4). For bandpass, this is the
 *                order *per side* (total order = 2 * order).
 * @param fc1     First cutoff frequency (Hz). For LP/HP this is the only
 *                cutoff. For BP, this is the low cutoff.
 * @param fc2     Second cutoff frequency (Hz). Only used for FILTER_BANDPASS.
 * @param fs      Sampling frequency (Hz).
 * @return        0 on success, -1 on error.
 */
int sos_design_butter(SOSFilter *filt, FilterType type, int order, float fc1,
                      float fc2, float fs);

/**
 * Reset filter state (all delay elements to zero).
 */
void sos_reset(SOSFilter *filt);

/**
 * Apply SOS filter to a block of samples (in-place, causal).
 *
 * @param filt    Filter with coefficients and state.
 * @param x       Input/output sample array.
 * @param n       Number of samples.
 */
void sos_filter(SOSFilter *filt, float *x, int n);

/**
 * Filter an array, writing to a separate output buffer (does NOT modify input).
 */
void sos_filter_copy(SOSFilter *filt, const float *in, float *out, int n);

/* ═══════════════════════════════════════════════════════════════════════════
 *  Peak detection  (simplified scipy.signal.find_peaks)
 * ═══════════════════════════════════════════════════════════════════════════
 */

/** Result of find_peaks: indices of detected peaks. */
typedef struct {
  int indices[MAX_PEAKS];
  int count;
} PeakResult;

/**
 * Find local maxima in a 1-D signal.
 *
 * @param signal        Input signal array.
 * @param n             Length of signal.
 * @param min_height    Minimum peak height (use -INFINITY to disable).
 * @param min_distance  Minimum distance between peaks in samples (0 to
 * disable).
 * @param result        Output peak indices.
 * @return              Number of peaks found.
 */
int find_peaks(const float *signal, int n, float min_height, int min_distance,
               PeakResult *result);

/* ═══════════════════════════════════════════════════════════════════════════
 *  Peak widths  (simplified scipy.signal.peak_widths)
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Compute peak widths at half-prominence.
 *
 * @param signal        Input signal.
 * @param n             Length of signal.
 * @param peak_indices  Array of peak indices.
 * @param n_peaks       Number of peaks.
 * @param widths_out    Output: width (in samples) for each peak.
 * @param rel_height    Relative height for width measurement (0.5 =
 * half-height).
 */
void peak_widths(const float *signal, int n, const int *peak_indices,
                 int n_peaks, float *widths_out, float rel_height);

/* ═══════════════════════════════════════════════════════════════════════════
 *  PCHIP interpolation
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Piecewise Cubic Hermite Interpolating Polynomial (monotone,
 * shape-preserving).
 *
 * @param x_known   Known x-coordinates (strictly increasing), length n_known.
 * @param y_known   Known y-values, length n_known.
 * @param n_known   Number of known data points (≥ 2).
 * @param x_query   Query x-coordinates, length n_query.
 * @param y_out     Output interpolated values, length n_query.
 * @param n_query   Number of query points.
 */
void pchip_interpolate(const float *x_known, const float *y_known, int n_known,
                       const float *x_query, float *y_out, int n_query);

/* ═══════════════════════════════════════════════════════════════════════════
 *  Outlier removal (MAD-based)
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Remove outliers from non-uniformly sampled (time, value) arrays using MAD.
 *
 * @param time_in       Input times.
 * @param values_in     Input values.
 * @param n_in          Number of input points.
 * @param time_out      Output clean times.
 * @param values_out    Output clean values.
 * @param threshold     MAD threshold (e.g. 3.5).
 * @return              Number of clean points.
 */
int remove_outliers_mad(const float *time_in, const float *values_in, int n_in,
                        float *time_out, float *values_out, float threshold);

/* ═══════════════════════════════════════════════════════════════════════════
 *  FFT and Welch PSD
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * In-place radix-2 FFT of a complex signal.
 *
 * @param re   Real parts, length n (must be power of 2).
 * @param im   Imaginary parts, length n.
 * @param n    Number of points (power of 2).
 * @param inv  If true, compute inverse FFT.
 */
void fft_complex(float *re, float *im, int n, bool inv);

/**
 * Welch PSD estimate of a real signal.
 *
 * @param signal    Input signal.
 * @param n         Length of signal.
 * @param fs        Sampling frequency (Hz).
 * @param nfft      FFT segment length (power of 2).
 * @param overlap   Overlap fraction (0..1).
 * @param psd_out   Output PSD array, length nfft/2+1.
 * @param freqs_out Output frequency array, length nfft/2+1.
 * @param n_out     Output: number of frequency bins (nfft/2+1).
 * @return          0 on success, -1 on error.
 */
int welch_psd(const float *signal, int n, float fs, int nfft, float overlap,
              float *psd_out, float *freqs_out, int *n_out);

/* ═══════════════════════════════════════════════════════════════════════════
 *  Utility: median, sort, percentile
 * ═══════════════════════════════════════════════════════════════════════════
 */

/**
 * Compute the median of an array (modifies array order via partial sort).
 */
float median_inplace(float *data, int n);

/**
 * Compute a percentile of an array. Uses linear interpolation.
 * @param data  Array of values (will be sorted in-place).
 * @param n     Number of values.
 * @param p     Percentile in [0, 100].
 */
float percentile_inplace(float *data, int n, float p);

/**
 * Sort a float array in ascending order (in-place).
 */
void sort_float(float *data, int n);

#ifdef __cplusplus
}
#endif

#endif /* SLEEP_DSP_H */
