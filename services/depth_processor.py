#!/usr/bin/env python3
import os, time, re, sys, json, base64
from glob import glob
import numpy as np
import cv2
import pywt
from scipy.ndimage import median_filter, gaussian_filter

def log(msg):
    sys.stderr.write(f"DEPTH_PROC: {msg}\n")
    sys.stderr.flush()

# ---------------------- Helpers: file + image I/O ---------------------- #

def list_images(folder):
    patterns = ('*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp')
    files = []
    for p in patterns:
        files.extend(glob(os.path.join(folder, p)))

    def _natkey(s):
        base = os.path.basename(s)
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', base)]

    return sorted(files, key=_natkey)


def read_gray_f32(path, downscale=1.0):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if downscale and downscale > 1.0:
        new_size = (
            int(round(img.shape[1] / downscale)),
            int(round(img.shape[0] / downscale)),
        )
        new_size = (max(new_size[0], 1), max(new_size[1], 1))
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


# ---------------------- Preprocessing & focus measures ---------------------- #

def preprocess_image(im, mode='none', lcn_ksize=15, clahe_clip=2.0, clahe_tile=8):
    if mode == 'none':
        return im

    if mode == 'clahe':
        im8 = np.clip(im, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip),
            tileGridSize=(int(clahe_tile), int(clahe_tile))
        )
        return clahe.apply(im8).astype(np.float32)

    if mode == 'lcn':
        k = max(3, int(lcn_ksize) // 2 * 2 + 1)
        mu = cv2.blur(im, (k, k))
        mu2 = cv2.blur(im * im, (k, k))
        var = np.maximum(mu2 - mu * mu, 1e-6)
        std = np.sqrt(var)
        lcn = (im - mu) / std
        lcn = lcn - np.min(lcn)
        m = np.max(lcn)
        if m > 0:
            lcn = lcn * (255.0 / m)
        return lcn.astype(np.float32)

    return im


def fm_wavelet(im):
    wavelet_family = 'db4'
    coeffs = pywt.dwt2(im, wavelet_family)
    LL, (LH, HL, HH) = coeffs
    energy_map_small = np.abs(LH) + np.abs(HL) + np.abs(HH)
    energy_map = np.repeat(np.repeat(energy_map_small, 2, axis=0), 2, axis=1)
    # Ensure it matches the original image shape exactly (in case of odd dimensions)
    if energy_map.shape != im.shape:
        energy_map = cv2.resize(energy_map, (im.shape[1], im.shape[0]))
    return energy_map


def fm_laplacian(im):
    # Modified Laplacian (ML) - Standard implementation
    # We use a 3x3 Laplacian which is more standard and robust
    im_blur = cv2.GaussianBlur(im, (3, 3), 0)
    lap = cv2.Laplacian(im_blur, cv2.CV_32F, ksize=3)
    res = np.abs(lap)
    # Smooth the focus map to reduce noise sensitivity
    # For 4K, a 7x7 blur is better
    return cv2.GaussianBlur(res, (7, 7), 0)


def fm_tenengrad(im):
    # Tenengrad focus measure using Sobel operators
    # Apply a larger blur for 4K/high-res robustness
    im_blur = cv2.GaussianBlur(im, (5, 5), 0)
    gx = cv2.Sobel(im_blur, cv2.CV_32F, 1, 0, ksize=5) # Larger ksize for robustness
    gy = cv2.Sobel(im_blur, cv2.CV_32F, 0, 1, ksize=5)
    # Tenengrad magnitude
    res = np.sqrt(gx**2 + gy**2)
    # Smooth the focus map to reduce noise sensitivity
    return cv2.GaussianBlur(res, (7, 7), 0)


def make_circular_kernel(radius):
    r = int(radius)
    if r <= 0:
        return np.ones((1, 1), np.float32)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    mask = (x * x + y * y) <= r * r
    ker = mask.astype(np.float32)
    ker /= ker.sum()
    return ker


# ---------------------- FAST Gaussian fit in depth per pixel ---------------------- #

def _inv3x3_times_vec(M00, M01, M02, M10, M11, M12, M20, M21, M22, v0, v1, v2):
    c00 = (M11 * M22 - M12 * M21)
    c01 = -(M10 * M22 - M12 * M20)
    c02 = (M10 * M21 - M11 * M20)

    c10 = -(M01 * M22 - M02 * M21)
    c11 = (M00 * M22 - M02 * M20)
    c12 = -(M00 * M21 - M01 * M20)

    c20 = (M01 * M12 - M02 * M11)
    c21 = -(M00 * M12 - M02 * M10)
    c22 = (M00 * M11 - M01 * M10)

    det = M00 * c00 + M01 * c01 + M02 * c02

    x0 = (c00 * v0 + c10 * v1 + c20 * v2) / det
    x1 = (c01 * v0 + c11 * v1 + c21 * v2) / det
    x2 = (c02 * v0 + c12 * v1 + c22 * v2) / det
    return x0, x1, x2, det


def gaussian_fit_per_pixel_fast(
    focus_stack,
    depths,
    eligibility_mask=None,
    window_size=2,
    min_points=3,
    min_frac_of_peak=0.3
):
    N, H, W = focus_stack.shape
    depths = np.asarray(depths, dtype=np.float32)

    k_max = np.argmax(focus_stack, axis=0).astype(np.int32)
    F_max = np.max(focus_stack, axis=0).astype(np.float32)

    offsets = np.arange(-int(window_size), int(window_size) + 1, dtype=np.int32)
    M = offsets.size

    idxs = k_max[None, :, :] + offsets[:, None, None]
    idxs = np.clip(idxs, 0, N - 1)

    F_win = np.take_along_axis(focus_stack, idxs, axis=0)
    d_win = depths[idxs]

    thresh = (min_frac_of_peak * F_max)[None, :, :]
    mask = (F_win >= thresh) & np.isfinite(F_win) & (F_win > 0)

    if eligibility_mask is not None:
        mask &= eligibility_mask[None, :, :]

    w = mask.astype(np.float32)
    count = w.sum(axis=0)

    y = np.log(F_win + 1e-12).astype(np.float32)

    d = d_win.astype(np.float32)
    d2 = d * d
    d3 = d2 * d
    d4 = d2 * d2

    S0 = (w).sum(axis=0)
    S1 = (w * d).sum(axis=0)
    S2 = (w * d2).sum(axis=0)
    S3 = (w * d3).sum(axis=0)
    S4 = (w * d4).sum(axis=0)

    T0 = (w * y).sum(axis=0)
    T1 = (w * d * y).sum(axis=0)
    T2 = (w * d2 * y).sum(axis=0)

    lam = np.float32(1e-6)
    M00, M01, M02 = S4 + lam, S3,       S2
    M10, M11, M12 = S3,       S2 + lam, S1
    M20, M21, M22 = S2,       S1,       S0 + lam

    a, b, c, det = _inv3x3_times_vec(
        M00, M01, M02, M10, M11, M12, M20, M21, M22,
        T2,  T1,  T0
    )

    valid = (count >= float(min_points)) & np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(det)
    valid &= (np.abs(det) > 1e-12)
    valid &= (a < 0)

    mu_map = np.full((H, W), np.nan, dtype=np.float32)
    sigma_map = np.full((H, W), np.nan, dtype=np.float32)
    fpeak_map = F_max.copy()

    mu = (-b / (2.0 * a)).astype(np.float32)
    sigma_sq = (-1.0 / (2.0 * a)).astype(np.float32)

    d_min = float(np.min(depths))
    d_max = float(np.max(depths))
    mu = np.clip(mu, d_min, d_max)

    sigma = np.sqrt(np.maximum(sigma_sq, 0.0)).astype(np.float32)

    mu_map[valid] = mu[valid]
    sigma_map[valid] = sigma[valid]

    max_log_f32 = np.log(np.finfo(np.float32).max)
    exp_arg = (c - (b * b) / (4.0 * a)).astype(np.float32)
    exp_ok = valid & np.isfinite(exp_arg) & (exp_arg <= max_log_f32)

    if np.any(exp_ok):
        F_peak = np.exp(exp_arg[exp_ok]).astype(np.float32)
        F_peak = np.where(
            np.isfinite(F_peak) & (F_peak > 0) & (F_peak <= 10.0 * F_max[exp_ok]),
            F_peak,
            F_max[exp_ok]
        )
        fpeak_map[exp_ok] = F_peak

    fb = (~valid) & np.isfinite(F_max) & (F_max > 0)
    if np.any(fb):
        mu_map[fb] = depths[k_max[fb]]

    return mu_map, sigma_map, fpeak_map


def find_last_peak_depth(fm_stack, depths, last_peak_fraction=0.15, z_smooth_sigma=1.5):
    """
    For each pixel, find the last local maximum in the focus curve that exceeds
    last_peak_fraction * per-pixel-max. Prefers later peaks over earlier ones,
    which corrects specular glints on convex surfaces that create false early peaks.
    Falls back to argmax for pixels with no qualifying peak.

    last_peak_fraction: aggressiveness — lower = more willing to pick a late weak peak.
        0.10-0.15 → convex surfaces (very aggressive)
        0.40-0.50 → craters/concave (conservative)
    """
    from scipy.ndimage import gaussian_filter1d

    N, H, W = fm_stack.shape

    # Smooth along Z to suppress single-frame noise before peak detection
    if z_smooth_sigma > 0:
        fm_smooth = gaussian_filter1d(fm_stack, sigma=z_smooth_sigma, axis=0)
    else:
        fm_smooth = fm_stack.copy()

    # Local maxima: frame i is local max if strictly greater than both neighbors
    pad = np.pad(fm_smooth, ((1, 1), (0, 0), (0, 0)), mode='edge')
    is_local_max = (fm_smooth > pad[:-2]) & (fm_smooth > pad[2:])  # (N, H, W)

    # Threshold: candidate peaks must exceed fraction of per-pixel maximum
    fmax = np.max(fm_smooth, axis=0)  # (H, W)
    threshold_mask = fm_smooth >= (last_peak_fraction * fmax[None, :, :])  # (N, H, W)

    candidate = is_local_max & threshold_mask  # (N, H, W)

    # Last candidate per pixel: flip Z axis, argmax finds first True → convert back
    candidate_flipped = candidate[::-1]  # (N, H, W)
    last_idx_flipped = np.argmax(candidate_flipped, axis=0)  # (H, W)
    last_idx = (N - 1) - last_idx_flipped  # (H, W)

    # Pixels with no qualifying peak fall back to argmax of smoothed curve
    has_candidate = np.any(candidate, axis=0)  # (H, W)
    fallback_idx = np.argmax(fm_smooth, axis=0)  # (H, W)
    k_last = np.where(has_candidate, last_idx, fallback_idx).astype(np.int32)

    return depths[k_last], k_last


def adaptive_peak_depth(fm_stack, depths, bimodal_threshold=0.3, z_smooth_sigma=1.5,
                         bimodal_spatial_radius=0,
                         bimodal_min_prominence=0.0,
                         bimodal_min_separation=0,
                         bimodal_min_dynamic_range=1.0):
    """
    Per-pixel adaptive mode: detects whether the focus curve is bimodal (specular
    glint followed by real focus peak). Bimodal pixels use last-peak selection;
    unimodal pixels use standard argmax.

    bimodal_threshold: fraction of first-peak height the second peak must reach
        to trigger last-peak mode. 0.25-0.35 is a good starting range.

    bimodal_spatial_radius: radius (px) for morphological open on the bimodality
        mask. 0 disables (pure per-pixel). 1 -> 3x3, 2 -> 5x5.

    bimodal_min_prominence: valley-depth requirement between the two peaks as a
        fraction of the second peak height. 0.0 disables. Recommended start: 0.15.
        Kills noise-driven pseudo-bimodality where the "valley" between peaks is
        shallow.

    bimodal_min_separation: minimum number of frames between the global argmax
        and the second-peak frame. 0 disables. Recommended start: 3. Kills
        adjacent-frame false bimodality from noise.

    bimodal_min_dynamic_range: required f_first / mean(fm_smooth) ratio for
        adaptive to be considered at all. 1.0 disables. Recommended start: 1.5.
        Rough / fractured regions have near-flat focus curves (low ratio) and
        physically should use argmax, not last-peak.
    """
    from scipy.ndimage import gaussian_filter1d

    N, H, W = fm_stack.shape

    if z_smooth_sigma > 0:
        fm_smooth = gaussian_filter1d(fm_stack, sigma=z_smooth_sigma, axis=0)
    else:
        fm_smooth = fm_stack.copy()

    # Global argmax and its value per pixel
    k_first = np.argmax(fm_smooth, axis=0)          # (H, W)
    f_first = np.max(fm_smooth, axis=0)              # (H, W)

    # Local maxima along Z
    pad = np.pad(fm_smooth, ((1, 1), (0, 0), (0, 0)), mode='edge')
    is_local_max = (fm_smooth > pad[:-2]) & (fm_smooth > pad[2:])  # (N, H, W)

    # Mask frames that come AFTER the global argmax
    frame_idx = np.arange(N, dtype=np.int32)[:, None, None]        # (N, 1, 1)
    after_first = frame_idx > k_first[None, :, :]                   # (N, H, W)

    # Best peak value strictly after global argmax
    f_after = np.where(is_local_max & after_first, fm_smooth, 0.0)
    f_second = np.max(f_after, axis=0)                              # (H, W)

    # Index of the best post-k_first local max per pixel. Using argmax on f_after
    # gives the Z-frame of the second peak for use by separation and prominence.
    k_second = np.argmax(f_after, axis=0).astype(np.int32)       # (H, W)

    # Focus-curve flatness: ratio of peak value to curve mean. Rough-terrain
    # pixels keep fm elevated across many Z-frames -> low ratio -> force argmax.
    fm_mean = np.mean(fm_smooth, axis=0)                         # (H, W)
    safe_mean = np.where(fm_mean > 1e-12, fm_mean, 1e-12)
    dynamic_range = f_first / safe_mean                          # (H, W)
    is_smooth_enough = dynamic_range >= float(bimodal_min_dynamic_range)

    # Base threshold test: second peak exists above fraction of first.
    base_bimodal = f_second >= (bimodal_threshold * f_first)     # (H, W)

    # Separation gate: second peak must be >= N frames away from first.
    sep_ok = (k_second - k_first) >= int(bimodal_min_separation)

    # Prominence gate: valley between the two peaks must drop at least
    # bimodal_min_prominence * f_second below f_second. Compute per pixel by
    # masking frames strictly between k_first and k_second and taking the min.
    if float(bimodal_min_prominence) > 0.0:
        frame_idx_b = np.arange(N, dtype=np.int32)[:, None, None]
        between = (frame_idx_b > k_first[None, :, :]) & (frame_idx_b < k_second[None, :, :])
        big = np.finfo(np.float32).max
        valley_stack = np.where(between, fm_smooth, big)
        valley = np.min(valley_stack, axis=0)
        # If no frames strictly between (adjacent peaks), treat as no prominence.
        no_between = np.sum(between, axis=0) == 0
        # Cast to float64 to avoid float32 overflow when valley == finfo.max.
        f2 = f_second.astype(np.float64)
        v = valley.astype(np.float64)
        safe_f2 = np.where(f2 > 1e-12, f2, 1e-12)
        prominence = (f2 - v) / safe_f2
        prom_ok = (~no_between) & (prominence >= float(bimodal_min_prominence))
    else:
        prom_ok = np.ones_like(base_bimodal, dtype=bool)

    # Combine: all gates must pass, AND pixel must be smooth enough (not rough).
    is_bimodal = base_bimodal & sep_ok & prom_ok & is_smooth_enough

    total_px = H * W
    n_base = int(np.sum(base_bimodal))
    n_after_flatness = int(np.sum(base_bimodal & is_smooth_enough))
    n_after_sep = int(np.sum(base_bimodal & is_smooth_enough & sep_ok))
    n_after_prom = int(np.sum(is_bimodal))  # after all gates, before spatial open
    log(f"Adaptive gates: base={n_base}, after_flatness={n_after_flatness}, "
        f"after_separation={n_after_sep}, after_prominence={n_after_prom} "
        f"(of {total_px} total)")

    # Optional morphological open to remove isolated bimodal pixels (salt-pepper noise)
    if int(bimodal_spatial_radius) > 0:
        r = int(bimodal_spatial_radius)
        k_size = 2 * r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        bm_u8 = is_bimodal.astype(np.uint8)
        bm_opened = cv2.morphologyEx(bm_u8, cv2.MORPH_OPEN, kernel)
        is_bimodal = bm_opened.astype(bool)
        log(f"Adaptive: spatial open r={r} -> {np.sum(is_bimodal)} bimodal pixels remain")

    # For bimodal pixels: find last local max above threshold (same as find_last_peak_depth)
    threshold_mask = fm_smooth >= (bimodal_threshold * f_first[None, :, :])
    all_candidates = is_local_max & threshold_mask                  # (N, H, W)
    cand_flipped = all_candidates[::-1]
    last_idx_flipped = np.argmax(cand_flipped, axis=0)
    k_last = ((N - 1) - last_idx_flipped).astype(np.int32)
    has_candidate = np.any(all_candidates, axis=0)
    k_last = np.where(has_candidate, k_last, k_first).astype(np.int32)

    # Combine: bimodal → last peak, unimodal → global argmax
    k_result = np.where(is_bimodal, k_last, k_first).astype(np.int32)

    return depths[k_result], k_result


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------- Main topography computation ---------------------- #

def compute_topomap_with_datum(
    image_files,
    z_step_mm,
    method='laplacian',
    downscale=1.0,
    median_size=3,
    gauss_sigma=0.0,
    preprocess='none',
    lcn_ksize=15,
    clahe_clip=2.0,
    clahe_tile=8,
    z_smooth=0.0,
    first_hit_fraction=0.8,
    support_radius_px=5,
    support_fraction=0.8,
    min_global_fraction=0.2,
    high_is_earliest=False,
    depths=None,
    last_peak_fraction=0.0,
    bimodal_threshold=0.3,
    bimodal_spatial_radius=0,
    bimodal_min_prominence=0.0,
    bimodal_min_separation=0,
    bimodal_min_dynamic_range=1.0,
    z_smooth_sigma=1.5,
):
    if not image_files:
        raise ValueError("No images found in the folder.")

    first = read_gray_f32(image_files[0], downscale=downscale)
    h, w = first.shape
    n = len(image_files)

    if depths is None:
        depths = np.arange(n, dtype=np.float32) * float(z_step_mm)
    else:
        depths = np.asarray(depths, dtype=np.float32)
        if depths.size < n:
            raise ValueError("Depth array has fewer entries than images.")
        depths = depths[:n]

    fm_stack = np.zeros((n, h, w), dtype=np.float32)
    
    if method == 'wavelet' or method == 'wav1':
        fm_func = fm_wavelet
    elif method in ('tenengrad', 'tenengrad_last_peak', 'tenengrad_adaptive'):
        fm_func = fm_tenengrad
    else:
        fm_func = fm_laplacian

    for i, path in enumerate(image_files):
        im = read_gray_f32(path, downscale=downscale)
        im = preprocess_image(
            im,
            mode=preprocess,
            lcn_ksize=lcn_ksize,
            clahe_clip=clahe_clip,
            clahe_tile=clahe_tile
        )
        fm = fm_func(im)
        if median_size and median_size > 1:
            fm = median_filter(fm, size=median_size)
        if gauss_sigma and gauss_sigma > 0:
            fm = gaussian_filter(fm, sigma=gauss_sigma)
        fm_stack[i] = fm

    if z_smooth and z_smooth > 0.0:
        fm_stack = gaussian_filter(fm_stack, sigma=(z_smooth, 0.0, 0.0))

    fmax = np.max(fm_stack, axis=0)
    k_max = np.argmax(fm_stack, axis=0)

    log(f"Focus Map Stats: Min={np.min(fmax):.4f}, Max={np.max(fmax):.4f}, Mean={np.mean(fmax):.4f}, Median={np.median(fmax):.4f}")

    d_min = float(np.min(depths))
    d_max = float(np.max(depths))

    # ---- Last-peak mode (specular-glint correction for convex surfaces) ----
    use_last_peak = (method == 'tenengrad_last_peak') and (float(last_peak_fraction) > 0.0)
    if use_last_peak:
        log(f"Last-peak mode: fraction={last_peak_fraction:.3f}")
        mu_raw, k_last = find_last_peak_depth(
            fm_stack, depths,
            last_peak_fraction=float(last_peak_fraction),
            z_smooth_sigma=float(z_smooth_sigma),
        )
        height = (d_max - mu_raw) if high_is_earliest else (mu_raw - d_min)
        mu_map = mu_raw
        fpeak_map = fmax
        return height.astype(np.float32), mu_map, fpeak_map, fmax, k_last

    # ---- Adaptive mode (per-pixel bimodality detection) ----
    if method == 'tenengrad_adaptive':
        log(f"Adaptive mode: bimodal_threshold={bimodal_threshold:.3f}, "
            f"spatial_radius={bimodal_spatial_radius}, "
            f"z_smooth_sigma={z_smooth_sigma:.2f}, "
            f"min_prominence={bimodal_min_prominence:.3f}, "
            f"min_separation={bimodal_min_separation}, "
            f"min_dynamic_range={bimodal_min_dynamic_range:.2f}")
        mu_raw, k_result = adaptive_peak_depth(
            fm_stack, depths,
            bimodal_threshold=float(bimodal_threshold),
            z_smooth_sigma=float(z_smooth_sigma),
            bimodal_spatial_radius=int(bimodal_spatial_radius),
            bimodal_min_prominence=float(bimodal_min_prominence),
            bimodal_min_separation=int(bimodal_min_separation),
            bimodal_min_dynamic_range=float(bimodal_min_dynamic_range),
        )
        height = (d_max - mu_raw) if high_is_earliest else (mu_raw - d_min)
        mu_map = mu_raw
        fpeak_map = fmax
        return height.astype(np.float32), mu_map, fpeak_map, fmax, k_result

    # ---- Standard Gaussian-fit mode ----
    # Relaxed eligibility: use a lower percentile for the threshold
    global_thresh_base = float(np.percentile(fmax, 2))
    global_median = float(np.median(fmax))
    eligibility_thresh = max(global_median * float(min_global_fraction), global_thresh_base, 1e-12)
    log(f"Eligibility Threshold: {eligibility_thresh:.6f}")

    base_eligible = (fmax >= eligibility_thresh)
    log(f"Base Eligible Pixels: {np.sum(base_eligible)} / {h*w}")

    ker = make_circular_kernel(int(round(support_radius_px)))
    support = cv2.filter2D(
        base_eligible.astype(np.float32),
        -1,
        ker,
        borderType=cv2.BORDER_REPLICATE
    )
    eligible = base_eligible & (support >= float(support_fraction * 0.2))
    log(f"Final Eligible Pixels: {np.sum(eligible)} / {h*w}")

    mu_map, sigma_map, fpeak_map = gaussian_fit_per_pixel_fast(
        fm_stack,
        depths,
        eligibility_mask=eligible,
        window_size=2,
        min_points=3,
        min_frac_of_peak=float(first_hit_fraction)
    )

    height = np.full((h, w), np.nan, dtype=np.float32)
    valid = np.isfinite(mu_map)
    if np.any(valid):
        if high_is_earliest:
            height[valid] = d_max - mu_map[valid]
        else:
            height[valid] = mu_map[valid] - d_min

    return height, mu_map, fpeak_map, fmax, k_max


# ---------------------- CLI Interface ---------------------- #

def main():
    try:
        if len(sys.argv) < 2:
            print(json.dumps({"error": "Usage: python3 depth_processor.py <input_json_path>"}))
            sys.exit(1)

        json_path = sys.argv[1]
        with open(json_path, 'r') as f:
            config = json.load(f)

        image_folder = config['image_folder']
        z_step_mm = config.get('z_step_mm', 0.1)
        method = config.get('method', 'laplacian')
        downscale = config.get('downscale', 1.0)
        depths = config.get('depths', None)
        pixel_resolution_um = config.get('pixel_resolution_um', 1.0)
        
        # Advanced params
        preprocess = config.get('preprocess', 'clahe')
        first_hit_fraction = config.get('first_hit_fraction', 0.8)
        support_radius_px = config.get('support_radius_px', 1)
        support_fraction = config.get('support_fraction', 0.8)
        min_global_fraction = config.get('min_global_fraction', 0.2)
        high_is_earliest = config.get('high_is_earliest', False)
        last_peak_fraction = config.get('last_peak_fraction', 0.0)
        bimodal_threshold = config.get('bimodal_threshold', 0.3)
        bimodal_spatial_radius = config.get('bimodal_spatial_radius', 0)
        bimodal_min_prominence = config.get('bimodal_min_prominence', 0.0)
        bimodal_min_separation = config.get('bimodal_min_separation', 0)
        bimodal_min_dynamic_range = config.get('bimodal_min_dynamic_range', 1.0)
        z_smooth_sigma = config.get('z_smooth_sigma', 1.5)

        image_files = list_images(image_folder)
        log(f"Found {len(image_files)} images in {image_folder}")

        log(f"Computing topography using {method} (last_peak_fraction={last_peak_fraction}, bimodal_threshold={bimodal_threshold})...")
        height, mu, fpeak, fmax, k_max = compute_topomap_with_datum(
            image_files,
            z_step_mm=z_step_mm,
            method=method,
            downscale=downscale,
            depths=depths,
            preprocess=preprocess,
            first_hit_fraction=first_hit_fraction,
            support_radius_px=support_radius_px,
            support_fraction=support_fraction,
            min_global_fraction=min_global_fraction,
            high_is_earliest=high_is_earliest,
            last_peak_fraction=last_peak_fraction,
            bimodal_threshold=bimodal_threshold,
            bimodal_spatial_radius=bimodal_spatial_radius,
            bimodal_min_prominence=bimodal_min_prominence,
            bimodal_min_separation=bimodal_min_separation,
            bimodal_min_dynamic_range=bimodal_min_dynamic_range,
            z_smooth_sigma=z_smooth_sigma,
        )
        log("Topography computation complete.")

        # Convert height map to heatmap image with colorbar and scale bar
        valid = np.isfinite(height)
        if not np.any(valid):
            log("WARNING: No valid depth points found. Falling back to raw max-focus indices.")
            # Fallback: just use the raw max indices if Gaussian fit failed everywhere
            height = k_max.astype(np.float32) * float(z_step_mm)
            valid = np.ones_like(height, dtype=bool)

        vmin = float(np.nanmin(height))
        vmax = float(np.nanmax(height))
        
        if vmin == vmax:
            vmax = vmin + 0.001
        
        log(f"Generating bare heatmap tile (vmin={vmin:.3f}, vmax={vmax:.3f})...")
        # Save a decoration-free heatmap: pure turbo colormap pixels, no axes/colorbar/labels.
        # Tiles must be clean so they can be mosaic-stitched; decorations are added by the
        # JS frontend only on the final stitched image.
        try:
            cmap_func = plt.get_cmap('turbo')
            normalized = np.clip((height - vmin) / (vmax - vmin), 0, 1)
            nan_mask = ~np.isfinite(height)
            normalized[nan_mask] = 0.0
            rgba = (cmap_func(normalized) * 255).astype(np.uint8)
            rgb = rgba[:, :, :3]
            output_image_path = os.path.join(image_folder, 'heatmap.jpg')
            Image.fromarray(rgb).save(output_image_path, quality=95)
            log("Bare heatmap tile saved.")
        except Exception as e:
            log(f"ERROR during heatmap generation: {str(e)}")
            try:
                blank = Image.new('RGB', (800, 600), color=(73, 109, 137))
                blank.save(os.path.join(image_folder, "heatmap.jpg"))
            except:
                pass
        
        # Prepare result JSON
        result = {
            'width': height.shape[1],
            'height': height.shape[0],
            'depthValues': height.flatten().tolist(),
            'minZ': vmin,
            'maxZ': vmax
        }
        
        # Use a clear marker for the JSON output
        print("---JSON_START---")
        print(json.dumps(result))
        print("---JSON_END---")
        sys.stdout.flush()
    except Exception as e:
        log(f"FATAL ERROR: {str(e)}")
        import traceback
        log(traceback.format_exc())
        print(json.dumps({"error": str(e)}))
        sys.exit(1)

if __name__ == "__main__":
    main()
