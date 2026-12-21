import math

import torch
import torch.nn.functional as F


# The legacy ``flywheel`` descriptor is part of the existing paper protocol.
# Source-only diagnostics may opt into the versioned descriptor below without
# changing the condition or reconstruction-residual interfaces.
FLYWHEEL_SOURCE_DESCRIPTOR_V2_1 = "flywheel_source_v2_1"
FLYWHEEL_SOURCE_DESCRIPTOR_V2_1_FULL = "flywheel_source_v2_1_full"
# Keep the symbolic names import-compatible for callers that used the
# previous experimental constant.  Their value is deliberately the new
# version so a new cache cannot be mistaken for the old descriptor.
FLYWHEEL_SOURCE_DESCRIPTOR_V2 = FLYWHEEL_SOURCE_DESCRIPTOR_V2_1
FLYWHEEL_SOURCE_DESCRIPTOR_V2_FULL = FLYWHEEL_SOURCE_DESCRIPTOR_V2_1_FULL
FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT = 144
FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT = 1.0


def _unwrap_generator(generator):
    return generator.module if hasattr(generator, "module") else generator


def _safe_channel_corr(x):
    if x.ndim != 3 or x.shape[2] <= 1:
        return x.new_zeros((x.shape[0], 1))
    x_centered = x - x.mean(dim=1, keepdim=True)
    x_norm = F.normalize(x_centered.transpose(1, 2), p=2, dim=2)
    corr = torch.matmul(x_norm, x_norm.transpose(1, 2))
    eye = torch.eye(corr.shape[1], device=corr.device, dtype=torch.bool).unsqueeze(0)
    offdiag = corr.masked_select(~eye)
    if offdiag.numel() == 0:
        return x.new_zeros((x.shape[0], 1))
    return offdiag.view(x.shape[0], -1).mean(dim=1, keepdim=True)


def _band_ratio(power, freqs, low, high):
    mask = (freqs >= low) & (freqs < high)
    if not bool(mask.any()):
        return power.new_zeros((power.shape[0], power.shape[2]))
    band_power = power[:, mask, :].sum(dim=1)
    total_power = power.sum(dim=1).clamp_min(1e-8)
    return band_power / total_power


def _rolloff_frequency(power, freqs, ratio):
    cumsum = power.cumsum(dim=1)
    threshold = power.sum(dim=1, keepdim=True) * float(ratio)
    mask = cumsum >= threshold
    idx = mask.to(torch.int64).argmax(dim=1)
    return freqs[idx]


def _safe_log_mean(x, dim):
    return torch.exp(torch.log(x.clamp_min(1e-12)).mean(dim=dim))


def _analytic_envelope(x):
    length = x.shape[1]
    if length <= 1:
        return x.abs()
    fft = torch.fft.fft(x, dim=1)
    scale = x.new_zeros(length)
    scale[0] = 1.0
    if length % 2 == 0:
        scale[length // 2] = 1.0
        scale[1:length // 2] = 2.0
    else:
        scale[1:(length + 1) // 2] = 2.0
    analytic = torch.fft.ifft(fft * scale.view(1, -1, 1), dim=1)
    return torch.abs(analytic)


def _signal_feature_summary(x):
    x = x.to(torch.float32)
    x_centered = x - x.mean(dim=1, keepdim=True)
    abs_x = x.abs()
    mean_abs = x.abs().mean(dim=1)
    rms = torch.sqrt(torch.mean(x.pow(2), dim=1) + 1e-8)
    std = x.std(dim=1, unbiased=False).clamp_min(1e-8)
    normalized = x_centered / std.unsqueeze(1)
    skewness = torch.mean(normalized.pow(3), dim=1)
    kurtosis = torch.mean((x_centered / std.unsqueeze(1)).pow(4), dim=1)
    peak_abs = abs_x.amax(dim=1)
    peak_to_peak = x.amax(dim=1) - x.amin(dim=1)
    crest_factor = peak_abs / rms.clamp_min(1e-8)
    impulse_factor = peak_abs / mean_abs.clamp_min(1e-8)
    shape_factor = rms / mean_abs.clamp_min(1e-8)
    sqrt_abs_mean = torch.sqrt(abs_x.clamp_min(1e-12)).mean(dim=1)
    clearance_factor = peak_abs / sqrt_abs_mean.pow(2).clamp_min(1e-8)
    sign = torch.sign(x_centered)
    zero_cross = (sign[:, 1:, :] * sign[:, :-1, :] < 0).to(torch.float32).mean(dim=1)
    grad = torch.diff(x, n=1, dim=1).abs().mean(dim=1)
    lap = torch.diff(x, n=2, dim=1).abs().mean(dim=1)

    fft_amp = torch.abs(torch.fft.rfft(x, dim=1))
    power = fft_amp.pow(2).clamp_min(1e-12)
    probs = power / power.sum(dim=1, keepdim=True).clamp_min(1e-8)
    entropy_norm = max(math.log(max(power.shape[1], 2)), 1e-6)
    spectral_entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1) / entropy_norm

    freqs = torch.linspace(
        0.0,
        1.0,
        steps=power.shape[1],
        device=x.device,
        dtype=x.dtype,
    )
    centroid = (probs * freqs.view(1, -1, 1)).sum(dim=1)
    dominant_ratio = power.max(dim=1).values / power.sum(dim=1).clamp_min(1e-8)
    spectral_flatness = _safe_log_mean(power, dim=1) / power.mean(dim=1).clamp_min(1e-8)
    centered_freq = freqs.view(1, -1, 1) - centroid.unsqueeze(1)
    spectral_var = (probs * centered_freq.pow(2)).sum(dim=1).clamp_min(1e-8)
    spectral_kurtosis = (probs * centered_freq.pow(4)).sum(dim=1) / spectral_var.pow(2)
    rolloff_85 = _rolloff_frequency(power, freqs, 0.85)
    rolloff_95 = _rolloff_frequency(power, freqs, 0.95)
    band_low = _band_ratio(power, freqs, 0.0, 0.15)
    band_mid = _band_ratio(power, freqs, 0.15, 0.35)
    band_high = _band_ratio(power, freqs, 0.35, 1.01)

    envelope = _analytic_envelope(x_centered)
    envelope_centered = envelope - envelope.mean(dim=1, keepdim=True)
    envelope_mean = envelope.mean(dim=1)
    envelope_rms = torch.sqrt(torch.mean(envelope.pow(2), dim=1) + 1e-8)
    envelope_std = envelope.std(dim=1, unbiased=False).clamp_min(1e-8)
    envelope_kurtosis = torch.mean((envelope_centered / envelope_std.unsqueeze(1)).pow(4), dim=1)
    envelope_fft = torch.abs(torch.fft.rfft(envelope_centered, dim=1))
    envelope_power = envelope_fft.pow(2).clamp_min(1e-12)
    envelope_probs = envelope_power / envelope_power.sum(dim=1, keepdim=True).clamp_min(1e-8)
    envelope_entropy = -(envelope_probs * torch.log(envelope_probs.clamp_min(1e-8))).sum(dim=1) / entropy_norm
    envelope_dominant_ratio = envelope_power.max(dim=1).values / envelope_power.sum(dim=1).clamp_min(1e-8)
    envelope_band_low = _band_ratio(envelope_power, freqs, 0.0, 0.15)
    envelope_band_mid = _band_ratio(envelope_power, freqs, 0.15, 0.35)
    envelope_band_high = _band_ratio(envelope_power, freqs, 0.35, 1.01)

    per_channel = torch.stack(
        [
            mean_abs,
            rms,
            std,
            skewness,
            kurtosis,
            peak_abs,
            peak_to_peak,
            crest_factor,
            impulse_factor,
            shape_factor,
            clearance_factor,
            zero_cross,
            grad,
            lap,
            spectral_entropy,
            centroid,
            dominant_ratio,
            spectral_flatness,
            spectral_kurtosis,
            rolloff_85,
            rolloff_95,
            band_low,
            band_mid,
            band_high,
            envelope_mean,
            envelope_rms,
            envelope_std,
            envelope_kurtosis,
            envelope_entropy,
            envelope_dominant_ratio,
            envelope_band_low,
            envelope_band_mid,
            envelope_band_high,
        ],
        dim=2,
    )
    mean_summary = per_channel.mean(dim=1)
    spread_summary = per_channel.std(dim=1, unbiased=False)
    corr = _safe_channel_corr(x)
    return torch.cat([mean_summary, spread_summary, corr], dim=1)


def encode_vibration_hypothesis(x):
    """Return the fixed 11-D source-hypothesis descriptor used by DSTEG."""
    with torch.no_grad():
        x = x.to(torch.float32)
        centered = x - x.mean(dim=1, keepdim=True)
        std = centered.std(dim=1, unbiased=False).clamp_min(1e-8)
        normalized = centered / std.unsqueeze(1)
        rms = torch.sqrt(x.pow(2).mean(dim=1) + 1e-8)
        skewness = normalized.pow(3).mean(dim=1)
        kurtosis = normalized.pow(4).mean(dim=1)
        crest_factor = x.abs().amax(dim=1) / rms.clamp_min(1e-8)

        power = torch.fft.rfft(centered, dim=1).abs().pow(2).clamp_min(1e-12)
        frequencies = torch.linspace(
            0.0,
            1.0,
            steps=power.shape[1],
            device=x.device,
            dtype=x.dtype,
        )
        power_sum = power.sum(dim=1).clamp_min(1e-8)
        spectral_centroid = (
            power * frequencies.view(1, -1, 1)
        ).sum(dim=1) / power_sum
        dominant_frequency = frequencies[
            power.argmax(dim=1)
        ]
        band_edges = (0.0, 0.25, 0.50, 0.75, 1.01)
        band_ratios = [
            _band_ratio(power, frequencies, band_edges[idx], band_edges[idx + 1])
            for idx in range(4)
        ]

        per_channel = torch.stack(
            [
                rms,
                std,
                skewness,
                kurtosis,
                crest_factor,
                spectral_centroid,
                dominant_frequency,
                *band_ratios,
            ],
            dim=2,
        )
        return per_channel.mean(dim=1)


def _masked_mean(values, mask):
    mask = mask.to(values.dtype)
    count = mask.sum(dim=1)
    result = (values * mask).sum(dim=1) / count.clamp_min(1.0)
    return torch.where(count > 0, result, torch.zeros_like(result))


def _masked_quantile(values, mask, fraction):
    """Return a per-row quantile using observed cells only.

    Padding an unobserved cell with a sentinel, zero, or the row mean changes
    the order statistics whenever coverage is below 100%.  The descriptor is
    computed on small windows, so selecting the observed values row by row is
    both clearer and safer than attempting to emulate a masked quantile with
    padding.
    """
    observed_mask = mask.to(dtype=torch.bool)
    quantiles = []
    for row, row_mask in zip(values, observed_mask):
        observed = row[row_mask]
        if observed.numel() == 0:
            quantiles.append(row.new_zeros(()))
        else:
            quantiles.append(torch.quantile(observed, fraction))
    if not quantiles:
        return values.new_zeros((0,))
    return torch.stack(quantiles)


def _masked_mad(values, mask):
    observed_mask = mask.to(dtype=torch.bool)
    count = observed_mask.sum(dim=1)
    center = _masked_quantile(values, observed_mask, 0.5).unsqueeze(1)
    deviations = torch.abs(values - center)
    mad = _masked_quantile(deviations, observed_mask, 0.5)
    return torch.where(count > 0, 1.4826 * mad, torch.zeros_like(mad))


def _masked_quantile_range(values, mask):
    observed_mask = mask.to(dtype=torch.bool)
    low = _masked_quantile(values, observed_mask, 0.05)
    high = _masked_quantile(values, observed_mask, 0.95)
    count = observed_mask.sum(dim=1)
    return torch.where(count > 0, high - low, torch.zeros_like(high))


def _masked_temporal_slope(values, mask):
    mask = mask.to(values.dtype)
    time = torch.arange(values.shape[1], device=values.device, dtype=values.dtype).view(1, -1)
    count = mask.sum(dim=1)
    t_mean = (time * mask).sum(dim=1) / count.clamp_min(1.0)
    v_mean = (values * mask).sum(dim=1) / count.clamp_min(1.0)
    centered_time = time - t_mean.unsqueeze(1)
    centered_values = values - v_mean.unsqueeze(1)
    numerator = (centered_time * centered_values * mask).sum(dim=1)
    denominator = (centered_time.pow(2) * mask).sum(dim=1).clamp_min(1.0)
    slope = numerator / denominator
    return torch.where(count > 1, slope, torch.zeros_like(slope))


def _flywheel_descriptor(physical, mask, residual):
    physical = physical.to(torch.float32)
    mask = mask.to(torch.float32).clamp(0.0, 1.0)
    residual = residual.to(torch.float32)
    torque, temperature, current, speed = [physical[..., index] for index in range(4)]
    torque_mask, temp_mask, current_mask, speed_mask = [mask[..., index] for index in range(4)]
    torque_mean = _masked_mean(torque, torque_mask)
    torque_mad = _masked_mad(torque, torque_mask)
    torque_range = _masked_quantile_range(torque, torque_mask)
    torque_slope = _masked_temporal_slope(torque, torque_mask)
    temperature_slope = _masked_temporal_slope(temperature, temp_mask)
    current_mad = _masked_mad(current, current_mask)
    speed_slope = _masked_temporal_slope(speed, speed_mask)
    speed_range = _masked_quantile_range(speed, speed_mask)
    both = torque_mask * speed_mask
    residual_value = residual if residual.ndim == 2 else residual[..., 0]
    residual_magnitude = _masked_mean(torch.abs(residual_value), both)

    centered_torque = torque - torque_mean.unsqueeze(1)
    pair_mask = torque_mask[:, 1:] * torque_mask[:, :-1]
    sign_changes = (centered_torque[:, 1:] * centered_torque[:, :-1] < 0).to(torch.float32)
    reversal_count = pair_mask.sum(dim=1)
    reversal_rate = (sign_changes * pair_mask).sum(dim=1) / reversal_count.clamp_min(1.0)
    reversal_rate = torch.where(reversal_count > 0, reversal_rate, torch.zeros_like(reversal_rate))
    coverage = mask.mean(dim=(1, 2))
    return torch.stack(
        [
            torque_mean,
            torque_mad,
            torque_range,
            torque_slope,
            temperature_slope,
            current_mad,
            speed_slope,
            speed_range,
            residual_magnitude,
            reversal_rate,
            coverage,
        ],
        dim=1,
    )


def _masked_max(values, mask):
    """Return a per-row maximum using observed cells only."""
    observed_mask = mask.to(dtype=torch.bool)
    count = observed_mask.sum(dim=1)
    masked_values = torch.where(
        observed_mask,
        values,
        torch.full_like(values, -torch.inf),
    )
    result = masked_values.amax(dim=1)
    return torch.where(count > 0, result, torch.zeros_like(result))


def _flywheel_extrema_summary(x, recent_steps=None, threshold=None):
    """Summarize the retained 5-minute torque extrema for one interval.

    The generator stores the measured torque median/max/min in channels
    0/9/10.  Every statistic here uses the torque observation mask as its
    denominator.  The two frequency features are proportions, rather than
    counts, so they remain comparable when coverage changes.
    """
    x = x.to(torch.float32)
    if x.ndim != 3 or x.shape[-1] < 11:
        raise ValueError(
            f"FLYWHEEL extrema summary expects [B,T,>=11], got {tuple(x.shape)}"
        )
    threshold = (
        FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT
        if threshold is None
        else float(threshold)
    )
    if threshold < 0.0:
        raise ValueError("FLYWHEEL extrema threshold must be non-negative")
    median = x[..., 0]
    maximum = x[..., 9]
    minimum = x[..., 10]
    observed = x[..., 4].to(torch.float32).clamp(0.0, 1.0)

    max_median = torch.abs(maximum - median)
    max_min = torch.abs(maximum - minimum)
    return torch.stack(
        [
            _masked_mean(max_median, observed),
            _masked_mean(
                (max_median > threshold).to(torch.float32),
                observed,
            ),
            _masked_max(max_median, observed),
            _masked_mean(max_min, observed),
            _masked_mean(
                (max_min > threshold).to(torch.float32),
                observed,
            ),
        ],
        dim=1,
    )


def encode_flywheel_source_v2_1(
    x,
    recent_steps=FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT,
    extrema_threshold=FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT,
    include_recent=True,
):
    """Return the versioned source-only FLYWHEEL descriptor.

    The full interval contributes the legacy 11-D mask-aware summary plus
    five extrema features (16-D).  By default the same 16-D block is also
    computed on the final ``recent_steps`` grid cells and concatenated,
    yielding 32-D.  The recent interval is fixed by configuration, never by
    the latent health state or an observed label.
    """
    with torch.no_grad():
        x = x.to(torch.float32)
        if x.ndim != 3 or x.shape[-1] < 12:
            raise ValueError(
                f"FLYWHEEL source descriptor expects [B,T,12], got {tuple(x.shape)}"
            )
        recent_steps = int(recent_steps)
        if recent_steps <= 0:
            raise ValueError("FLYWHEEL recent_steps must be positive")
        recent_steps = min(recent_steps, int(x.shape[1]))

        def encode_interval(interval):
            base = _flywheel_descriptor(
                interval[..., :4],
                interval[..., 4:8],
                interval[..., 11],
            )
            extrema = _flywheel_extrema_summary(
                interval,
                threshold=extrema_threshold,
            )
            return torch.cat([base, extrema], dim=1)

        full = encode_interval(x)
        if not include_recent:
            return full
        recent = encode_interval(x[:, -recent_steps:, :])
        return torch.cat([full, recent], dim=1)


def encode_flywheel_source_v2(*args, **kwargs):
    """Compatibility wrapper for the corrected ``flywheel_source_v2_1``."""
    return encode_flywheel_source_v2_1(*args, **kwargs)


def encode_flywheel_hypothesis(x):
    """Return the fixed 11-D mask-aware flywheel descriptor."""
    with torch.no_grad():
        x = x.to(torch.float32)
        if x.ndim != 3 or x.shape[-1] < 12:
            raise ValueError(f"FLYWHEEL descriptor expects [B,T,12], got {tuple(x.shape)}")
        return _flywheel_descriptor(x[..., :4], x[..., 4:8], x[..., 11])


def encode_flywheel_condition(x):
    """Encode physical condition plus age/extrema/residual context."""
    with torch.no_grad():
        x = x.to(torch.float32)
        base = encode_flywheel_hypothesis(x)
        mask = x[..., 4:8].clamp(0.0, 1.0)
        observed_age = _masked_mean(x[..., 8], (mask.sum(dim=2) > 0).to(torch.float32))
        torque_extrema = _masked_mean(torch.abs(x[..., 9]) + torch.abs(x[..., 10]), mask[..., 0])
        residual = _masked_mean(torch.abs(x[..., 11]), mask[..., 0] * mask[..., 3])
        return torch.cat([base, observed_age[:, None], torque_extrema[:, None], residual[:, None]], dim=1)


def encode_flywheel_residual(residual, target_mask):
    """Encode only observed physical residual cells."""
    with torch.no_grad():
        residual = residual.to(torch.float32)
        if residual.ndim != 3 or residual.shape[-1] < 4:
            raise ValueError(f"FLYWHEEL residual expects [B,T,C>=4], got {tuple(residual.shape)}")
        mask = target_mask.to(torch.float32)[..., :4].clamp(0.0, 1.0)
        physical = residual[..., :4] * mask
        residual_channel = physical[..., 0] - physical[..., 3]
        return _flywheel_descriptor(physical, mask, residual_channel)


def encode_physical_hypothesis(
    x,
    profile="vibration",
    recent_steps=FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT,
    extrema_threshold=FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT,
):
    profile = str(profile).lower()
    if profile in {"flywheel", "flywheel_sim_cd"}:
        return encode_flywheel_hypothesis(x)
    if profile in {
        FLYWHEEL_SOURCE_DESCRIPTOR_V2_1,
        "flywheel_source_v2_1_32d",
    }:
        return encode_flywheel_source_v2_1(
            x,
            recent_steps=recent_steps,
            extrema_threshold=extrema_threshold,
            include_recent=True,
        )
    if profile in {
        FLYWHEEL_SOURCE_DESCRIPTOR_V2_1_FULL,
        "flywheel_source_v2_1_16d",
    }:
        return encode_flywheel_source_v2_1(
            x,
            recent_steps=recent_steps,
            extrema_threshold=extrema_threshold,
            include_recent=False,
        )
    return encode_vibration_hypothesis(x)


def _maybe_gate_features(generator, x):
    if generator is None:
        return None
    gen = _unwrap_generator(generator)
    gate = getattr(gen, "gate", None)
    if gate is None:
        return None
    with torch.no_grad():
        if hasattr(gate, "encode_features"):
            gate_feat = gate.encode_features(x.to(torch.float32))
            return gate_feat.to(torch.float32)
    return None


def encode_condition(x, generator=None, l2_normalize=False, profile="vibration"):
    with torch.no_grad():
        if str(profile).lower() in {"flywheel", "flywheel_sim_cd"}:
            base = encode_flywheel_condition(x)
        else:
            base = _signal_feature_summary(x)
        feat = base
        if l2_normalize:
            feat = F.normalize(feat, p=2, dim=1)
        return feat


def encode_residual(residual, generator=None, l2_normalize=False, target_mask=None,
                    profile="vibration"):
    with torch.no_grad():
        if str(profile).lower() in {"flywheel", "flywheel_sim_cd"}:
            if target_mask is None:
                if residual.shape[-1] < 8:
                    raise ValueError("FLYWHEEL residual encoding requires target_mask")
                target_mask = residual[..., 4:8]
            feat = encode_flywheel_residual(residual, target_mask)
        else:
            base = _signal_feature_summary(residual)
            gate_feat = _maybe_gate_features(generator, residual)
            feat = base if gate_feat is None else torch.cat([base, gate_feat], dim=1)
        if l2_normalize:
            feat = F.normalize(feat, p=2, dim=1)
        return feat
