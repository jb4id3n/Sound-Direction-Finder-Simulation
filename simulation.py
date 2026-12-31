import numpy as np
import matplotlib.pyplot as plt

fs = 48000 # [Hz]
duration = 0.1 # [seconds]
source_fmax = 6000.0 # [Hz]
bpf = 200.0 # [Hz]
seed = 42
tbr_dB = 0.0 # [dB] tone-to-broadband ratio
frame_length = 1024
f_lo = 1000 # [Hz] Kya's suggested band bottom (try 1000 to compare: beams below ~1 kHz are blurry)
snr_dB = 20.0            # sensor SNR, total power (refine to in-band later)
mismatch_seed = 1        # fixed: one physical board, same errors every run
noise_seed = 11           # change per trial in sweeps

# PARAMETERS FROM KYA'S HARDWARE ANALYSIS
# (her +/- values are treated as 1-sigma spreads: the safer, more pessimistic reading)
mismatch_ref_freq = 4000.0         # [Hz] frequency Kya quoted her phase numbers at

gain_sigma_mic_dB = 1.0            # mic sensitivity spread: IM68A130 datasheet, -38 dBV +/-1 dB
gain_sigma_circuit_dB = 0.21       # Kya's Monte Carlo, front end alone
gain_sigma_dB = np.sqrt(gain_sigma_mic_dB**2 + gain_sigma_circuit_dB**2)

phase_sigma_mic_deg = 1.0          # mic phase spread: datasheet gives no tolerance, Kya assumed +/-1 deg
phase_sigma_circuit_deg = 0.08     # Kya's Monte Carlo, front end alone, at 4 kHz
timing_sigma_mic_s = phase_sigma_mic_deg / (360 * mismatch_ref_freq)          # phase [deg] -> time [s]
timing_sigma_circuit_s = phase_sigma_circuit_deg / (360 * mismatch_ref_freq)  # phase [deg] -> time [s]
timing_sigma_s = np.sqrt(timing_sigma_mic_s**2 + timing_sigma_circuit_s**2)

# OTHER HARDWARE NUMBERS FROM KYA (not used by the sim yet; for SNR -> distance later)
mic_sensitivity_dBV = -38.0        # [dBV/Pa] at 94 dB SPL, 1 kHz
mic_self_noise_dBA = 26.0          # [dB(A) SPL] from 68 dB(A) SNR
mic_aop_dBSPL = 130.0              # [dB SPL] mic acoustic overload point
preamp_gain = 12.48                # [V/V] = 21.9 dB, mic -> differential ADC input
preamp_clip_dBSPL = 112.0          # [dB SPL] front end clips about here

# ARRAY + SCAN PARAMETERS (moved here from run_ideal_simulation so every function shares them)
dm = 0.04 # dist b/w mics [m] (Kya: mics at +/-2, 6, 10, 14 cm; 28 cm line)
c = 343 # speed of sound in air [m/s]
num_mics_per_arm = 8
# source_theta = 30 # [degrees] azimuth angle
# source_phi = 10 # [degrees] elevation angle
az_grid = np.arange(-60, 61, 1)
el_grid = np.arange(-45, 46, 1)
f_hi = 4000.0 # [Hz] Kya's suggested band top; spatial aliasing limit is c/(2*dm) ~ 4290 Hz


def generate_drone_sound(ak, plot=False):
    rng = np.random.default_rng(seed)

    # CREATE TIME VECTOR
    num_samples = int(round(fs * duration)) # total amount of samples
    t = np.arange(num_samples) / fs

    # GENERATE TEST DRONE SIGNAL
    num_harmonics = int(np.floor(source_fmax/bpf))
    source_tone = 0
    for k in range(num_harmonics):
        ak = 1/(k+1) # amplitude (decrease as harmonics increase)
        phase = rng.uniform(0, (2*np.pi)) # [rads] generate random phases from uniform dist.
        harmonic = ak * np.cos((2 * np.pi * (k+1) * bpf * t) + phase) # construct each harmonic
        source_tone += harmonic

        # GENERATE BROADBAND NOISE TO ADD TO SIGNAL
    source_power = np.mean(source_tone ** 2)
    target_noise_power = source_power / 10 ** (tbr_dB / 10)
    noise = rng.standard_normal(num_samples)
    noise *= np.sqrt(target_noise_power / np.mean(noise ** 2))

    source = source_tone + noise # (fs*duration, ) sound at each sampled instant of time

    # PLOT SIGNAL
    if plot:
        N = len(source)
        S = np.fft.rfft(source)
        f = np.fft.rfftfreq(N, 1 / fs)
        S_db = 20 * np.log10(np.abs(S) / (N / 2) + 1e-12)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

        # PLOT TIME SPECTRUM
        ax1.plot(t * 1e3, source, lw=0.8)
        ax1.set_xlim(0, 10)
        ax1.set_xlabel("Time (ms)")
        ax1.set_ylabel("Amplitude")
        ax1.set_title("Drone source s(t), first 10 ms")
        ax1.grid(True)

        # PLOT FREQUENCY SPECTRUM
        ax2.plot(f, S_db, lw=0.8)
        ax2.set_xlim(0, 7000)
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Magnitude (dB)")
        ax2.set_title("Spectrum: spikes every 200 Hz up to 6 kHz, flat floor")
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

    return source


def unit_vector(theta, phi):
    """(az, el) in degrees -> unit vector pointing toward that direction.
    Same formula used for the true source and for every candidate direction."""
    x = np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi))
    y = np.cos(np.deg2rad(theta)) * np.cos(np.deg2rad(phi))
    z = np.sin(np.deg2rad(phi))
    # magnitude = np.sqrt((x ** 2) + (y ** 2) + (z ** 2)); print(magnitude)
    return np.array([x, y, z])


def build_mic_positions():
    """Built ONCE: the physical array geometry."""
        # FILL MIC_POSTIION_VECTOR
    mic_position_vector = [] # 16 x 3; 0-7 = l-to-r, 8-15 = b-to-t

            # FILL HORIZONTAL AXIS
    for i in range(num_mics_per_arm):
        x = (i * dm) - ((num_mics_per_arm-1)*dm)/2
        y = 0.0
        z = 0.0
        mic_position_vector.append([x, y, z])
            # FILL VERTICAL AXIS
    for i in range(num_mics_per_arm):
        x = 0.0
        y = 0.0
        z = (i * dm) - ((num_mics_per_arm-1)*dm)/2
        mic_position_vector.append([x, y, z])
    mic_position_vector = np.array(mic_position_vector)
    # print(mic_position_vector.shape)
    return mic_position_vector


def build_mismatch():
    """Built ONCE: one physical board, so the same errors every trial."""
            # ADD REALISTIC NON-IDEAL PARAMETERS
    mismatch_rng = np.random.default_rng(mismatch_seed)

    # b) gain mismatch: error in dB -> linear gain near 1
    gain_error_dB = mismatch_rng.normal(0.0, gain_sigma_dB, num_mics_per_arm*2)    # (16,)
    gains = 10 ** (gain_error_dB / 20)                                    # (16,)

    # c) phase mismatch as a small extra timing error per mic
    timing_errors = mismatch_rng.normal(0.0, timing_sigma_s, num_mics_per_arm*2)  # (16,) seconds
    return gains, timing_errors


def make_mic_signals(source, source_theta, source_phi, mic_position_vector, gains, timing_errors, noise_seed=noise_seed):
    """Stage 2: what each of the 16 mics hears. Returns (16, num_samples)."""
    ##### CREATE RECEIVED MIC SIGNALS #####
    noise_rng = np.random.default_rng(noise_seed)

        # COMPUTE UNIT VECTOR IN DIRECTION OF SOURCE
    source_unit_vector = unit_vector(source_theta, source_phi)
    # print(source_unit_vector)

        # COMPUTE MIC_DELAYS + ERROR AND FILL ARRAY
    delays_from_center = np.array((mic_position_vector @ source_unit_vector) / c) # 16 x 1
    # print(delays_from_center)
    actual_delays = delays_from_center + timing_errors # (16,) true geometry + hardware timing error

        # APPLY DELAYS TO EACH MIC SIGNAL IN FREQUENCY DOMAIN
    num_samples = int(round(fs * duration))
    source_fft = np.fft.rfft(source) # (2401,)'frequency spread' of total clip; 0-24k, 10Hz steps
    freq_bins = np.fft.rfftfreq(num_samples, 1/fs) # (2401,) each bin's frequency
    mic_signals = []
    for delay in actual_delays:
        signal_fft = source_fft * (np.e ** (2j * np.pi * freq_bins * delay)) # multiply by phase shift\
        signal_time = np.fft.irfft(signal_fft, n=num_samples)
        mic_signals.append(signal_time)
    mic_signals = np.array(mic_signals) # (16, 4800)
    mic_signals = mic_signals * gains[:, None] # (16, 4800) each mic scaled by its own gain
    # print(mic_signals.shape)

    signal_power = np.mean(mic_signals ** 2)
    noise_power = signal_power / 10 ** (snr_dB / 10)
    sensor_noise = noise_rng.standard_normal(mic_signals.shape) * np.sqrt(noise_power) # (16, 4800), different per mic
    mic_signals = mic_signals + sensor_noise
    ########################################
    return mic_signals


def parabolic_offset(y_minus, y_0, y_plus):
    """Sub-grid peak offset (in grid steps, between -0.5 and +0.5) from a parabola
    through the peak and its two neighbours."""
    denom = y_minus - 2 * y_0 + y_plus
    if denom == 0:
        return 0.0
    return 0.5 * (y_minus - y_plus) / denom


def srp_phat(mic_signals, mic_position_vector):
    """Stage 3: SRP-PHAT. Uses only the ideal geometry (never sees gains/timing errors).
    Returns heatmap, interpolated (az, el) estimate, normalized peak score, n_bins."""
    heatmap = np.zeros((len(el_grid), len(az_grid)))

    ##### COMPUTE ESTIMATED POSITION #####
    start = 1024
    mic_frames = mic_signals[:, start:start+frame_length] # (16, frame_length)
    mic_frames = mic_frames * np.hanning(frame_length) # (16, frame_length) apply windowing to avoid sudden jumps in signal

    frame_fft = np.fft.rfft(mic_frames, axis=1) # (16, (frame_length/2)+1)
    bin_freqs = np.fft.rfftfreq(frame_length, 1/fs) # ((frame_length/2)+1,)
    # print(mic_frames.shape)

        # MASK FREQUENCY BAND OF MIC SETUP
    frame_fft = frame_fft[:, (bin_freqs >= f_lo) & (bin_freqs <= f_hi)]
    bin_freqs = bin_freqs[(bin_freqs >= f_lo) & (bin_freqs <= f_hi)]
    # print(bin_freqs.shape)

        # PERFORM PHAT: ISOLATE PHASES
    frame_fft /= (np.abs(frame_fft) + 1e-12) # (16, 51); measured phase of frequency k at mic m
    # 1e-12 to avoid division by zero

        # GUESS-AND-CHECK LOOP
    for i, theta in enumerate(az_grid):
        for j, phi in enumerate(el_grid):
            # BUILD TIMING PATTERN FOR CANDIDATE ANGLE
            direction_vector = unit_vector(theta, phi)
            steering_delays = (mic_position_vector @ direction_vector)/c

            # BUILD SCORING_GRID
            # [mics, frequency] = phase delay in radians for each mic at each frequency for current candidate direction
            steering_phases = (steering_delays * bin_freqs.reshape(-1, 1) * 2 * np.pi).T # (16, n_bins)
            # print(scoring_grid.shape)

            # MULTIPLY BY PHASE CONJUGATE TO UNDO DELAY
            aligned_fft = frame_fft * (np.e ** (-1j * steering_phases)) # (16, n_bins): phase conjugate
            per_bin = np.sum(aligned_fft, axis=0) # (n_bins,): add the 16 mics per frequency
            score = np.sum(np.abs(per_bin) ** 2) # steered response power: total power of the beamformer's output, steered at this candidate, added up over every frequency in your band
            # print(per_bin.shape)

            # FILL HEATMAP WITH SCORES FOR EACH DIRECTION
            heatmap[j, i] = score

    j, i = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    best_theta, best_phi = az_grid[i], el_grid[j]
    # print(best_theta, best_phi)

        # PARABOLIC INTERPOLATION: refine the grid peak to a sub-degree estimate
        # (skipped at the grid edges, where the peak has no neighbour on one side)
    az_step = az_grid[1] - az_grid[0]
    el_step = el_grid[1] - el_grid[0]
    if 0 < i < len(az_grid) - 1:
        best_theta = best_theta + parabolic_offset(heatmap[j, i-1], heatmap[j, i], heatmap[j, i+1]) * az_step
    if 0 < j < len(el_grid) - 1:
        best_phi = best_phi + parabolic_offset(heatmap[j-1, i], heatmap[j, i], heatmap[j+1, i]) * el_step

        # NORMALIZED PEAK SCORE (srp_peak_ratio): 1.0 = all mics perfectly aligned in every bin
    num_mics = mic_position_vector.shape[0]
    num_bins = frame_fft.shape[1]
    peak_ratio = heatmap[j, i] / (num_mics ** 2 * num_bins)

    return heatmap, float(best_theta), float(best_phi), float(peak_ratio), num_bins


def angular_error(true_theta, true_phi, est_theta, est_phi):
    """Single pointing error (deg): angle between the true and estimated directions."""
    u_true = unit_vector(true_theta, true_phi)
    u_est = unit_vector(est_theta, est_phi)
    return float(np.rad2deg(np.arccos(np.clip(np.dot(u_true, u_est), -1.0, 1.0))))


def plot_simulation(mic_signals, heatmap, num_bins, source_theta, source_phi, est_az, est_el):
    """Same plots as before: mic traces, then linear + dB heatmaps."""
    num_samples = int(round(fs * duration)) # total amount of samples
    t = np.arange(num_samples) / fs

    # Each mic in its own row, offset vertically so they don't overlap.
    # Zoomed in to a few ms so the shifts between mics are visible.
    offset = 3 * np.std(mic_signals)            # vertical spacing between traces
    t_ms = t * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8), sharex=True)

    for m in range(8):                           # horizontal arm: mics 0-7
        ax1.plot(t_ms, mic_signals[m] + m * offset, lw=0.8)
    ax1.set_yticks([m * offset for m in range(8)])
    ax1.set_yticklabels([f"mic {m}" for m in range(8)])
    ax1.set_ylabel("Horizontal arm (left to right)")
    ax1.set_title("Horizontal arm")

    for m in range(8, 16):                       # vertical arm: mics 8-15
        ax2.plot(t_ms, mic_signals[m] + (m - 8) * offset, lw=0.8)
    ax2.set_yticks([(m - 8) * offset for m in range(8, 16)])
    ax2.set_yticklabels([f"mic {m}" for m in range(8, 16)])
    ax2.set_ylabel("Vertical arm (bottom to top)")
    ax2.set_title("Vertical arm")

    for ax in (ax1, ax2):
        ax.set_xlim(20, 23)                      # a 3 ms window; change to taste
        ax.set_xlabel("Time (ms)")
        ax.grid(True)

    plt.tight_layout()
    plt.show()

    # Peak -> estimate (now the interpolated estimate from srp_phat)
    print(f"True: az={source_theta}, el={source_phi}   Est: az={est_az:.2f}, el={est_el:.2f}")

    # Normalize: 1.0 = all 16 mics perfectly aligned in every bin
    heatmap_norm = heatmap / ((num_mics_per_arm*2) ** 2 * num_bins)
    heatmap_db = 10 * np.log10(heatmap_norm + 1e-12)

    extent = [az_grid[0], az_grid[-1], el_grid[0], el_grid[-1]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: linear, shows how sharp the peak is
    im1 = ax1.imshow(heatmap_norm, origin="lower", extent=extent, aspect="auto", cmap="viridis")
    ax1.set_title("SRP-PHAT (linear, 1 = perfect)")
    fig.colorbar(im1, ax=ax1)

    # Right: dB, shows the weaker ridges and sidelobes
    im2 = ax2.imshow(heatmap_db, origin="lower", extent=extent, aspect="auto",
                    cmap="viridis", vmin=heatmap_db.max() - 20, vmax=heatmap_db.max())
    ax2.set_title("SRP-PHAT (dB, top 20 dB)")
    fig.colorbar(im2, ax=ax2, label="dB")

    for ax in (ax1, ax2):
        ax.plot(source_theta, source_phi, "rx", ms=12, mew=2, label="True")
        ax.plot(est_az, est_el, "wo", ms=10, mfc="none", mew=2, label="Estimate")
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.legend(loc="upper left")

    plt.tight_layout()
    plt.show()


def run_simulation(source, source_theta, source_phi, mic_position_vector, gains, timing_errors,
                   noise_seed=noise_seed, plot=True):
    """One full trial: Stage 2 -> Stage 3 -> error. (Was run_ideal_simulation.)"""
    mic_signals = make_mic_signals(source, source_theta, source_phi,
                                   mic_position_vector, gains, timing_errors, noise_seed)
    heatmap, est_theta, est_phi, peak_ratio, num_bins = srp_phat(mic_signals, mic_position_vector)
    error_deg = angular_error(source_theta, source_phi, est_theta, est_phi)

    if plot:
        plot_simulation(mic_signals, heatmap, num_bins, source_theta, source_phi, est_theta, est_phi)

    return est_theta, est_phi, error_deg, peak_ratio


def main():
    # Build physical board
    mic_position_vector = build_mic_positions()
    gains, timing_errors = build_mismatch()

    source = generate_drone_sound(ak = 1)
    theta, phi, error_deg, peak_ratio = run_simulation(source, -27.55, -3.92,
                                                       mic_position_vector, gains, timing_errors,
                                                       plot=True)
    print(f"Estimate: az={theta:.2f}, el={phi:.2f}   error={error_deg:.2f} deg   peak_ratio={peak_ratio:.2f}")


if __name__ == "__main__":
    main()