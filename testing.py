import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra   

fs = 48000 # [Hz]
duration = 0.1 # [seconds]
source_fmax = 6000.0 # [Hz]
bpf = 200.0 # [Hz]
seed = 42
tbr_dB = 0.0 # [dB] tone-to-broadband ratio
frame_length = 1024
f_lo = 1000 # [Hz] raised from Kya's 500: removing 500-1000 Hz cleared the background haze in the dB heatmap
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

# DISTANCE -> SNR MODEL (rough; used only when a distance is given)
drone_spl_1m_dB = 75.0             # [dB SPL] drone loudness at 1 m (assumption: small quads ~70-80 dB at 1 m)
ambient_noise_dB = 45.0            # [dB SPL] quiet room background (assumption; measure your test room)
noise_floor_dB = max(ambient_noise_dB, mic_self_noise_dBA)   # whichever is louder sets the floor

# SWEEP PARAMETERS
num_directions = 200               # random directions per distance (more = more reliable stats, slower)
sweep_distances_m = [1, 2, 5, 10, 20, 50, 100]   # [m] drone distances to test
direction_limit_deg = 88           # test directions out to +/-88 deg (grid goes to 90, interpolation needs a neighbour)
fov_deg = 5.0                      # camera field of view; a "hit" = error <= fov_deg / 2
angle_ref_distance_m = 5           # [m] distance used for the angle-range analysis
core_angle_deg = 60                # distance analysis only uses directions with |az|, |el| <= this

# ROOM (REFLECTIONS) PARAMETERS - matches Kya's Gazebo world: array near one short wall, facing down the room
room_dim_m = [6.0, 8.0, 3.0]       # [m] x = width (left/right), y = length (array looks along +y), z = height
array_center_m = [3.0, 0.5, 1.5]   # [m] centered left/right, 0.5 m off the back wall, tripod height
rt60_list_s = [0.0, 0.2, 0.4, 0.6] # [s] echo time: 0 = no reflections; ~0.4-0.6 = ordinary echoey room
room_distance_m = 3.0              # [m] drone distance for the room tests (must fit inside the room)
room_num_directions = 30           # directions per RT60 value
room_az_limit_deg = 50             # keep the drone inside the walls at 3 m
room_el_limit_deg = 20             # keep the drone below the ceiling / above the floor at 3 m
room_max_order = 12                # cap on reflection order (higher = more accurate tail, much slower)

# PHASE MISMATCH + ROOM NOISE SWEEP PARAMETERS
phase_mismatch_list_deg = [0.0, 1.1, 2.0]  # [deg at 4 kHz] total channel phase spread to test (Kya's request)
mismatch_test_distance_m = 5               # [m] drone distance for the phase-mismatch test
ambient_noise_list_dB = [35.0, 45.0, 55.0] # [dB SPL] quiet room / ordinary room / noisy room or outdoors near traffic
extra_num_directions = 60                  # directions per setting in these two sweeps (keeps run time ~15 min)

# ARRAY + SCAN PARAMETERS (moved here from run_ideal_simulation so every function shares them)
dm = 0.04 # dist b/w mics [m] (Kya: mics at +/-2, 6, 10, 14 cm; 28 cm line)
c = 343 # speed of sound in air [m/s]
num_mics_per_arm = 8
# source_theta = 30 # [degrees] azimuth angle
# source_phi = 10 # [degrees] elevation angle
az_grid = np.arange(-90, 91, 2) # widened to +/-90 for testing; 2 deg step keeps it fast (interpolation refines)
el_grid = np.arange(-90, 91, 2)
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


def build_mismatch(phase_sigma_total_deg=None):
    """Built ONCE: one physical board, so the same errors every trial.
    phase_sigma_total_deg=None -> use the mic + circuit values from the top of the file.
    phase_sigma_total_deg=X    -> total channel phase spread of X deg at 4 kHz (for the mismatch sweep)."""
            # ADD REALISTIC NON-IDEAL PARAMETERS
    mismatch_rng = np.random.default_rng(mismatch_seed)

    # b) gain mismatch: error in dB -> linear gain near 1
    gain_error_dB = mismatch_rng.normal(0.0, gain_sigma_dB, num_mics_per_arm*2)    # (16,)
    gains = 10 ** (gain_error_dB / 20)                                    # (16,)

    # c) phase mismatch as a small extra timing error per mic
    if phase_sigma_total_deg is None:
        sigma_s = timing_sigma_s
    else:
        sigma_s = phase_sigma_total_deg / (360 * mismatch_ref_freq) # phase [deg] -> time [s]
    timing_errors = mismatch_rng.normal(0.0, sigma_s, num_mics_per_arm*2)  # (16,) seconds
    return gains, timing_errors


def make_mic_signals(source, source_theta, source_phi, mic_position_vector, gains, timing_errors, noise_seed=noise_seed,
                     snr_dB=snr_dB, distance=None):
    """Stage 2: what each of the 16 mics hears. Returns (16, num_samples).
    distance=None -> far field (plane wave), like before.
    distance in m -> curved wavefront (near-field effects) + per-mic spreading loss."""
    ##### CREATE RECEIVED MIC SIGNALS #####
    noise_rng = np.random.default_rng(noise_seed)

        # COMPUTE UNIT VECTOR IN DIRECTION OF SOURCE
    source_unit_vector = unit_vector(source_theta, source_phi)
    # print(source_unit_vector)

        # COMPUTE MIC_DELAYS + ERROR AND FILL ARRAY
    if distance is None:
        delays_from_center = np.array((mic_position_vector @ source_unit_vector) / c) # 16 x 1
        spreading = np.ones(len(mic_position_vector)) # (16,) no extra loudness differences
    else:
        source_position = distance * source_unit_vector # (3,) drone's position [m]
        mic_distances = np.linalg.norm(source_position - mic_position_vector, axis=1) # (16,) drone -> each mic [m]
        delays_from_center = (distance - mic_distances) / c # (16,) head start vs the center (exact, curved wavefront)
        spreading = distance / mic_distances # (16,) closer mics are slightly louder (1/r)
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
    mic_signals = mic_signals * spreading[:, None] # (16, 4800) 1/r loudness difference across the array
    # print(mic_signals.shape)

    signal_power = np.mean(mic_signals ** 2)
    noise_power = signal_power / 10 ** (snr_dB / 10)
    sensor_noise = noise_rng.standard_normal(mic_signals.shape) * np.sqrt(noise_power) # (16, 4800), different per mic
    mic_signals = mic_signals + sensor_noise
    ########################################
    return mic_signals


def make_room_mic_signals(source, source_theta, source_phi, distance, rt60, mic_position_vector, gains, timing_errors,
                          noise_seed=noise_seed, snr_dB=snr_dB):
    """Stage 2, room version: same job as make_mic_signals, but pyroomacoustics adds wall/floor/ceiling
    reflections. Returns (16, num_samples). Stage 3 (srp_phat) is unchanged."""
    noise_rng = np.random.default_rng(noise_seed)
    num_samples = int(round(fs * duration))

        # BUILD THE ROOM (rt60 = 0 -> no reflections, direct sound only)
    if rt60 == 0:
        room = pra.ShoeBox(room_dim_m, fs=fs, max_order=0)
    else:
        e_absorption, max_order = pra.inverse_sabine(rt60, room_dim_m) # wall absorption that gives this echo time
        room = pra.ShoeBox(room_dim_m, fs=fs, materials=pra.Material(e_absorption),
                           max_order=min(max_order, room_max_order))

        # PLACE THE DRONE: same unit vector as before, measured from the array center
    source_position = np.array(array_center_m) + distance * unit_vector(source_theta, source_phi)
    room.add_source(source_position, signal=source)

        # PLACE THE 16 MICS: our array coordinates, shifted to where the tripod stands
    room_mic_positions = (np.array(array_center_m) + mic_position_vector).T # (3, 16) pyroomacoustics wants columns
    room.add_microphone_array(room_mic_positions)

        # SIMULATE: direct sound + every reflection, at every mic
    room.simulate()
    mic_signals = room.mic_array.signals[:, :num_samples] # (16, num_samples) trim the echo tail to our clip length

        # SAME HARDWARE NON-IDEALITIES AS BEFORE
    # timing error per mic, applied as a phase shift (same method as make_mic_signals)
    freq_bins = np.fft.rfftfreq(num_samples, 1/fs)
    mic_fft = np.fft.rfft(mic_signals, axis=1)
    mic_fft = mic_fft * (np.e ** (2j * np.pi * freq_bins[None, :] * timing_errors[:, None]))
    mic_signals = np.fft.irfft(mic_fft, n=num_samples, axis=1)
    mic_signals = mic_signals * gains[:, None] # (16, num_samples) each mic scaled by its own gain

    signal_power = np.mean(mic_signals ** 2)
    noise_power = signal_power / 10 ** (snr_dB / 10)
    sensor_noise = noise_rng.standard_normal(mic_signals.shape) * np.sqrt(noise_power) # different per mic
    mic_signals = mic_signals + sensor_noise
    return mic_signals


def compare_reflections(source, mic_position_vector, gains, timing_errors):
    """(1) one direction: heatmap with no echoes vs an echoey room.
    (2) small sweep: error vs echo time (RT60)."""
    test_theta, test_phi = -27.5, -3.9 # same direction as the single test case
    room_snr_dB = snr_from_distance(room_distance_m)

    # ---- (1) SIDE-BY-SIDE HEATMAPS ----
    compare_rt60 = [0.0, 0.4]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    extent = [az_grid[0], az_grid[-1], el_grid[0], el_grid[-1]]
    for ax, rt60 in zip(axs, compare_rt60):
        mic_signals = make_room_mic_signals(source, test_theta, test_phi, room_distance_m, rt60,
                                            mic_position_vector, gains, timing_errors, snr_dB=room_snr_dB)
        heatmap, est_theta, est_phi, peak_ratio, num_bins = srp_phat(mic_signals, mic_position_vector)
        error_deg = angular_error(test_theta, test_phi, est_theta, est_phi)
        # Normalize: 1.0 = all 16 mics perfectly aligned in every bin (same scale on both panels)
        heatmap_norm = heatmap / ((num_mics_per_arm*2) ** 2 * num_bins)
        im = ax.imshow(heatmap_norm, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.plot(test_theta, test_phi, "rx", ms=12, mew=2, label="True")
        ax.plot(est_theta, est_phi, "wo", ms=10, mfc="none", mew=2, label="Estimate")
        ax.set_title(f"RT60 = {rt60:.1f} s   error = {error_deg:.2f} deg   peak ratio = {peak_ratio:.2f}")
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.legend(loc="upper left")
        fig.colorbar(im, ax=ax, label="score (1 = perfect)")
    plt.tight_layout()
    plt.show()

    # ---- (2) SMALL SWEEP: error vs RT60 ----
    direction_rng = np.random.default_rng(321)
    thetas = direction_rng.uniform(-room_az_limit_deg, room_az_limit_deg, room_num_directions)
    phis = direction_rng.uniform(-room_el_limit_deg, room_el_limit_deg, room_num_directions)
    error_limit = fov_deg / 2

    print(f"\nRoom {room_dim_m} m, drone at {room_distance_m} m, SNR {room_snr_dB:.1f} dB, {room_num_directions} directions")
    print(" RT60(s) | median | p90  | in view")
    medians, p90s = [], []
    trial = 0
    for rt60 in rt60_list_s:
        errors = []
        for d in range(room_num_directions):
            mic_signals = make_room_mic_signals(source, thetas[d], phis[d], room_distance_m, rt60,
                                                mic_position_vector, gains, timing_errors,
                                                noise_seed=trial, snr_dB=room_snr_dB)
            heatmap, est_theta, est_phi, peak_ratio, num_bins = srp_phat(mic_signals, mic_position_vector)
            errors.append(angular_error(thetas[d], phis[d], est_theta, est_phi))
            trial += 1
        errors = np.array(errors)
        medians.append(np.median(errors))
        p90s.append(np.percentile(errors, 90))
        print(f" {rt60:7.1f} | {medians[-1]:6.2f} | {p90s[-1]:4.2f} | {np.mean(errors <= error_limit) * 100:6.0f}%")

    plt.figure(figsize=(7, 4))
    plt.plot(rt60_list_s, medians, "o-", label="median")
    plt.plot(rt60_list_s, p90s, "s--", label="90th percentile")
    plt.axhline(error_limit, color="gray", ls=":", label=f"limit ({error_limit:.1f} deg)")
    plt.xlabel("Room echo time RT60 (s)")
    plt.ylabel("Error (deg)")
    plt.title(f"Error vs reflections (drone at {room_distance_m} m)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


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
                   noise_seed=noise_seed, snr_dB=snr_dB, distance=None, plot=False):
    """One full trial: Stage 2 -> Stage 3 -> error. (Was run_ideal_simulation.)"""
    mic_signals = make_mic_signals(source, source_theta, source_phi,
                                   mic_position_vector, gains, timing_errors, noise_seed,
                                   snr_dB, distance)
    heatmap, est_theta, est_phi, peak_ratio, num_bins = srp_phat(mic_signals, mic_position_vector)
    error_deg = angular_error(source_theta, source_phi, est_theta, est_phi)

    if plot:
        plot_simulation(mic_signals, heatmap, num_bins, source_theta, source_phi, est_theta, est_phi)

    return est_theta, est_phi, error_deg, peak_ratio


def snr_from_distance(distance, ambient_dB=None):
    """Rough per-mic SNR [dB] for a drone at this distance [m]:
    drone level falls 6 dB per doubling of distance (inverse square law), noise floor stays put.
    ambient_dB=None -> use ambient_noise_dB from the top of the file."""
    if ambient_dB is None:
        floor_dB = noise_floor_dB
    else:
        floor_dB = max(ambient_dB, mic_self_noise_dBA) # whichever is louder sets the floor
    drone_level_dB = drone_spl_1m_dB - 20 * np.log10(distance / 1.0)
    return drone_level_dB - floor_dB


def run_sweep(source, mic_position_vector, gains, timing_errors):
    """Every random direction at every distance. Returns a list of dicts, one per trial."""
    # Random directions spread over +/-direction_limit_deg in az and el (fixed seed -> same set every run)
    direction_rng = np.random.default_rng(123)
    true_thetas = direction_rng.uniform(-direction_limit_deg, direction_limit_deg, num_directions)
    true_phis = direction_rng.uniform(-direction_limit_deg, direction_limit_deg, num_directions)

    results = []
    trial = 0 # also the noise seed, so every trial gets different noise
    total = len(sweep_distances_m) * num_directions
    for distance in sweep_distances_m:
        trial_snr_dB = snr_from_distance(distance)
        for d in range(num_directions):
            theta_est, phi_est, error_deg, peak_ratio = run_simulation(source, true_thetas[d], true_phis[d],
                                                    mic_position_vector, gains, timing_errors,
                                                    noise_seed=trial, snr_dB=trial_snr_dB,
                                                    distance=distance, plot=False)
            results.append({"distance_m": distance, "snr_dB": trial_snr_dB,
                            "true_az": true_thetas[d], "true_el": true_phis[d],
                            "est_az": theta_est, "est_el": phi_est,
                            "error_deg": error_deg, "peak_ratio": peak_ratio})
            trial += 1
            if trial % 50 == 0:
                print(f"{trial}/{total} trials done")
    return results


def usable_range(bin_centers, p90_errors, error_limit):
    """Widest run of bins around 0 deg where the 90th-percentile error stays within the limit.
    Returns (low, high) bin centers, or None if even the center bin fails."""
    center = int(np.argmin(np.abs(bin_centers)))
    if not p90_errors[center] <= error_limit:
        return None
    low = center
    while low - 1 >= 0 and p90_errors[low - 1] <= error_limit:
        low -= 1
    high = center
    while high + 1 < len(bin_centers) and p90_errors[high + 1] <= error_limit:
        high += 1
    return bin_centers[low], bin_centers[high]


def error_by_bins(values, errors, bin_edges):
    """Median and 90th-percentile error inside each bin of 'values' (NaN where a bin is empty)."""
    medians, p90s = [], []
    for k in range(len(bin_edges) - 1):
        in_bin = (values >= bin_edges[k]) & (values < bin_edges[k + 1])
        if np.any(in_bin):
            medians.append(np.median(errors[in_bin]))
            p90s.append(np.percentile(errors[in_bin], 90))
        else:
            medians.append(np.nan)
            p90s.append(np.nan)
    return np.array(medians), np.array(p90s)


def analyze_and_plot_sweep(results):
    """Prints the usable angle range and distance range, and plots them."""
    error_limit = fov_deg / 2 # drone stays inside a fov_deg camera view

    # ---- ANGLE RANGE: trials at the reference distance ----
    at_ref = [r for r in results if r["distance_m"] == angle_ref_distance_m]
    az = np.array([r["true_az"] for r in at_ref])
    el = np.array([r["true_el"] for r in at_ref])
    err_ref = np.array([r["error_deg"] for r in at_ref])

    bin_edges = np.arange(-90, 91, 15) # 15 deg bins
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    az_median, az_p90 = error_by_bins(az, err_ref, bin_edges)
    el_median, el_p90 = error_by_bins(el, err_ref, bin_edges)
    az_range = usable_range(bin_centers, az_p90, error_limit)
    el_range = usable_range(bin_centers, el_p90, error_limit)

    # ---- DISTANCE RANGE: only directions inside the core angle region ----
    dist_median, dist_p90, dist_hit = [], [], []
    for distance in sweep_distances_m:
        errs = np.array([r["error_deg"] for r in results
                         if r["distance_m"] == distance
                         and abs(r["true_az"]) <= core_angle_deg and abs(r["true_el"]) <= core_angle_deg])
        dist_median.append(np.median(errs))
        dist_p90.append(np.percentile(errs, 90))
        dist_hit.append(np.mean(errs <= error_limit) * 100)
    usable_distances = [dst for dst, p90 in zip(sweep_distances_m, dist_p90) if p90 <= error_limit]

    # ---- PRINTOUT ----
    print(f"\nUsable = 90% of estimates within {error_limit:.1f} deg (drone stays in a {fov_deg:.0f} deg camera view)")
    print(f"Angle range at {angle_ref_distance_m} m:")
    print(f"  azimuth:   {az_range[0]:.1f} to {az_range[1]:.1f} deg (bin centers)" if az_range else "  azimuth:   none")
    print(f"  elevation: {el_range[0]:.1f} to {el_range[1]:.1f} deg (bin centers)" if el_range else "  elevation: none")
    print(f"Distance (directions within +/-{core_angle_deg} deg):")
    print(" distance(m) | SNR(dB) | median | p90  | in view")
    for distance, med, p90, hit in zip(sweep_distances_m, dist_median, dist_p90, dist_hit):
        print(f" {distance:11.0f} | {snr_from_distance(distance):7.1f} | {med:6.2f} | {p90:4.2f} | {hit:6.0f}%")
    print(f"  usable out to: {max(usable_distances)} m" if usable_distances else "  usable out to: none of the tested distances")

    # ---- PLOTS ----
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))

    # Where it works: every test direction, colored by its error
    sc = axs[0, 0].scatter(az, el, c=np.minimum(err_ref, 10), cmap="viridis_r", s=25)
    fig.colorbar(sc, ax=axs[0, 0], label="error (deg, capped at 10)")
    axs[0, 0].set_title(f"Error by direction at {angle_ref_distance_m} m")
    axs[0, 0].set_xlabel("True azimuth (deg)")
    axs[0, 0].set_ylabel("True elevation (deg)")

    # Error vs azimuth
    axs[0, 1].plot(bin_centers, az_median, "o-", label="median")
    axs[0, 1].plot(bin_centers, az_p90, "s--", label="90th percentile")
    axs[0, 1].axhline(error_limit, color="gray", ls=":", label=f"limit ({error_limit:.1f} deg)")
    axs[0, 1].set_title("Error vs azimuth")
    axs[0, 1].set_xlabel("True azimuth (deg)")
    axs[0, 1].set_ylabel("Error (deg)")

    # Error vs elevation
    axs[1, 0].plot(bin_centers, el_median, "o-", label="median")
    axs[1, 0].plot(bin_centers, el_p90, "s--", label="90th percentile")
    axs[1, 0].axhline(error_limit, color="gray", ls=":", label=f"limit ({error_limit:.1f} deg)")
    axs[1, 0].set_title("Error vs elevation")
    axs[1, 0].set_xlabel("True elevation (deg)")
    axs[1, 0].set_ylabel("Error (deg)")

    # Error vs distance
    axs[1, 1].plot(sweep_distances_m, dist_median, "o-", label="median")
    axs[1, 1].plot(sweep_distances_m, dist_p90, "s--", label="90th percentile")
    axs[1, 1].axhline(error_limit, color="gray", ls=":", label=f"limit ({error_limit:.1f} deg)")
    axs[1, 1].set_xscale("log")
    axs[1, 1].set_title(f"Error vs distance (|az|, |el| <= {core_angle_deg} deg)")
    axs[1, 1].set_xlabel("Drone distance (m)")
    axs[1, 1].set_ylabel("Error (deg)")

    for ax in (axs[0, 1], axs[1, 0], axs[1, 1]):
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    plt.show()


def core_directions(num, seed):
    """Random directions inside the core region (|az|, |el| <= core_angle_deg)."""
    direction_rng = np.random.default_rng(seed)
    thetas = direction_rng.uniform(-core_angle_deg, core_angle_deg, num)
    phis = direction_rng.uniform(-core_angle_deg, core_angle_deg, num)
    return thetas, phis


def run_phase_mismatch_sweep(source, mic_position_vector):
    """Same directions, same distance, only the channel phase spread changes."""
    thetas, phis = core_directions(extra_num_directions, seed=456)
    test_snr_dB = snr_from_distance(mismatch_test_distance_m)
    error_limit = fov_deg / 2

    print(f"\nPhase mismatch test: drone at {mismatch_test_distance_m} m (SNR {test_snr_dB:.1f} dB), "
          f"{extra_num_directions} directions within +/-{core_angle_deg} deg")
    print(" phase spread (deg @4kHz) | timing spread (us) | median | p90  | in view")
    medians, p90s = [], []
    trial = 0
    for phase_deg in phase_mismatch_list_deg:
        gains, timing_errors = build_mismatch(phase_sigma_total_deg=phase_deg) # same board, different phase spread
        errors = []
        for d in range(extra_num_directions):
            theta_est, phi_est, error_deg, peak_ratio = run_simulation(source, thetas[d], phis[d],
                                                    mic_position_vector, gains, timing_errors,
                                                    noise_seed=trial, snr_dB=test_snr_dB,
                                                    distance=mismatch_test_distance_m)
            errors.append(error_deg)
            trial += 1
        errors = np.array(errors)
        medians.append(np.median(errors))
        p90s.append(np.percentile(errors, 90))
        timing_us = phase_deg / (360 * mismatch_ref_freq) * 1e6
        print(f" {phase_deg:24.1f} | {timing_us:18.2f} | {medians[-1]:6.2f} | {p90s[-1]:4.2f} | "
              f"{np.mean(errors <= error_limit) * 100:6.0f}%")

    plt.figure(figsize=(7, 4))
    plt.plot(phase_mismatch_list_deg, medians, "o-", label="median")
    plt.plot(phase_mismatch_list_deg, p90s, "s--", label="90th percentile")
    plt.axhline(error_limit, color="gray", ls=":", label=f"limit ({error_limit:.1f} deg)")
    plt.xlabel("Channel phase spread (deg at 4 kHz, 1 sigma)")
    plt.ylabel("Error (deg)")
    plt.title(f"Error vs phase mismatch (drone at {mismatch_test_distance_m} m)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def run_room_noise_sweep(source, mic_position_vector, gains, timing_errors):
    """Same directions at every distance, repeated for each background noise level."""
    thetas, phis = core_directions(extra_num_directions, seed=789)
    error_limit = fov_deg / 2

    plt.figure(figsize=(7, 4))
    print(f"\nRoom noise test: {extra_num_directions} directions within +/-{core_angle_deg} deg, "
          f"drone {drone_spl_1m_dB:.0f} dB at 1 m")
    trial = 0
    total = len(ambient_noise_list_dB) * len(sweep_distances_m) * extra_num_directions
    for ambient_dB in ambient_noise_list_dB:
        p90s = []
        for distance in sweep_distances_m:
            trial_snr_dB = snr_from_distance(distance, ambient_dB)
            errors = []
            for d in range(extra_num_directions):
                theta_est, phi_est, error_deg, peak_ratio = run_simulation(source, thetas[d], phis[d],
                                                        mic_position_vector, gains, timing_errors,
                                                        noise_seed=trial, snr_dB=trial_snr_dB,
                                                        distance=distance)
                errors.append(error_deg)
                trial += 1
                if trial % 100 == 0:
                    print(f"{trial}/{total} trials done")
            p90s.append(np.percentile(errors, 90))
        usable = [dst for dst, p90 in zip(sweep_distances_m, p90s) if p90 <= error_limit]
        usable_text = f"{max(usable)} m" if usable else "none of the tested distances"
        print(f"  background {ambient_dB:.0f} dB: usable out to {usable_text}   "
              f"(p90 by distance: {', '.join(f'{p:.2f}' for p in p90s)})")
        plt.plot(sweep_distances_m, p90s, "o-", label=f"{ambient_dB:.0f} dB background")

    plt.axhline(error_limit, color="gray", ls=":", label=f"limit ({error_limit:.1f} deg)")
    plt.xscale("log")
    plt.ylim(0, 10) # cap the y-axis so a total failure at long range doesn't flatten the useful part
    plt.xlabel("Drone distance (m)")
    plt.ylabel("90th percentile error (deg, axis capped at 10)")
    plt.title("Usable distance vs background noise")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    # Built once: one physical board
    mic_position_vector = build_mic_positions()
    gains, timing_errors = build_mismatch()

    source = generate_drone_sound(ak = 1)

    # ---- choose what to run ----
    run_single_case = True       # heatmaps for one direction
    run_distance_sweep = True    # angle + distance ranges (~15 min)
    run_reflections = True       # no echoes vs echoey room (~1.5 min)
    run_phase_mismatch = True     # error at 0 / 1.1 / 2 deg phase spread (~2 min)
    run_room_noise = True         # usable distance in a 35 / 45 / 55 dB background (~13 min)

    # ---- single test case (set to True to see the heatmaps) ----
    if run_single_case:
        theta, phi, error_deg, peak_ratio = run_simulation(source, -27.5, -3.9,
                                                           mic_position_vector, gains, timing_errors,
                                                           plot=True)
        print(f"Estimate: az={theta:.2f}, el={phi:.2f}   error={error_deg:.2f} deg   peak_ratio={peak_ratio:.2f}")

    # ---- sweep: random directions x distances (set to True to run, ~15 min) ----
    if run_distance_sweep:
        results = run_sweep(source, mic_position_vector, gains, timing_errors)
        analyze_and_plot_sweep(results)

    # ---- reflections: no echoes vs echoey room ----
    if run_reflections:
        compare_reflections(source, mic_position_vector, gains, timing_errors)

    # ---- phase mismatch: Kya's 0 / 1.1 / 2 deg request ----
    if run_phase_mismatch:
        run_phase_mismatch_sweep(source, mic_position_vector)

    # ---- room noise: how far it works in a quiet / ordinary / noisy place ----
    if run_room_noise:
        run_room_noise_sweep(source, mic_position_vector, gains, timing_errors)


if __name__ == "__main__":
    main()