import numpy as np
import matplotlib.pyplot as plt

fs = 48000 # [Hz]
duration = 0.1 # [seconds]
source_fmax = 6000.0 # [Hz]
bpf = 200.0 # [Hz]
seed = 42
tbr_dB = 0.0 # [dB] tone-to-broadband ratio
frame_length = 1024
f_lo = 1000 # [Hz]

def generate_drone_sound(ak, plot=False):
    rng = np.random.default_rng(seed)

    # CREATE TIME VECTOR
    num_samples = int(round(fs * duration)) # total amount of samples
    t = np.arange(num_samples) / fs

    # GENERATE TEST DRONE SIGNAL
    num_harmonics = int(np.floor(source_fmax/bpf))
    source_tone = 0
    for k in range(num_harmonics):
        # ak = 1/(k+1) # amplitude (decrease as harmonics increase)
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

def run_ideal_simulation(source, source_theta, source_phi, plot=False):
    dm = 0.05 # dist b/w mics [m]
    c = 343 # speed of sound in air [m/s]
    num_mics_per_arm = 8
    # source_theta = 30 # [degrees] azimuth angle
    # source_phi = 10 # [degrees] elevation angle
    az_grid = np.arange(-60, 61, 1)
    el_grid = np.arange(-45, 46, 1)
    heatmap = np.zeros((len(el_grid), len(az_grid)))

    ##### CREATE RECEIVED MIC SIGNALS #####
        # CREATE TIME VECTOR
    num_samples = int(round(fs * duration)) # total amount of samples
    t = np.arange(num_samples) / fs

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

        # COMPUTE UNIT VECTOR IN DIRECTION OF SOURCE
    x = np.sin(np.deg2rad(source_theta)) * np.cos(np.deg2rad(source_phi))
    y = np.cos(np.deg2rad(source_theta)) * np.cos(np.deg2rad(source_phi))
    z = np.sin(np.deg2rad(source_phi))
    # magnitude = np.sqrt((x ** 2) + (y ** 2) + (z ** 2)); print(magnitude)
    source_unit_vector = np.array([x, y, z])
    # print(source_unit_vector)

        # COMPUTE MIC_DELAYS AND FILL ARRAY
    delays_from_center = np.array((mic_position_vector @ source_unit_vector) / c) # 16 x 1
    # print(delays_from_center)

        # APPLY DELAYS TO EACH MIC SIGNAL IN FREQUENCY DOMAIN
    num_samples = int(round(fs * duration))
    source_fft = np.fft.rfft(source) # (2401,)'frequency spread' of total clip; 0-24k, 10Hz steps
    freq_bins = np.fft.rfftfreq(num_samples, 1/fs) # (2401,) each bin's frequency
    mic_signals = []
    for delay in delays_from_center:
        signal_fft = source_fft * (np.e ** (2j * np.pi * freq_bins * delay)) # multiply by phase shift\
        signal_time = np.fft.irfft(signal_fft, n=num_samples)
        mic_signals.append(signal_time)
    mic_signals = np.array(mic_signals) # (16, 4800)
    # print(mic_signals.shape)
    ########################################

    ##### COMPUTE ESTIMATED POSITION #####
    start = 1024
    mic_frames = mic_signals[:, start:start+frame_length] # (16, frame_length)
    mic_frames = mic_frames * np.hanning(frame_length) # (16, frame_length) apply windowing to avoid sudden jumps in signal

    frame_fft = np.fft.rfft(mic_frames, axis=1) # (16, (frame_length/2)+1)
    bin_freqs = np.fft.rfftfreq(frame_length, 1/fs) # ((frame_length/2)+1,)
    # print(mic_frames.shape)

        # MASK FREQUENCY BAND OF MIC SETUP
    f_hi = c/(2*dm)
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
            x = np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi))
            y = np.cos(np.deg2rad(theta)) * np.cos(np.deg2rad(phi))
            z = np.sin(np.deg2rad(phi))
            direction_vector = np.array([x, y, z])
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

    if plot:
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

    return float(best_theta), float(best_phi)

def main():
    source = generate_drone_sound(ak = 1)
    theta, phi = run_ideal_simulation(source, source_theta=-27.5, source_phi=-3.9)
    print(f"Predicted angles: {theta, phi}")

main()











# 1. can integer-delay delay & sum on 8 mics in a line hit a target of 10 degrees 
# 2. in a real echoey room?

# pip install pyroomacoustics scipy matplotlib numpy

#STEP 1: free-field baseline
# - one source, no echoes, sweep -60 deg - 60 deg
# - get errors close to zero
# - We process the incoming signal with the steering vector to produce an array response,
#the angle that produces the largest response is the most likely Angle of Arrival.

# STEP 2: add the room
# - use pyroomacoustics to simulate echoey room conditions
# - evaluate error in these conditions


# simulate source
# accumulate 
# delay & sum algorithm
# over sweep
# calculate error

# def free_field_sim(source_angle, dm = 0.05, num_of_mics = 8,
#                    fs = 48000, frequency = 1000, duration = 0.1,
#                    peak = 1.0, angle_boundary = 60, step_width = 1):
#     """
#     Run Free-Field Sim 
#     Args:
#         source_angle (int):     angle source originates from
#         dm (float):             distance between mics (m)           = 0.05
#         num_of_mics (int):      number of mics in linear array      = 8
#         fs (int):               sample rate (Hz)                    = 48000 
#         frequency (int):        input tone (Hz)                     = 1000
#         duration (float):       length of sample (secs.)            = 0.1
#         peak (float):           peak amplitude (V)                  = 1.0
#         angle_boundary (int):   boundary of angles to survey (deg)  = 60
#         step_width (int):       step size of sweep                  = 1
#     Returns:
#         estimated_angle (int): computed angle source originates from
#         estimated_power (float): computed power from estimated_angle
#     Raises: ...
#     """
#     # #PARAMETERS
#     #                 # physical parameters
#     # dm = 0.05 # dist b/w mics (meters)
#     # # source_angle = 30 #(degrees)
#     # c = 343 # speed of sound in air (m/s)
#     # num_of_mics = 8

#     #                 # tone parameters
#     # fs = 48000 #sample rate (Hz)
#     # # N = 10000 # number of samples to simulate
#     # frequency = 1000 # tone frequency (Hz)
#     # duration = 0.1 # seconds
#     # peak = 1 # peak amplitude

#     #                 # sweep parameters
#     # angle_boundary = 60 #(degrees)
#     # divisions = 12
#     # #

#     c = 343 # speed of sound in air (m/s)

#     # time vector
#     t = np.linspace(0, duration, int(fs*duration))

#     #calculate mic delay for given parameters
#     mic_delay = (dm * np.sin( (np.pi*source_angle)/180 ))/c

#     # time delay -> phase (in rads)
#     phase_delay = mic_delay * (2 * np.pi * frequency)

#     # generate mic inputs
#     mic_array = []
#     for i in range(0, num_of_mics):
#         mic_array.append(peak * np.sin((2 * np.pi * frequency * t) - i * phase_delay))

#     # # Plot the mic inputs
#     # plt.figure(figsize=(10, 4))
#     # for i in range(0, num_of_mics):
#     #     plt.plot(t, mic_array[i])
#     # plt.title(f"Sine Tone at {frequency} Hz")
#     # plt.xlabel("Time (s)")
#     # plt.ylabel("Amplitude")
#     # plt.grid(True)
#     # plt.show()

#     #solve for y not x dummybaka
#     # mic1x = peak * np.sin(2 * np.pi * frequency * t)
#     # mic2x = peak * np.sin((2 * np.pi * frequency * t) + 0.4579581128)
#     # delay = mic2x - mic1x
#     # print("mic1 : (%20d, -1), mic2 : (%20d, -1)" % (mic1x, mic2x))
#     # print("delay =" + str(delay))


#     ## Sweep, undo, and estimate
#     sweep_powers = {} # (key : value); (angle : power)
#     amt_samples = len(mic_array[0])         # amt of samples recorded by each mic
#     sweep = np.arange(-(angle_boundary), angle_boundary+1, step_width)           # candidate angles (deg)


#     for theta in sweep:
#         time_delay = (dm * np.sin( (np.pi*theta)/180 ))/c
        
#         phase_delay = time_delay * (2 * np.pi * frequency)
#         # create array of signals received at each mic
#         sweep_array = [] # array of signals from each mic
#         for i in range(num_of_mics):
#             sweep_array.append(peak * np.sin((2 * np.pi * frequency * t) - i * phase_delay))

#         delay_samples = time_delay * fs # amt of samples that occur b/w each delay
#         # create array of sample delays relative to mic 0
#         relative_sample_delays = []
#         for i in range(num_of_mics):
#             relative_sample_delays.append(round(i * delay_samples)) #round to nearest whole sample

#         # Subtract the smallest shift to remove negative values
#         smallest = min(relative_sample_delays)
#         relative_sample_delays = [s - smallest for s in relative_sample_delays]

#                 # line mics up: undo delays and sum signals
#         # amt of samples in each signal after making them all the same length
#         signal_sample_length = amt_samples - max(relative_sample_delays) 
#         sum = np.zeros(signal_sample_length)

#         for i in range(num_of_mics):
#             starting_sample = relative_sample_delays[i]
#             aligned_mic = mic_array[i][starting_sample : starting_sample + signal_sample_length]
#             sum += aligned_mic

#         sum = sum/num_of_mics # take average to standardize scale

#         power = np.mean(sum**2)
#         sweep_powers[theta] = power

#     estimated_angle = max(sweep_powers, key=sweep_powers.get)
#     estimated_power = max(sweep_powers.values())

#     return estimated_angle, estimated_power

#     # print("Estimated Angle: %1d | Estimated Power: %.5f" %(estimated_angle, estimated_power))
#     # keys = list(sweep_powers.keys())

# # # plt.figure(figsize=(10, 4))
# # plt.plot(np.arange(-60, 61, 1), keys)
# # plt.title("Real vs. Estimated Source Angle")
# # plt.xlabel("Source Angle")
# # plt.ylabel("Estimated Angle")
# # plt.grid(True)
# # plt.show()

# def main():
#     #sweep all possible angles
#     test = np.arange(-60, 61, 1)
#     error_rate = 0
#     for source_angle in test:
#         estimated_angle, estimated_power = free_field_sim(source_angle)
#         # print("Estimated Angle: %1d | Estimated Power: %.5f" %(estimated_angle, estimated_power))
#         if (source_angle != estimated_angle):
#             print(f"Source Angle: {source_angle} | Estimated Angle: {estimated_angle}")
#             error_rate += 1

#     error_rate = error_rate/len(test)
#     print(f"error rate: {error_rate}")
#     #why are inverse angles not getting same results? (ex: 60/-60)


# main()




