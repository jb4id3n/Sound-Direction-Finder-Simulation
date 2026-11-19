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

import numpy as np
import matplotlib.pyplot as plt

########## GENERATE INPUT TONE ##########

#PARAMETERS
                # physical parameters
dm = 0.05 # dist b/w mics (meters)
source_angle = 30 #(degrees)
c = 343 # speed of sound in air (m/s
num_of_mics = 8

                # tone parameters
fs = 48000 #sample rate (Hz)
# N = 10000 # number of samples to simulate
frequency = 1000 # tone frequency (Hz)
duration = 0.05 # seconds
peak = 1 # peak amplitude
#

# time vector
t = np.linspace(0, duration, int(fs*duration))

#calculate mic delay for given parameters
mic_delay = (dm * np.sin( (np.pi*source_angle)/180 ))/c

# time delay -> phase (in rads)
phase_delay = mic_delay * (2 * np.pi * frequency)

# generate mic inputs
mic_array = []
for i in range(0, num_of_mics):
    mic_array.append(peak * np.sin((2 * np.pi * frequency * t) - i * phase_delay))

# Plot the mic inputs
plt.figure(figsize=(10, 4))
for i in range(0, num_of_mics):
    plt.plot(t, mic_array[i])
plt.title(f"Sine Tone at {frequency} Hz")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True)
# plt.show()


#solve for y not x dummybaka
# mic1x = peak * np.sin(2 * np.pi * frequency * t)
# mic2x = peak * np.sin((2 * np.pi * frequency * t) + 0.4579581128)
# delay = mic2x - mic1x
# print("mic1 : (%20d, -1), mic2 : (%20d, -1)" % (mic1x, mic2x))
# print("delay =" + str(delay))

## Sweep, undo, and estimate

#PARAMETERS
                # sweep parameters
angle_boundary = 60 #(degrees)
divisions = 12
#

sweep_powers = {} # (key : value); (angle : power)
sweep_angles = np.linspace(-angle_boundary, angle_boundary, divisions)


# for i in range(sweep_angles.len()):
#     sweep_angle = sweep_angles[i]
#     mic_delay_sweep = (dm * np.sin( (np.pi*sweep_angle)/180 ))/c
#     phase_delay_sweep = mic_delay_sweep * (2 * np.pi * frequency)

#     # calculate signals from current sweep theta
#     mic_array_sweep = [] # array of signals from each mic
#     for j in range(0, num_of_mics):
#         mic_array_sweep.append(peak * np.sin((2 * np.pi * frequency * t) - j * phase_delay_sweep))

#     # sample
#     sweep_samples = []
#     for k in range():
#         sweep_samples.append((mic_array_sweep[k], ))

# mics = np.array(mic_array)            # shape (8, n_samples)
sweep = np.arange(-60, 61, 1)          # candidate angles (deg)
power = []

for theta in sweep:
    time_delay = (dm * np.sin( (np.pi*theta)/180 ))/c
    
    phase_delay = time_delay * (2 * np.pi * frequency)
    # create array of signals received at each mic
    sweep_array = [] # array of signals from each mic
    for i in range(num_of_mics):
        sweep_array.append(peak * np.sin((2 * np.pi * frequency * t) - i * phase_delay))

    delay_samples = time_delay * fs # amt of samples that occur b/w each delay
    # create array of sample delays relative to mic 0
    relative_sample_delays = []
    for i in range(num_of_mics):
        relative_sample_delays.append(round(i * delay_samples)) #round to nearest whole sample

    # For negative angles the shifts come out negative (mic 7 hears it FIRST).
    # Subtract the smallest shift so they're all >= 0. This doesn't change how
    # the mics line up relative to each other, just where we start counting.
    smallest = min(relative_sample_delays)
    relative_sample_delays = [s - smallest for s in relative_sample_delays]

    


# for theta in scan:
#     tau = dm * np.sin(np.deg2rad(theta)) / c                 # per-mic delay for this guess
#     shifts = np.round(np.arange(num_of_mics) * tau * fs).astype(int)  # integer samples
#     out = np.zeros(mics.shape[1])
#     for i in range(num_of_mics):
#         out += np.roll(mics[i], -shifts[i])   # mic i arrives late by shifts[i]; pull it back
#     out /= num_of_mics
#     m = np.abs(shifts).max()
#     trimmed = out[m:len(out) - m]             # np.roll wraps around; cut the corrupted ends
#     power.append(np.mean(trimmed**2))

# power = np.array(power)
# estimate = scan[np.argmax(power)]
# error = estimate - source_angle



# n_samples = len(mic_array[0])               # how many samples each mic recorded

# candidate_angles = np.arange(-60, 61, 1)    # every guess we'll try: -60, -59, ..., 60 degrees
# powers = []                                 # will hold one loudness score per guess

# for guess_angle in candidate_angles:

#     # --- Step 1: how far apart in time would neighboring mics be IF the source were here? ---
#     # Same formula you used to make the mic signals: extra path length / speed of sound.
#     delay_seconds = dm * np.sin(np.deg2rad(guess_angle)) / c

#     # Convert that time into samples (how many sample-steps is that delay?).
#     # e.g. 10 degrees -> about 1.215 samples between neighboring mics
#     delay_samples = delay_seconds * fs

#     # --- Step 2: how many samples late is EACH mic, relative to mic 0? ---
#     # Mic i is i mic-spacings away, so it's i times as late.
#     # round() is the "integer delay" part: we can only shift by whole samples.
#     mic_shifts = []
#     for i in range(num_of_mics):
#         mic_shifts.append(round(i * delay_samples))
#     # e.g. at 10 degrees: [0, 1, 2, 4, 5, 6, 7, 9]

#     # For negative angles the shifts come out negative (mic 7 hears it FIRST).
#     # Subtract the smallest shift so they're all >= 0. This doesn't change how
#     # the mics line up relative to each other, just where we start counting.
#     smallest = min(mic_shifts)
#     mic_shifts = [s - smallest for s in mic_shifts]

#     # --- Step 3: line the mics up ---
#     # If mic i is late by mic_shifts[i] samples, then the sound mic 0 heard at
#     # sample 0 shows up in mic i at sample mic_shifts[i]. So to line them up,
#     # start reading mic i from sample mic_shifts[i].
#     #
#     # Every mic needs the same length window, and the most-shifted mic runs out
#     # of samples first, so the window is that much shorter.
#     usable_length = n_samples - max(mic_shifts)

#     summed = np.zeros(usable_length)        # empty signal to add the mics into
#     for i in range(num_of_mics):
#         start = mic_shifts[i]
#         aligned_mic = mic_array[i][start : start + usable_length]
#         summed += aligned_mic               # add this mic's lined-up signal to the pile

#     summed = summed / num_of_mics           # average instead of sum, so a perfect line-up has peak 1

#     # --- Step 4: score this guess by how loud the sum is ---
#     # Square every sample (so negative halves count too), then average.
#     # Perfect alignment of peak-1 sines -> power = 0.5. Misaligned -> less.
#     power = np.mean(summed**2)
#     powers.append(power)
