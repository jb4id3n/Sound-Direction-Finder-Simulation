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
source_angle = 30 
c = 343

                # tone parameters
fs = 48000 #sample rate (Hz)
# N = 10000 # number of samples to simulate
frequency = 1000 # tone frequency (Hz)
duration = 0.001 # seconds
peak = 1 # peak amplitude
#

# time vector
t = np.linspace(0, duration, int(fs*duration))

#calculate mic delay for given parameters
mic_delay = (dm * np.sin( (np.pi*30)/180 ))/c

# time delay -> phase (in rads)
phase = mic_delay * (2 * np.pi * frequency)
print(phase)

# generate mic inputs
mic1 = peak * np.sin(2 * np.pi * frequency * t)
mic2 = peak * np.sin((2 * np.pi * frequency * t) - phase)


#solve for y not x dummybaka
# mic1x = peak * np.sin(2 * np.pi * frequency * t)
# mic2x = peak * np.sin((2 * np.pi * frequency * t) + 0.4579581128)
# delay = mic2x - mic1x
# print("mic1 : (%20d, -1), mic2 : (%20d, -1)" % (mic1x, mic2x))
# print("delay =" + str(delay))


# Plot the waveform
plt.figure(figsize=(10, 4))
plt.plot(t, mic1)
plt.plot(t, mic2)
plt.title(f"Sine Tone at {frequency} Hz")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()




# # Create a tone to act as the transmitter signal
# t = np.arange(N)/fs # time vector
# f_tone = 0.02e6 # signal frequency

# # create signal with AWG Noise - (Additive White Gaussian)
# awgn = np.random.normal(0, 0.1, N) + 1j*np.random.normal(0, 0.1, N)
# s_tx = np.exp(2j * np.pi * f_tone * t) + awgn




