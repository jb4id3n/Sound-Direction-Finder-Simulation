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

# %matplotlib inline

sample_rate = 1e6
N = 10000 # number of samples to simulate

# Create a tone to act as the transmitter signal
t = np.arange(N)/sample_rate # time vector
f_tone = 0.002e6 # signal frequency

# create signal with AWG Noise - (Additive White Gaussian)
awgn = np.random.normal(0, 0.1, N) + 1j*np.random.normal(0, 0.1, N)
s_tx = np.exp(2j * np.pi * f_tone * t) + awgn

plt.plot(s_tx[:400].imag);
plt.title("Noisy Signal tone")
plt.xlabel("seconds")
plt.ylabel("amplitude");