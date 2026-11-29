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

def free_field_sim(source_angle, dm = 0.05, num_of_mics = 8,
                   fs = 48000, frequency = 1000, duration = 0.1,
                   peak = 1.0, angle_boundary = 60, step_width = 1):
    """
    Run Free-Field Sim 
    Args:
        source_angle (int):     angle source originates from
        dm (float):             distance between mics (m)           = 0.05
        num_of_mics (int):      number of mics in linear array      = 8
        fs (int):               sample rate (Hz)                    = 48000 
        frequency (int):        input tone (Hz)                     = 1000
        duration (float):       length of sample (secs.)            = 0.1
        peak (float):           peak amplitude (V)                  = 1.0
        angle_boundary (int):   boundary of angles to survey (deg)  = 60
        step_width (int):       step size of sweep                  = 1
    Returns:
        estimated_angle (int): computed angle source originates from
        estimated_power (float): computed power from estimated_angle
    Raises: ...
    """
    # #PARAMETERS
    #                 # physical parameters
    # dm = 0.05 # dist b/w mics (meters)
    # # source_angle = 30 #(degrees)
    # c = 343 # speed of sound in air (m/s)
    # num_of_mics = 8

    #                 # tone parameters
    # fs = 48000 #sample rate (Hz)
    # # N = 10000 # number of samples to simulate
    # frequency = 1000 # tone frequency (Hz)
    # duration = 0.1 # seconds
    # peak = 1 # peak amplitude

    #                 # sweep parameters
    # angle_boundary = 60 #(degrees)
    # divisions = 12
    # #

    c = 343 # speed of sound in air (m/s)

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

    # # Plot the mic inputs
    # plt.figure(figsize=(10, 4))
    # for i in range(0, num_of_mics):
    #     plt.plot(t, mic_array[i])
    # plt.title(f"Sine Tone at {frequency} Hz")
    # plt.xlabel("Time (s)")
    # plt.ylabel("Amplitude")
    # plt.grid(True)
    # plt.show()

    #solve for y not x dummybaka
    # mic1x = peak * np.sin(2 * np.pi * frequency * t)
    # mic2x = peak * np.sin((2 * np.pi * frequency * t) + 0.4579581128)
    # delay = mic2x - mic1x
    # print("mic1 : (%20d, -1), mic2 : (%20d, -1)" % (mic1x, mic2x))
    # print("delay =" + str(delay))


    ## Sweep, undo, and estimate
    sweep_powers = {} # (key : value); (angle : power)
    amt_samples = len(mic_array[0])         # amt of samples recorded by each mic
    sweep = np.arange(-(angle_boundary), angle_boundary+1, step_width)           # candidate angles (deg)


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

        # Subtract the smallest shift to remove negative values
        smallest = min(relative_sample_delays)
        relative_sample_delays = [s - smallest for s in relative_sample_delays]

                # line mics up: undo delays and sum signals
        # amt of samples in each signal after making them all the same length
        signal_sample_length = amt_samples - max(relative_sample_delays) 
        sum = np.zeros(signal_sample_length)

        for i in range(num_of_mics):
            starting_sample = relative_sample_delays[i]
            aligned_mic = mic_array[i][starting_sample : starting_sample + signal_sample_length]
            sum += aligned_mic

        sum = sum/num_of_mics # take average to standardize scale

        power = np.mean(sum**2)
        sweep_powers[theta] = power

    estimated_angle = max(sweep_powers, key=sweep_powers.get)
    estimated_power = max(sweep_powers.values())

    return estimated_angle, estimated_power

    # print("Estimated Angle: %1d | Estimated Power: %.5f" %(estimated_angle, estimated_power))
    # keys = list(sweep_powers.keys())

# # plt.figure(figsize=(10, 4))
# plt.plot(np.arange(-60, 61, 1), keys)
# plt.title("Real vs. Estimated Source Angle")
# plt.xlabel("Source Angle")
# plt.ylabel("Estimated Angle")
# plt.grid(True)
# plt.show()

def main():
    #sweep all possible angles
    test = np.arange(-60, 61, 1)
    rate = 0
    for source_angle in test:
        estimated_angle, estimated_power = free_field_sim(source_angle)
        # print("Estimated Angle: %1d | Estimated Power: %.5f" %(estimated_angle, estimated_power))
        if (source_angle != estimated_angle):
            print(f"Source Angle: {source_angle} | Estimated Angle: {estimated_angle}")
            rate += 1

    error_rate = rate/len(test)
    print(f"error rate: {error_rate}")


    


main()




