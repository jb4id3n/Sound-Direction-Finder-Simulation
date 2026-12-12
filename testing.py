import numpy as np
import matplotlib.pyplot as plt

#cr4eating a vec6tor
a = np.array([2,3,4,5])

my_list = [2,3,4,5]
a = np.asarray(my_list)

# row vector to column vector
a = a.reshape(-1, 1)

# matrix multiplication example
A = np.random.randn(3,10) # 3x10
B = np.arange(10) # 1D array of length 10
B = B.reshape(-1,1) # 10x1; convert to a column vector
C = A @ B # matrix multiply
print(C.shape) # 3x1
C = C.squeeze() # removes dimensions of size 1
print(C.shape) # 1D array of length 3, easier for plotting and other non-matrix Python code



