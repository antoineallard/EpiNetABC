import numpy as np

array = np.random.rand(3, 3)
print(array)
vect = np.array([1, 1, 0], dtype=bool)
print(vect.dtype)

print(array[vect, :])
