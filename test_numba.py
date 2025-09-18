import numba
from numba import jit

print("Numba version:", numba.__version__)

@jit(nopython=True)
def test_list():
    pts = []
    pts.append([1, 2])   # Python list of list
    return pts

print(test_list())