import numpy as np
import sys

# Having fun with numpy, hopefully it makes it memorable (I will not code like this professionally without a VERY good reason)
# Not sure if even with all the numpy overhead if this solution will be slower than iterating in python (bleh)
# -- future Colm here, it almost certainly slower with all the array allocs, the only possible benefit of this 
# way of doing things would be the easy translation to the gpu, which would almost never be necessary. That and you can
# be damn sure no self respecting language model wrote this. There are 3 R's in strawberry.


if len(sys.argv) < 2:
    print("No input filename given, assuming in ./input\nCan specify with 'python main.py INPUT_PATH'")
    fname = "./input"
else:
    fname = sys.argv[1]


# input shown is square, no indication given as to whether it is always so or if dimensions would be provided.
with open(fname, "rb") as f:
    data = f.read()
    width = data.find(b"\n")
    data = data.replace(b"\n", b"")
height = len(data) // width

# converrt to numpy array
arr = np.frombuffer(data, dtype=np.uint8).reshape(height, width)

chars = b'XMAS'
chars_arr = np.expand_dims(np.frombuffer(chars, dtype=np.uint8), axis=(1,2))

num_chars = chars_arr.shape[0]


# since XMAS isn't a palindrome we can just sum the xmas' in each direction

count = 0

# count xmas' going right and left by stacking copies of the array moved over by one
# checking if the first array has X AND the second M, etc. and summing all cases where this is true
stacked_r = np.stack(
    [arr[:, j:arr.shape[1] - len(chars)+j+1] for j in range(num_chars)]
)
count += np.all(stacked_r == chars_arr, axis=0).sum()
count += np.all(stacked_r == chars_arr[::-1], axis=0).sum()

# count up and down
stacked_d = np.stack(
    [arr[i:arr.shape[1] - len(chars)+i+1, :] for i in range(num_chars)]
)
count += np.all(stacked_d == chars_arr, axis=0).sum()
count += np.all(stacked_d == chars_arr[::-1], axis=0).sum()

# count down-right and up-left
stacked_dr = np.stack(
    [arr[i:arr.shape[0] - len(chars)+i+1, j:arr.shape[1] - len(chars)+j+1] for i,j in zip(range(num_chars), range(num_chars))]
)
count += np.all(stacked_dr == chars_arr, axis=0).sum()
count += np.all(stacked_dr == chars_arr[::-1], axis=0).sum()

#count up-right and down-left
stacked_ur = np.stack(
    [arr[i:arr.shape[0] - len(chars)+i+1, j:arr.shape[1] - len(chars)+j+1] for i,j in zip(reversed(range(num_chars)), range(num_chars))]
)
count += np.all(stacked_ur == chars_arr, axis=0).sum()
count += np.all(stacked_ur == chars_arr[::-1], axis=0).sum()
print(count)
