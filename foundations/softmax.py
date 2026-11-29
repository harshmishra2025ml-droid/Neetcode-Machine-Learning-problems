import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z):
        output = np.exp((z-np.max(z)))
        return np.round(output/np.sum(output), 4)