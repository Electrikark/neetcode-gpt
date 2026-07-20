import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        b=z-np.max(z)
        expo=np.exp(b)
        sum_=np.sum(expo)
        return np.round(expo/sum_,4)