import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true, y_pred):
        
        y_pred = np.clip(y_pred,1e-7, 1 - 1e-7)
        result = -np.mean(y_true * np.log(y_pred) + (1-y_true) * np.log(1-y_pred))
        return np.round(result,4)

    def categorical_cross_entropy(self , y_true , y_pred):
        y_pred = y_pred[np.arange(len(y_pred)),np.argmax(y_true,axis=1)] 
        res = -np.mean(np.log(np.clip(y_pred,1e-7, 1 - 1e-7))) 
        return np.round(res,4)