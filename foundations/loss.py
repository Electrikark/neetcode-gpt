import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: add a small epsilon (1e-7) to y_pred to avoid log(0)
        # return round(your_answer, 4)
        answer=[]
        for i,pred in enumerate(y_pred):
            pred+=10**(-7)
            L=(y_true[i]*np.log(pred)+(1-y_true[i])*np.log(1-pred))
            answer.append(L)
        return round((sum(answer)/-(len(answer))),4)
        return len(answer)
    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: add a small epsilon (1e-7) to y_pred to avoid log(0)
        # return round(your_answer, 4)
        # 
        answer=[]
        
        # for true values
        for i,item in enumerate(y_true):
            array=[]
            print(i,item)
            for l,value in enumerate(item):
                y_pred[i][l]+=10**(-7) #epsilon
                L=y_true[i][l]*np.log(y_pred[i][l])
                array.append(L)
            answer.append(sum(array))
            print(array)
        return round(sum(answer)/-len(answer),4)
        # return answer
        pass
