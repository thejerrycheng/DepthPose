# https://github.com/rail-berkeley/serl_franka_controllers/blob/1f140ef0d8e3fc443569c193d3ede1856e50d521/include/serl_franka_controllers/pseudo_inversion.h#L16
import numpy as np

def custom_pinv(M, damped=True):
    lambda_ = 0.1 if damped else 0.0 #originally it was 0.2, but it didn't work with this value
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    S = S / (S**2 + lambda_**2)
    return Vh.T @ np.diag(S) @ U.T
