# ex2_bayes_opt.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

# --- 1. EXPENSIVE OBJECTIVE FUNCTION ---
def objective(x):
    # Highly multimodal landscape
    return (x - 2) * np.sin(x * 3) + 2

# --- 2. ACQUISITION FUNCTION (STUDENT IMPLEMENTATION) ---
def lower_confidence_bound(x_grid, gp, beta=2.0):
    """
    Computes the LCB utility for every point in the grid.
    """
    # ==========================================
    # STUDENT TODO:
    # 1. Ask the GP to predict the mean and standard deviation for x_grid
    # 2. Calculate LCB = mean - beta * standard_deviation
    # 3. Return the LCB values
    # ==========================================
    
    # Your code here
    return np.zeros(len(x_grid))

# --- 3. BAYESIAN OPTIMIZATION LOOP ---
if __name__ == "__main__":
    bounds = np.array([[0, 6]])
    x_grid = np.linspace(bounds[0, 0], bounds[0, 1], 1000).reshape(-1, 1)
    
    # Initial random sample
    X_train = np.array([[1.0], [5.0]])
    Y_train = objective(X_train)
    
    # Setup GP
    kernel = C(1.0) * RBF(length_scale=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-5, n_restarts_optimizer=10)
    
    iterations = 5
    for i in range(iterations):
        # 1. Fit GP to current data
        gp.fit(X_train, Y_train)
        
        # 2. Evaluate Acquisition Function
        lcb_values = lower_confidence_bound(x_grid, gp, beta=1.96)
        
        # 3. Find next query point (minimum of LCB)
        next_idx = np.argmin(lcb_values)
        X_next = x_grid[next_idx].reshape(1, -1)
        Y_next = objective(X_next)
        
        # 4. Add to dataset
        X_train = np.vstack((X_train, X_next))
        Y_train = np.vstack((Y_train, Y_next))
        
        print(f"Iteration {i+1}: Sampled x = {X_next[0][0]:.3f}, cost = {Y_next[0][0]:.3f}")
