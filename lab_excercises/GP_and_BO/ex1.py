# ex1_gp_regression.py
import numpy as np
import matplotlib.pyplot as plt

# --- 1. THE KERNEL FUNCTION (STUDENT IMPLEMENTATION) ---
def rbf_kernel(X1, X2, length_scale=1.0, sigma_f=1.0):
    """
    Computes the Squared Exponential (RBF) Covariance Matrix.
    """
    # ==========================================
    # STUDENT TODO:
    # Implement the RBF kernel formula:
    # K(x, x') = sigma_f^2 * exp( - (x - x')^2 / (2 * length_scale^2) )
    # ==========================================
    
    # Your code here (Replace with actual matrix computation)
    return np.zeros((len(X1), len(X2))) 

# --- 2. THE POSTERIOR UPDATE (STUDENT IMPLEMENTATION) ---
def compute_posterior(X_star, X_train, Y_train, length_scale=1.0, sigma_f=1.0, sigma_noise=1e-4):
    """
    Calculates the posterior mean and covariance given training data.
    """
    # ==========================================
    # STUDENT TODO:
    # 1. Compute K = K(X_train, X_train) + noise variance
    # 2. Compute K_s = K(X_train, X_star)
    # 3. Compute K_ss = K(X_star, X_star)
    # 4. Calculate posterior mean: mu* = K_s.T @ inv(K) @ Y_train
    # 5. Calculate posterior cov: Sigma* = K_ss - K_s.T @ inv(K) @ K_s
    # ==========================================
    
    mu_star = np.zeros(len(X_star))
    cov_star = np.eye(len(X_star))
    
    return mu_star.flatten(), cov_star

# --- 3. TESTING & VISUALIZATION ---
if __name__ == "__main__":
    # Unknown ground truth function
    def true_function(x):
        return np.sin(3 * x) * np.cos(x)

    # 1. Training Data (3 points)
    X_train = np.array([[-1.0], [0.5], [2.0]])
    Y_train = true_function(X_train)

    # 2. Test Points (High resolution grid)
    X_star = np.linspace(-3, 3, 100).reshape(-1, 1)

    # 3. Get Posterior
    mu_star, cov_star = compute_posterior(X_star, X_train, Y_train, length_scale=0.5)
    std_star = np.sqrt(np.diag(cov_star))

    # 4. Plot
    plt.figure(figsize=(10, 5))
    plt.plot(X_star, true_function(X_star), 'k--', label='True Function')
    plt.plot(X_train, Y_train, 'ro', markersize=8, label='Observations')
    plt.plot(X_star, mu_star, 'b-', label='GP Mean Prediction')
    plt.fill_between(X_star.flatten(), mu_star - 2*std_star, mu_star + 2*std_star, 
                     color='blue', alpha=0.2, label='95% Confidence (2 Std Dev)')
    
    plt.title("Gaussian Process Regression")
    plt.legend()
    plt.show()
