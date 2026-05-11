import numpy as np
import matplotlib.pyplot as plt

# --- 1. THE BLACK-BOX OBJECTIVE FUNCTION ---
def rastrigin(x):
    """A classic non-convex optimization test function."""
    A = 10
    return A * len(x) + sum([(xi**2 - A * np.cos(2 * np.pi * xi)) for xi in x])

# --- 2. PURE MONTE CARLO (STUDENT IMPLEMENTATION) ---
def pure_monte_carlo(objective, bounds, num_samples=1000):
    """
    Generate N random samples, evaluate them, and return the best.
    """
    dim = len(bounds)
    best_cost = float('inf')
    best_solution = None
    
    # ==========================================
    # STUDENT TODO: 
    # 1. Generate `num_samples` random points within `bounds`
    # 2. Evaluate each point using the `objective` function
    # 3. Track and return the best point and its cost
    # ==========================================
    
    # Your code here...
    
    return best_solution, best_cost

# --- 3. CROSS-ENTROPY METHOD (STUDENT IMPLEMENTATION) ---
def cross_entropy_method(objective, bounds, pop_size=100, elite_frac=0.1, iterations=50):
    """
    Sample, Select Elites, and Update Distribution.
    """
    dim = len(bounds)
    num_elites = int(pop_size * elite_frac)
    
    # Initialize Mean at the center of the bounds, and a wide Covariance
    mean = np.mean(bounds, axis=1)
    std_dev = (np.array(bounds)[:, 1] - np.array(bounds)[:, 0]) / 2.0
    
    for i in range(iterations):
        # ==========================================
        # STUDENT TODO:
        # 1. Sample `pop_size` candidates from a Normal Distribution using `mean` and `std_dev`
        # 2. Evaluate all candidates
        # 3. Sort candidates by cost and select the top `num_elites`
        # 4. Update `mean` and `std_dev` to match the elites
        # ==========================================
        
        # Your code here...
        pass 
        
    return mean, objective(mean)

# --- 4. TESTING SCRIPT ---
if __name__ == "__main__":
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]
    
    print("Running Pure Monte Carlo...")
    pmc_sol, pmc_cost = pure_monte_carlo(rastrigin, bounds)
    print(f"PMC Best Cost: {pmc_cost:.4f} at {pmc_sol}\n")
    
    print("Running Cross-Entropy Method...")
    cem_sol, cem_cost = cross_entropy_method(rastrigin, bounds)
    print(f"CEM Best Cost: {cem_cost:.4f} at {cem_sol}")
