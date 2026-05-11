import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.animation import FuncAnimation, PillowWriter

# 1. Define the Quadratic Cost Function
def f(x):
    # Skewed quadratic so the distribution has to stretch and whiten the space
    return x[0]**2 + 4 * x[1]**2

# 2. Pure-NumPy CMA-ES Algorithm
def cmaes_history(start_pt, initial_sigma=1.0, iterations=25):
    N = 2  # Dimensions
    lam = 12  # Population size (lambda)
    mu = lam // 2  # Number of elites (mu)
    
    # Logarithmic weights for elites
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = weights / np.sum(weights)
    mu_eff = 1 / np.sum(weights**2)
    
    # Learning rates (simplified for 2D pedagogical visualization)
    cc = (4 + mu_eff/N) / (N+4 + 2*mu_eff/N)
    c1 = 2 / ((N+1.3)**2 + mu_eff)
    cmu = min(1 - c1, 2 * (mu_eff - 2 + 1/mu_eff) / ((N+2)**2 + mu_eff))
    
    # Initialization
    m = np.array(start_pt, dtype=float)
    sigma = initial_sigma
    C = np.eye(N)
    p_c = np.zeros(N)
    
    history = []
    
    for gen in range(iterations):
        # Eigendecomposition of C
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-8)) # Ensure positive
        
        # 1. SAMPLE: Generate lambda offspring
        samples = np.zeros((lam, N))
        for i in range(lam):
            z = np.random.randn(N)
            samples[i] = m + sigma * (B @ (D * z))
            
        # 2. EVALUATE & SELECT
        costs = np.array([f(x) for x in samples])
        sort_indices = np.argsort(costs)
        elites = samples[sort_indices[:mu]]
        
        # Save state for animation (before updating)
        history.append({
            'm': m.copy(),
            'C': C.copy(),
            'sigma': sigma,
            'samples': samples.copy()
        })
        
        # 3. UPDATE MEAN
        m_old = m.copy()
        m = np.sum(elites * weights[:, np.newaxis], axis=0)
        
        # 4. UPDATE EVOLUTION PATH (p_c) - Rank-1 Component
        # (Simplified path update omitting sigma adaptation path for clarity)
        p_c = (1 - cc) * p_c + np.sqrt(cc * (2 - cc) * mu_eff) * ((m - m_old) / sigma)
        
        # 5. UPDATE COVARIANCE (C) - Rank-1 and Rank-mu
        y = (elites - m_old) / sigma  # Normalized steps
        rank_mu_update = (y.T * weights) @ y
        rank_1_update = np.outer(p_c, p_c)
        
        C = (1 - c1 - cmu) * C + c1 * rank_1_update + cmu * rank_mu_update
        
        # Shrink step size slightly over time to ensure convergence
        sigma *= 0.9 

    return history

# 3. Setup the Plotting Environment for Slides
fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
ax.set_xlim(-4, 4)
ax.set_ylim(-3, 3)
ax.set_title("CMA-ES Optimization", fontsize=18, fontweight='bold', pad=15)
ax.set_xlabel("Parameter 1 (x)", fontsize=14)
ax.set_ylabel("Parameter 2 (y)", fontsize=14)

# Create background contour map
X, Y = np.meshgrid(np.linspace(-4, 4, 100), np.linspace(-3, 3, 100))
Z = X**2 + 4 * Y**2
levels = np.logspace(-0.5, 3, 15)
cmap = plt.cm.Blues_r
contour = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=0.8)
ax.contour(X, Y, Z, levels=levels, colors='white', alpha=0.3, linewidths=1)

# Plot the global minimum
ax.plot(0, 0, 'r*', markersize=15, label="Global Optimum", zorder=10)
ax.legend(loc='upper right', fontsize=12)

# Get optimization history
start_point = [-3.0, 2.0]
history = cmaes_history(start_point, initial_sigma=1.0, iterations=25)

# Variables to hold drawing objects
drawn_samples = None
drawn_ellipse = None
drawn_mean = None

# 4. Animation Functions
def init():
    return []

def animate(i):
    global drawn_samples, drawn_ellipse, drawn_mean
    
    # Freeze on last frame
    idx = min(i, len(history) - 1)
    state = history[idx]
    
    # Clear previous frame
    if drawn_samples: drawn_samples.remove()
    if drawn_ellipse: drawn_ellipse.remove()
    if drawn_mean: drawn_mean.remove()
    
    # Extract state
    m = state['m']
    C = state['C']
    sigma = state['sigma']
    samples = state['samples']
    
    # Draw Samples (Lambda population)
    drawn_samples, = ax.plot(samples[:, 0], samples[:, 1], 'o', 
                             color='#FDE047', markersize=6, markeredgecolor='black', zorder=4)
    
    # Calculate Ellipse geometry from Covariance Matrix
    w, v = np.linalg.eigh(C)
    # Use 2-sigma spread for visibility
    width = 2 * 2 * sigma * np.sqrt(np.maximum(w[0], 1e-8))
    height = 2 * 2 * sigma * np.sqrt(np.maximum(w[1], 1e-8))
    angle = np.degrees(np.arctan2(v[1, 0], v[0, 0]))
    
    # Draw Search Distribution (Covariance)
    drawn_ellipse = Ellipse(xy=m, width=width, height=height, angle=angle, 
                            edgecolor='#10B981', facecolor='#10B981', alpha=0.3, linewidth=2, zorder=3)
    ax.add_patch(drawn_ellipse)
    
    # Draw Mean
    drawn_mean, = ax.plot(m[0], m[1], 'o', color='#002c51', markersize=8, markeredgecolor='white', zorder=5)
    
    return [drawn_samples, drawn_ellipse, drawn_mean]

# 5. Generate and Save the GIF
total_frames = len(history) + 10  # Pause at the end
ani = FuncAnimation(fig, animate, init_func=init, frames=total_frames, interval=300, blit=True)

print("Generating GIF... This will take a few seconds.")
ani.save("cmaes_animation.gif", writer=PillowWriter(fps=3))
print("Saved successfully as 'cmaes_animation.gif'!")
