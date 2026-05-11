import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# 1. Define the Quadratic Cost Function
def f(x):
    # Skewed quadratic so the simplex has to stretch and turn
    return x[0]**2 + 4 * x[1]**2

# 2. Nelder-Mead Algorithm (Yielding history for animation)
def nelder_mead_history(start_pt, iterations=25):
    # Standard Nelder-Mead parameters
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    
    # Initialize simplex (triangle in 2D)
    simplex = [start_pt, start_pt + np.array([1.5, 0]), start_pt + np.array([0, 1.5])]
    history = [np.array(simplex)]
    
    for _ in range(iterations):
        # Sort simplex vertices by function value
        simplex.sort(key=f)
        
        # Calculate centroid of the best 2 points
        centroid = np.mean(simplex[:-1], axis=0)
        worst = simplex[-1]
        
        # Reflection
        xr = centroid + alpha * (centroid - worst)
        
        if f(simplex[0]) <= f(xr) < f(simplex[1]):
            simplex[-1] = xr
        elif f(xr) < f(simplex[0]):
            # Expansion
            xe = centroid + gamma * (xr - centroid)
            if f(xe) < f(xr):
                simplex[-1] = xe
            else:
                simplex[-1] = xr
        else:
            # Contraction
            if f(xr) < f(worst):
                xc = centroid + rho * (xr - centroid)
                if f(xc) < f(xr):
                    simplex[-1] = xc
                else:
                    # Shrink
                    simplex[1] = simplex[0] + sigma * (simplex[1] - simplex[0])
                    simplex[2] = simplex[0] + sigma * (simplex[2] - simplex[0])
            else:
                xc = centroid + rho * (worst - centroid)
                if f(xc) < f(worst):
                    simplex[-1] = xc
                else:
                    # Shrink
                    simplex[1] = simplex[0] + sigma * (simplex[1] - simplex[0])
                    simplex[2] = simplex[0] + sigma * (simplex[2] - simplex[0])
                    
        history.append(np.array(simplex))
        
    return history

# 3. Setup the Plotting Environment for Slides
fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
ax.set_xlim(-4, 4)
ax.set_ylim(-3, 3)
ax.set_title("Nelder-Mead (Simplex) Optimization", fontsize=18, fontweight='bold', pad=15)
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
ax.plot(0, 0, 'r*', markersize=15, label="Global Optimum")
ax.legend(loc='upper right', fontsize=12)

# Initialize the triangle plot element
# We add the first point to the end to close the triangle loop
triangle_line, = ax.plot([], [], 'o-', color='#10B981', linewidth=3, markersize=8, markeredgecolor='black')

# Get optimization history
start_point = np.array([-3.0, 2.0])
history = nelder_mead_history(start_point, iterations=25)

# 4. Animation Functions
def init():
    triangle_line.set_data([], [])
    return triangle_line,

def animate(i):
    # If we are at the end, pause on the final frame before looping
    idx = min(i, len(history) - 1)
    current_simplex = history[idx]
    
    # Close the triangle for plotting (A -> B -> C -> A)
    plot_x = [current_simplex[0][0], current_simplex[1][0], current_simplex[2][0], current_simplex[0][0]]
    plot_y = [current_simplex[0][1], current_simplex[1][1], current_simplex[2][1], current_simplex[0][1]]
    
    triangle_line.set_data(plot_x, plot_y)
    return triangle_line,

# 5. Generate and Save the GIF
# We ask for extra frames to create a pause at the end of the animation
total_frames = len(history) + 10 
ani = FuncAnimation(fig, animate, init_func=init, frames=total_frames, interval=300, blit=True)

print("Generating GIF... This will take a few seconds.")
# Save using Pillow (built into matplotlib, no extra installs needed)
ani.save("nelder_mead_animation.gif", writer=PillowWriter(fps=3))
print("Saved successfully as 'nelder_mead_animation.gif'!")
