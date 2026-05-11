import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter

# 1. Define the Quadratic Cost Function (Same as Nelder-Mead)
def f(x):
    return x[0]**2 + 4 * x[1]**2

# 2. Rectangle Class for DIRECT
class Rect:
    def __init__(self, bounds):
        self.bounds = bounds  # ((xmin, xmax), (ymin, ymax))
        self.cx = (bounds[0][0] + bounds[0][1]) / 2.0
        self.cy = (bounds[1][0] + bounds[1][1]) / 2.0
        self.f_val = f([self.cx, self.cy])
        # Use the longest side to define "size" for grouping
        self.size = max(bounds[0][1] - bounds[0][0], bounds[1][1] - bounds[1][0])

# 3. Simplified DIRECT Algorithm
def direct_history(initial_bounds, iterations=8):
    # DIRECT branches exponentially, so we only need ~8 iterations to fill the screen
    rects = [Rect(initial_bounds)]
    history = [list(rects)]
    
    for _ in range(iterations):
        # Step A: Identify "Potentially Optimal" boxes
        # (Simplified: group by size, pick the one with the lowest cost in each group)
        groups = {}
        for r in rects:
            s = round(r.size, 5) # Round to handle float precision
            if s not in groups or r.f_val < groups[s].f_val:
                groups[s] = r
                
        to_split = list(groups.values())
        new_rects = []
        
        # Step B: Divide the optimal boxes
        for r in rects:
            if r not in to_split:
                new_rects.append(r)
            else:
                # Trisect along the longest dimension
                dx = r.bounds[0][1] - r.bounds[0][0]
                dy = r.bounds[1][1] - r.bounds[1][0]
                
                if dx >= dy:
                    # Split horizontally (3 vertical slices)
                    w = dx / 3.0
                    x0, x1 = r.bounds[0]
                    y_bounds = r.bounds[1]
                    new_rects.extend([
                        Rect(((x0, x0+w), y_bounds)),
                        Rect(((x0+w, x0+2*w), y_bounds)),
                        Rect(((x0+2*w, x1), y_bounds))
                    ])
                else:
                    # Split vertically (3 horizontal slices)
                    h = dy / 3.0
                    x_bounds = r.bounds[0]
                    y0, y1 = r.bounds[1]
                    new_rects.extend([
                        Rect((x_bounds, (y0, y0+h))),
                        Rect((x_bounds, (y0+h, y0+2*h))),
                        Rect((x_bounds, (y0+2*h, y1)))
                    ])
                    
        rects = new_rects
        history.append(list(rects))
        
    return history

# 4. Setup the Plotting Environment for Slides
fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
ax.set_xlim(-4, 4)
ax.set_ylim(-3, 3)
ax.set_title("DIRECT (Dividing Rectangles) Optimization", fontsize=18, fontweight='bold', pad=15)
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
initial_space = ((-4.0, 4.0), (-3.0, 3.0))
history = direct_history(initial_space, iterations=9)

# Variables to keep track of drawn elements so we can clear them each frame
drawn_patches = []
drawn_centers = None

# 5. Animation Functions
def init():
    return []

def animate(i):
    global drawn_patches, drawn_centers
    
    # If we are at the end, pause on the final frame before looping
    idx = min(i, len(history) - 1)
    current_rects = history[idx]
    
    # Clear previous frame's rectangles and dots
    for p in drawn_patches:
        p.remove()
    drawn_patches.clear()
    
    if drawn_centers:
        drawn_centers.remove()
        
    # Draw new rectangles
    cx_list, cy_list = [], []
    for r in current_rects:
        width = r.bounds[0][1] - r.bounds[0][0]
        height = r.bounds[1][1] - r.bounds[1][0]
        rect_patch = patches.Rectangle(
            (r.bounds[0][0], r.bounds[1][0]), 
            width, height, 
            linewidth=1.5, edgecolor='#10B981', facecolor='none', alpha=0.8
        )
        ax.add_patch(rect_patch)
        drawn_patches.append(rect_patch)
        
        # Collect centers
        cx_list.append(r.cx)
        cy_list.append(r.cy)
        
    # Draw centers
    drawn_centers, = ax.plot(cx_list, cy_list, 'o', color='#FDE047', markersize=4, markeredgecolor='black', zorder=5)
    
    return drawn_patches + [drawn_centers]

# 6. Generate and Save the GIF
# Extra frames at the end to freeze on the final dense grid
total_frames = len(history) + 8 
ani = FuncAnimation(fig, animate, init_func=init, frames=total_frames, interval=600, blit=True)

print("Generating GIF... This will take a few seconds.")
ani.save("direct_animation.gif", writer=PillowWriter(fps=1.5))
print("Saved successfully as 'direct_animation.gif'!")
