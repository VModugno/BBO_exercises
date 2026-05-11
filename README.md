# Robotics & AI Optimization Masterclass: Labs & Visualizations

Welcome to the code repository for the module on **Black-Box Optimization, Gaussian Processes, and Bayesian Optimization**. 

This repository contains the visualization scripts and hands-on laboratory exercises for the course. *(Note: The interactive lecture slides and theoretical materials are hosted separately).*

---

## 📁 Repository Structure

### 1. 🎬 Visualizations & Animations (Python Scripts)
Standalone scripts that generate educational GIFs to visualize how these algorithms search a 2D landscape:
* `nelder_mead_animation.py`: Visualizes the expanding, contracting, and shrinking simplex.
* `direct_animation.py`: Visualizes the deterministic, exponential trisection of the search space.
* `cmaes_animation.py`: Visualizes the search distribution (ellipse) moving and stretching to map the inverse Hessian of a narrow valley.
* `direct_algorithm.tex`: LaTeX source code for the formal DIRECT algorithm pseudocode.

### 2. 💻 Laboratory Exercises (Python Scripts)
Self-contained coding labs designed to transition your understanding from pure theory to functional robotics prototyping.

#### Module A: Heuristic Black-Box Optimization
* `ex1_rastrigin.py`: Implementing **Pure Monte Carlo** and the **Cross-Entropy Method (CEM)** from scratch to escape local minima.
* `ex2_ik.py`: Solving robotic **Inverse Kinematics (IK)** for a 3-DOF arm using Nelder-Mead and distance-based cost functions (no Jacobians required!).

#### Module B: Gaussian Processes & Bayesian Optimization
* `ex1_gp_regression.py`: Building a **Gaussian Process** from scratch using the Squared Exponential (RBF) kernel and exact Bayesian conditioning.
* `ex2_bayes_opt.py`: Implementing the **Lower Confidence Bound (LCB)** acquisition function to balance exploration and exploitation.
* `ex3_robot_pd_tuning.py`: Applying Bayesian Optimization to automatically tune the $K_p$ and $K_d$ gains of a simulated non-linear robotic pendulum using the ITAE cost metric.

---

## 🛠️ Environment Setup

To ensure all laboratory scripts and animation generators run smoothly, please use **Conda** to manage your environment.

### 1. Create the Conda Environment
Open your terminal and create a new environment for the course:
```bash
conda create -n blackbox_labs python=3.10 -y
