# Bayesian Optimization Labs

This lab session transitions from pure heuristics to probabilistically modeled search using Gaussian Processes. We will start by deriving a GP from scratch, move to utilizing `scikit-learn` for decision loops, and culminate in tuning physical robotic controllers.

## 🛠️ Environment Update
Make sure your Conda environment is active. We need to install `scikit-learn` for the GP regressors.
```bash
conda activate blackbox_labs
conda install scikit-learn -y
```

## 💻 Laboratory Exercises

### Exercise 1: GP Math from Scratch (`ex1_gp_regression.py`)
**Task:** Implement the Squared Exponential Kernel and the Bayesian update rules to compute a posterior distribution. This demonstrates how a GP maps uncertainty across a function.

**To Run:**
```bash
python ex1_gp_regression.py
```

### Exercise 2: The Acquisition Loop (`ex2_bayes_opt.py`)
**Task:** You are provided with an expensive, highly non-convex function. You must implement the **Lower Confidence Bound (LCB)** acquisition function to guide the GP to sample points that balance exploitation (low predicted mean) and exploration (high predicted uncertainty).

**To Run:**
```bash
python ex2_bayes_opt.py
```

### Exercise 3: Data-Driven PD Tuning (`ex3_robot_pd_tuning.py`)
**Task:** Tuning $K_p$ and $K_d$ manually on hardware takes hours. Here, we simulate a 1-DOF robotic pendulum. You must formulate an error metric (like ITAE) and use your BO loop to find the optimal gains in fewer than 15 experimental runs. 

**To Run:**
```bash
python ex3_robot_pd_tuning.py
```

---

## 🧠 Key Takeaways
By the end of these exercises, you will understand how to build a probabilistic surrogate model of a Black-Box function and how to mathematically define the trade-off between exploring unknown regions and exploiting known good regions to minimize expensive hardware trials.
