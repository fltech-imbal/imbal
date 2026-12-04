# 12/1/26

## Thesis 

- Thought: using weights of samples to determine magnitude of each conflict-reduced class gradient before summing to produce final conflict-reduced gradient?
- What are desirable "bin-level" weights 
	- Loss-based weighting of bins
		- Lowest loss gets fixed "1" weight, other bins get higher weight proportionally to lowest loss
	- Can we "spread out the pain"?

$$
\begin{array}{l}
\underset{g'}{\arg\max}\frac{1}{N}\sum_i^N\cos(g',g_i), \\

\text{s.t.} ~~ \forall i, \cos(g', g_i)\ge0
\end{array}
$$

| Method                     | Considerations                                          |
| -------------------------- | ------------------------------------------------------- |
| November paper             | direction (through orthogonal projection), no magnitude |
| $w_i \cdot g_i$            | changing magnitude in order to change the direction     |
| $\max \sum_i\cos(g', g_i)$ | only direction, no magnitude                            |
## TODO:
- **Row three**
	- Try to create a model that learns $w$ values
		- Save binned gradients from normal training to use as training data for $w$ model
- New mini-model loss: Minimize $\theta^2$ between $g'$ and all $g_i$
- Switch from label-based binning to clustering

# Top priority
- Add magnitude to conflict plots (per 11/19/26 email, use right y-axis with different scale) $\checkmark$
	- Also, plot $w_i$ from mini model $\checkmark$
- **Focus on row two, and related papers**
	- Maybe read papers which methods pull from (CAGrad)
	- What is an alternative (third) heuristic to optimize to find the weights (something other than the "row 3" heuristic)
	- Look at spreadsheet from 11/25 meeting
		- What could be **bin weight** and **bin gradient**
	- Can we combine sample weights / density with a method that considers **direction** to determine $w_i$

Dimensions:
- Previous paper (row 1) vs row2? (11/26 email,  sample-weighted bin gradient) vs row 3 (mini model with cos, or with $\theta^2$)
- Label vs. cluster-based binning
- With spare time
	- sample weights in row 3 method
	- number of bins
	- General $g'$ model
## Things to try
- Loss-based weighting (?)

---
## Paper
- Edit Figure 8 description to clarify that features could be used for common, more general samples. But in this case, these same features result in high error (the features may not be used well/properly in these samples) $\checkmark$

---
## NASA
- ...


---

# 12/3/26

## Thesis 

- Thought: using weights of samples to determine magnitude of each conflict-reduced class gradient before summing to produce final conflict-reduced gradient?
- What are desirable "bin-level" weights 
	- Loss-based weighting of bins
		- Lowest loss gets fixed "1" weight, other bins get higher weight proportionally to lowest loss
	- Can we "spread out the pain"?

$$
\begin{array}{l}
\underset{g'}{\arg\max}\frac{1}{N}\sum_i^N\cos(g',g_i), \\

\text{s.t.} ~~ \forall i, \cos(g', g_i)\ge0
\end{array}
$$

| Method                     | Considerations                                          |
| -------------------------- | ------------------------------------------------------- |
| November paper             | direction (through orthogonal projection), no magnitude |
| $w_i \cdot g_i$            | changing magnitude in order to change the direction     |
| $\max \sum_i\cos(g', g_i)$ | only direction, no magnitude                            |
## TODO:
- **Row three**
	- Try to create a model that learns $w$ values
		- Save binned gradients from normal training to use as training data for $w$ model
- New mini-model loss: Minimize $\theta^2$ between $g'$ and all $g_i$
- Switch from label-based binning to clustering

# Top priority
- Do the magnitudes of g (original gradient) and g' (weighted sum of bin gs * bin count) differ a lot?
- **Focus on row two, and related papers**
	- Maybe read papers which methods pull from (CAGrad)
	- What is an alternative (third) heuristic to optimize to find the weights (something other than the "row 3" heuristic)
	- Look at spreadsheet from 11/25 meeting
		- What could be **bin weight** and **bin gradient**
	- Can we combine sample weights / density with a method that considers **direction** to determine $w_i$

Dimensions:
- Previous paper (row 1) vs row2? (11/26 email,  sample-weighted bin gradient) vs row 3 (mini model with cos, or with $\theta^2$)
- Label vs. cluster-based binning
- With spare time
	- sample weights in row 3 method
	- number of bins
	- General $g'$ model
## Things to try
- Loss-based weighting (?)

---
## Paper
- ...

---
## NASA
- ...
