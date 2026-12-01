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
- Add magnitude to conflict plots (per 11/19/26 email)
- Focus on **row two**, and related papers
	- Maybe read papers which methods pull from (CAGrad)
	- What is an alternative (third) heuristic to optimize to find the weights (something other than the "row 3" heuristic)
	- Look at spreadsheet from 11/25 meeting
		- What could be **bin weight** and **bin gradient**
	- Can we combine sample weights / density with a method that considers **direction** to determine $w_i$
- **Row three**
	- Try to create a model that learns $w$ values
		- Save binned gradients from normal training to use as training data for $w$ model
		- Alternatively, training a tiny model per batch to find $w$
			- Until convergence, or some small maximum number of steps
			- Maybe see how long it takes to converge on average.
## Things to try:
- Inside sum implementations, weighted by density-based weight $\checkmark$
- Loss-based weighting (?)
- Zero-out conflicting gradient dimensions $\checkmark$

---
## Paper
- ...

---
## NASA
- ...