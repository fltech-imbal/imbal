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
- Do the magnitudes of g (original gradient) and g' (weighted sum of bin gs * bin count) differ a lot? $\checkmark$
```
tf.Tensor(1.1544604, shape=(), dtype=float32) tf.Tensor(5.327531, shape=(), dtype=float32)
tf.Tensor(1.3229932, shape=(), dtype=float32) tf.Tensor(5.234365, shape=(), dtype=float32)
tf.Tensor(1.2937046, shape=(), dtype=float32) tf.Tensor(5.1848564, shape=(), dtype=float32)
tf.Tensor(1.3246806, shape=(), dtype=float32) tf.Tensor(5.29319, shape=(), dtype=float32)
tf.Tensor(1.406819, shape=(), dtype=float32) tf.Tensor(5.4461813, shape=(), dtype=float32)
tf.Tensor(1.5513319, shape=(), dtype=float32) tf.Tensor(5.608426, shape=(), dtype=float32)
tf.Tensor(1.6599963, shape=(), dtype=float32) tf.Tensor(5.6983995, shape=(), dtype=float32)
tf.Tensor(1.665396, shape=(), dtype=float32) tf.Tensor(5.771486, shape=(), dtype=float32)
Epoch 1/10000, Training Loss: 12.368636, Validation Loss: 12.112300
tf.Tensor(1.7445959, shape=(), dtype=float32) tf.Tensor(5.9213896, shape=(), dtype=float32)
tf.Tensor(1.7672094, shape=(), dtype=float32) tf.Tensor(6.0219307, shape=(), dtype=float32)
tf.Tensor(1.9230613, shape=(), dtype=float32) tf.Tensor(6.1835747, shape=(), dtype=float32)
tf.Tensor(2.0252512, shape=(), dtype=float32) tf.Tensor(6.3247004, shape=(), dtype=float32)
tf.Tensor(2.0980968, shape=(), dtype=float32) tf.Tensor(6.485156, shape=(), dtype=float32)
tf.Tensor(2.1171029, shape=(), dtype=float32) tf.Tensor(6.629335, shape=(), dtype=float32)
tf.Tensor(2.2253306, shape=(), dtype=float32) tf.Tensor(6.8086104, shape=(), dtype=float32)
tf.Tensor(2.292046, shape=(), dtype=float32) tf.Tensor(7.0397787, shape=(), dtype=float32)
Epoch 2/10000, Training Loss: 11.995884, Validation Loss: 11.575554
tf.Tensor(2.3541758, shape=(), dtype=float32) tf.Tensor(7.322179, shape=(), dtype=float32)
tf.Tensor(2.4805806, shape=(), dtype=float32) tf.Tensor(7.66319, shape=(), dtype=float32)
tf.Tensor(2.5886645, shape=(), dtype=float32) tf.Tensor(8.019176, shape=(), dtype=float32)
tf.Tensor(2.632392, shape=(), dtype=float32) tf.Tensor(8.4244995, shape=(), dtype=float32)
tf.Tensor(2.7277052, shape=(), dtype=float32) tf.Tensor(8.826315, shape=(), dtype=float32)
tf.Tensor(2.8360512, shape=(), dtype=float32) tf.Tensor(9.341478, shape=(), dtype=float32)
tf.Tensor(2.8827415, shape=(), dtype=float32) tf.Tensor(9.987648, shape=(), dtype=float32)
tf.Tensor(3.0342395, shape=(), dtype=float32) tf.Tensor(10.652778, shape=(), dtype=float32)
Epoch 3/10000, Training Loss: 11.256647, Validation Loss: 10.477418
tf.Tensor(3.129432, shape=(), dtype=float32) tf.Tensor(11.222991, shape=(), dtype=float32)
tf.Tensor(3.2733078, shape=(), dtype=float32) tf.Tensor(11.798117, shape=(), dtype=float32)
tf.Tensor(3.4320638, shape=(), dtype=float32) tf.Tensor(12.243324, shape=(), dtype=float32)
tf.Tensor(3.4968758, shape=(), dtype=float32) tf.Tensor(12.832471, shape=(), dtype=float32)
tf.Tensor(3.6265552, shape=(), dtype=float32) tf.Tensor(13.418707, shape=(), dtype=float32)
tf.Tensor(3.8042321, shape=(), dtype=float32) tf.Tensor(14.067651, shape=(), dtype=float32)
tf.Tensor(3.945608, shape=(), dtype=float32) tf.Tensor(14.864415, shape=(), dtype=float32)
tf.Tensor(4.158556, shape=(), dtype=float32) tf.Tensor(15.661078, shape=(), dtype=float32)
Epoch 4/10000, Training Loss: 9.759416, Validation Loss: 8.397055                 
tf.Tensor(4.2494574, shape=(), dtype=float32) tf.Tensor(16.46708, shape=(), dtype=float32)
tf.Tensor(4.3525934, shape=(), dtype=float32) tf.Tensor(17.276691, shape=(), dtype=float32)
tf.Tensor(4.231729, shape=(), dtype=float32) tf.Tensor(18.10261, shape=(), dtype=float32)
tf.Tensor(4.2679133, shape=(), dtype=float32) tf.Tensor(18.966082, shape=(), dtype=float32)
tf.Tensor(4.2448773, shape=(), dtype=float32) tf.Tensor(19.78127, shape=(), dtype=float32)
tf.Tensor(4.180283, shape=(), dtype=float32) tf.Tensor(20.321306, shape=(), dtype=float32)
tf.Tensor(3.8144355, shape=(), dtype=float32) tf.Tensor(21.093435, shape=(), dtype=float32)
tf.Tensor(3.2892172, shape=(), dtype=float32) tf.Tensor(21.656603, shape=(), dtype=float32)
Epoch 5/10000, Training Loss: 7.130991, Validation Loss: 5.122536
```

**Question:** When combining gradient across samples, do we use the sum or the mean? My intuition is mean, but we have been saying sum, and these things produce different results. Also, if mean, mean per bin or divide by total?

- **Focus on row two, and related papers**
	- Maybe read papers which methods pull from (CAGrad)
	- What is an alternative (third) heuristic to optimize to find the weights (something other than the "row 3" heuristic)
	- Look at spreadsheet from 11/25 meeting
		- What could be **bin weight** and **bin gradient**
	- Can we combine sample weights / density with a method that considers **direction** to determine $w_i$

Dimensions:
- Nov paper methods with reciprocal sample weights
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

---
# 12/4/26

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
- New mini-model loss: Minimize $\theta^2$ between $g'$ and all $g_i$ $\checkmark$
- Switch from label-based binning to clustering $\checkmark$

# Top priority

- Mini-model loss function $\checkmark$
	- Doubling checking on the tiny network: $\checkmark$
		- Custom layer with no input $\checkmark$
		- Sigmoid is used to ensure w_k is between 0 and 1 $\checkmark$
		- W_k's sum to 1 via linear normalization: w_k / sum_k w_k $\checkmark$
		- Loss = sum_k h( cos(g', g_k) ) (!!!) $\checkmark$
			- mean of -log, not -log of mean $\checkmark$
		- where h() is a nonlinear function that maps \[-1, 1] to \[large, 0] $\checkmark$
		- And g' = sum_k w_k g_k $\checkmark$
	- **After some runs, are there still negatives? Look at the cosine similarities, draw those cases... and see if there is a better solution? Can we make a loss function that better enforces that situation?** $\checkmark$

- **Focus on row two, and related papers**
	- Maybe read papers which methods pull from (CAGrad)
	- What is an alternative (third) heuristic to optimize to find the weights (something other than the "row 3" heuristic)
	- Look at spreadsheet from 11/25 meeting
		- What could be **bin weight** and **bin gradient**
	- Can we combine sample weights / density with a method that considers **direction** to determine $w_i$

Dimensions:
- Previous paper (row 1) vs row2? (11/26 email,  sample-weighted bin gradient) vs row 3 (mini model with cos, or with $\theta^2$) $\checkmark$
- Label vs. cluster-based binning $\checkmark$
- With spare time
	- sample weights in row 3 method
	- number of bins
	- General $g'$ model
## Things to try
- Loss-based weighting (?, doesn't work for k-means clustering)

---
## Paper
- ...

---
## NASA
- Start preparing presentation for January/February $\checkmark$
	- Can follow paper outline $\checkmark$
		- Brief overview of components $\checkmark$
		- ~60% of presentation is the `imbal` tool applied to SEP-C regression, SEP-C classification, and SEP-E regression $\checkmark$
		- Confusion matrix for classification was taken out in paper, but can be included in the presentation $\checkmark$
		- ~40 minute presentation $\checkmark$
	- Even though there have been additions, we are *strictly* sticking to content within the `imbal` paper $\checkmark$

---

# 12/8/26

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

### SEP-E

| Method                | Bin method | Normalization before conflict reduction | Weights?      | MAE    | MAE_R  | AORE       |
| --------------------- | ---------- | --------------------------------------- | ------------- | ------ | ------ | ---------- |
| End Sum               | Label      |                                         | Sample (RI)   | 0.2464 | 0.2297 | 0.2381     |
| End Sum               | Label      |                                         | Centroid (RI) | 0.2336 | 0.2293 | **0.2315** |
| End Sum               | Label      | $\checkmark$                            | Sample (RI)   | 0.241  | 0.2244 | 0.2327     |
| End Sum               | Label      | $\checkmark$                            | Centroid (RI) | 0.2480 | 0.2746 | 0.2613     |
| End Sum               | Cluster    |                                         | Sample (RI)   | 0.2605 | 0.2227 | 0.2416     |
| End Sum               | Cluster    |                                         | Centroid (RI) | 0.2752 | 0.2833 | 0.2792     |
| End Sum               | Cluster    | $\checkmark$                            | Sample (RI)   | 0.2950 | 0.2144 | 0.2547     |
| End Sum               | Cluster    | $\checkmark$                            | Centroid (RI) | 0.2706 | 0.2917 | 0.2811     |
| Mini Model (Cos)      | Label      |                                         | 1             | 0.2363 | 0.2481 | **0.2422** |
| Mini Model (Cos)      | Cluster    |                                         | 1             | 0.2566 | 0.3041 | 0.2804     |

### SEP-C
| Method                | Bin method | Normalization before conflict reduction | Weights?      | MAE    | MAE_R  | AORE       |
| --------------------- | ---------- | --------------------------------------- | ------------- | ------ | ------ | ---------- |
| End Sum               | Label      |                                         | Sample (RI)   | 0.2346 | 3.0155 | 1.625      |
| End Sum               | Label      |                                         | Centroid (RI) | 0.2458 | 3.2648 | 1.7553     |
| End Sum               | Label      | $\checkmark$                            | Sample (RI)   | 0.5752 | 2.8699 | 1.7225     |
| End Sum               | Label      | $\checkmark$                            | Centroid (RI) | 0.2754 | 3.3368 | 1.8061     |
| End Sum               | Cluster    |                                         | Sample (RI)   | 0.2186 | 2.7889 | **1.5038** |
| End Sum               | Cluster    |                                         | Centroid (RI) | 0.3046 | 3.3096 | 1.8071     |
| End Sum               | Cluster    | $\checkmark$                            | Sample (RI)   | 0.2748 | 3.5715 | 1.9231     |
| End Sum               | Cluster    | $\checkmark$                            | Centroid (RI) | 0.5766 | 2.8349 | 1.7058     |
| Mini Model (Cos)      | Label      |                                         | 1             | 0.7518 | 2.4533 | 1.6025     |
| Mini Model (Cos)      | Cluster    |                                         | 1             | 0.2736 | 4.5386 | 2.4061     |

## TODO:
- Try $(1-\cos(\theta))^2$ $\times$ (NEED TO DO RUNS)
- After clustering, are there conflicts within clusters? We can plot this, and compare with label-based binning (x axis is each sample, y axis is similarity) $\checkmark$
- Experiment with changing the number of bins (if conflicts are found)
	- Plot training and validation loss over training (we want to see if loss is dropping faster for certain methods) $\checkmark$
		- Re-run only those methods that we look at (baseline, best performing end sum from Nov, mini model) $\checkmark$
		- **INCLUDE these plots in paper + discussion of expectations (resolved gradients drop loss faster, takes less epochs to train)**
			- Instead, 2 plots. 1) overall + bin 0 + bin 1 + bin 2 training loss, 2) same groupings, validation loss. Same colors for each group in both plots
# Top priority

- **Focus on row two, and related papers**
	- Maybe read papers which methods pull from (CAGrad)
	- What is an alternative (third) heuristic to optimize to find the weights (something other than the "row 3" heuristic)
	- Look at spreadsheet from 11/25 meeting
		- What could be **bin weight** and **bin gradient**
	- Can we combine sample weights / density with a method that considers **direction** to determine $w_i$

Dimensions:
- Previous paper (row 1) vs row2? (11/26 email,  sample-weighted bin gradient) vs row 3 (mini model with cos, or with $\theta^2$) $\checkmark$
- Label vs. cluster-based binning $\checkmark$
- With spare time
	- sample weights in row 3 method
	- number of bins
	- General $g'$ model
## Things to try
- Loss-based weighting (?, doesn't work for k-means clustering)
## Future Discussion:
- Representation learning with surrogates/proxies (such as in PRIME)

---
## Paper
- ...

---
## NASA
- Continue working on presentation
	- Add highlights/circles for figures, emphasizing certain parts (ex. rare region on classification T-SNE)
	- Make sure to explain new plots (what are the axes, values, colors, etc.)

Meeting Tuesday, time outside of 3-5

---
# 12/15/26

## Thesis 

| Method                     | Considerations                                          |
| -------------------------- | ------------------------------------------------------- |
| November paper             | direction (through orthogonal projection), no magnitude |
| $w_i \cdot g_i$            | changing magnitude in order to change the direction     |
| $\max \sum_i\cos(g', g_i)$ | only direction, no magnitude                            |

## TODO:
- Experiment with changing the number of bins (if conflicts are found)
	- Plot training and validation loss over training (we want to see if loss is dropping faster for certain methods) $\checkmark$
		- Re-run only those methods that we look at (baseline, best performing end sum from Nov, mini model) $\checkmark$
		- **INCLUDE these plots in paper + discussion of expectations (resolved gradients drop loss faster, takes less epochs to train)**
			- Instead, 2 plots. 1) overall + bin 0 + bin 1 + bin 2 training loss, 2) same groupings, validation loss. Same colors for each group in both plots
# Top priority

- **Focus on row two, and related papers**
	- Maybe read papers which methods pull from (CAGrad)
	- What is an alternative (third) heuristic to optimize to find the weights (something other than the "row 3" heuristic)
	- Look at spreadsheet from 11/25 meeting
		- What could be **bin weight** and **bin gradient**
	- Can we combine sample weights / density with a method that considers **direction** to determine $w_i$
## Things to try
- Loss-based weighting (?, doesn't work for k-means clustering)
- sample weights in row 3 method
- number of bins
- General $g'$ model
## Future Discussion:
- Representation learning with surrogates/proxies (such as in PRIME)

---
## Paper
- ...

---
## NASA
- Continue working on presentation
	- Add highlights/circles for figures, emphasizing certain parts (ex. rare region on classification T-SNE) $\checkmark$
	- Make sure to explain new plots (what are the axes, values, colors, etc.) $\checkmark$

Meeting next Tuesday (22nd) 
- revised slides 
- review updated Imbal documentation
- Thesis ideas:
```
1.  Fig 2(c): Blue bin has gradient conflicts for the first 150
epochs, and orange bin from epoch 150 - 200???  Each cos(g', g_k) is
exponentially penalized in TiMo-exp.  Why is that???

Triple check that:

L = sum_k h( cos(g', g_k) ),

where h() maps [-1,1] to [large, 0]

We want to calculate the bin loss h() first.  


2.  How to incorporate proxies in representation learning using our
loss functions?
```