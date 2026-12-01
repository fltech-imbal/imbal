# Model representation visualization using similarity matrix

This tutorial will explain how to use the `plot_similarity_matrix` function within `imbal`, extending
the code from the [Balanced Fit](balanced_fit.md) tutorial.

All the source code in the tutorial can be found at `imbal/tutorials/SDO/classification/similarity_matrix.py`.

## Visualizing with Similarity Matrix

First, we will use the code provided in the [Balanced Fit](balanced_fit.md) tutorial
to train a model on the SDOBenchmark dataset. Then, we can use
[imbal.regression.plot_similarity_matrix](../../../regression/plot_similarity_matrix.md)
function built into `imbal` to easily generate a similarity matrix plot for our model.

By default, `imbal` will use the second to last layer of a neural network as
the layer to visualize representations. This means that the predictions made by
the model are the result of a linear combination of relations shown in the
similarity matrix plot.

We add the following code at the end of the original tutorial code:

```python
imbal.classification.plot_similarity_matrix(
    model,
    x_train,
    y_train,
    save_figure='similarity-matrix-train.png'
)

imbal.classification.plot_similarity_matrix(
    model,
    x_test,
    y_test,
    save_figure='similarity-matrix-test.png'
)
```
which results in the following plot:

<div style="display: flex; gap: 8px; max-width: 100%;">
<img style="flex:1; max-width: 49%;" src="../../../../_static/tutorials/SDO/similarity-matrix-classification-train.png"/>
</div>

<div style="display: flex; gap: 8px; max-width: 100%;">
<img style="flex:1; max-width: 49%;" src="../../../../_static/tutorials/SDO/similarity-matrix-classification-test.png"/>
</div>

This similarity matrices indicates that in general, the model, which was trained on a small subset of the SDO
dataset, is unable to achieve good results on both the training and test data. This could potentially indicate
that a larger subset, or more channels of the SDO dataset, are necessary to achieve good results.