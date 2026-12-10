import tensorflow as tf
import math

@tf.function(reduce_retracing=True)
def cosine_similarity(a, b):
    denom = tf.norm(a) * tf.norm(b)
    if denom < 10e-6:
        return tf.constant(0.0)
    return tf.reduce_sum(a * b) / denom

@tf.function(reduce_retracing=True)
def project(vec_1, vec_2):
    denominator = tf.reduce_sum(vec_2 * vec_2)

    return tf.math.divide_no_nan(
        tf.reduce_sum(vec_1 * vec_2),
        denominator
    ) * vec_2

@tf.function(reduce_retracing=True)
def get_class_centroids(gradients, loss, labels, sample_weights, num_classes, weight_after_centroids):
    labels = tf.reshape(labels, [-1])

    if weight_after_centroids:
        weighted_gradients = gradients
    else:
        weighted_gradients = gradients * sample_weights

    centroids = tf.math.unsorted_segment_sum(
        data=weighted_gradients,
        segment_ids=labels,
        num_segments=num_classes
    ) / tf.cast(tf.shape(gradients)[0], dtype=tf.float32)

    per_bin_loss = tf.math.unsorted_segment_sum(
        data=loss,
        segment_ids=labels,
        num_segments=num_classes
    )

    centroid_weights = tf.math.unsorted_segment_mean(
        data=sample_weights,
        segment_ids=labels,
        num_segments=num_classes
    )

    return centroids, per_bin_loss, centroid_weights, labels

def spherical_kmeans(vectors, loss, num_classes, sample_weights, weight_after_centroids, max_iterations=100, tolerance=1e-5, ):
    vectors = tf.convert_to_tensor(vectors, dtype=tf.float32)

    normalized_vectors = tf.math.l2_normalize(vectors, axis=1)
    n = tf.shape(vectors)[0]

    indices = tf.random.shuffle(tf.range(n))[:num_classes]
    centroids = tf.gather(normalized_vectors, indices)

    previous_labels = tf.fill([n], -1)

    labels = None

    for _ in tf.range(max_iterations):

        similarities = tf.matmul(
            normalized_vectors,
            centroids,
            transpose_b=True
        )

        labels = tf.argmax(
            similarities,
            axis=1,
            output_type=tf.int32
        )

        if weight_after_centroids:
            centroid_vectors = normalized_vectors
            aggregation_weights = tf.ones([n, 1], dtype=tf.float32)
        else:
            centroid_vectors = normalized_vectors
            aggregation_weights = sample_weights

        new_centroids = tf.math.unsorted_segment_sum(
            data=centroid_vectors * aggregation_weights,
            segment_ids=labels,
            num_segments=num_classes
        )

        weight_sums = tf.math.unsorted_segment_sum(
            data=aggregation_weights,
            segment_ids=labels,
            num_segments=num_classes
        )

        new_centroids = new_centroids / tf.maximum(
            weight_sums,
            1e-12
        )

        new_centroids = tf.where(
            weight_sums > 0,
            new_centroids,
            centroids
        )

        converged = tf.reduce_all(labels == previous_labels)

        centroids = new_centroids
        previous_labels = labels

        if converged:
            break

    if weight_after_centroids:
        per_bin_loss = tf.math.unsorted_segment_sum(
            data=loss,
            segment_ids=labels,
            num_segments=num_classes
        )
    else:
        per_bin_loss = tf.math.unsorted_segment_sum(
            data=loss * sample_weights,
            segment_ids=labels,
            num_segments=num_classes
        )

    centroid_weights = tf.math.unsorted_segment_mean(
        data=sample_weights,
        segment_ids=labels,
        num_segments=num_classes
    )

    return centroids, per_bin_loss, centroid_weights, labels

@tf.function(reduce_retracing=True)
def middle_sum(class_gradients, num_classes, conflict_only=False):
    return tf.vectorized_map(
        lambda i: gi_minus_sum_proj_gj(
            class_gradients, i, num_classes, conflict_only=conflict_only
        ),
        tf.range(num_classes)
    ), dict()

@tf.function(reduce_retracing=True)
def gi_minus_sum_proj_gj(vectors, index, num_classes, conflict_only=False):
    current = vectors[index]

    projections = tf.vectorized_map(
        lambda i: project(current, vectors[i]),
        tf.range(num_classes)
    )

    if conflict_only:
        similarities = tf.linalg.matvec(vectors, current) / (
                tf.norm(vectors, axis=1) * tf.norm(current) + 1e-12
        )

        conflict_mask = tf.cast(similarities < 0, vectors.dtype)

        sum_projections = tf.reduce_sum(
            projections * conflict_mask[:, None],
            axis=0
        )
    else:
        sum_projections = tf.reduce_sum(projections, axis=0) - current

    return current - sum_projections

@tf.function(reduce_retracing=True)
def two_fists_one_heart(class_gradients, num_classes):
    return tf.reduce_sum(middle_sum(class_gradients, num_classes), axis=0), dict()

@tf.function(reduce_retracing=True)
def ts_mof(class_gradients, num_classes):
    middle_sums = middle_sum(class_gradients, num_classes, conflict_only=True)
    existence = tf.cast(class_gradients != 0, class_gradients.dtype)

    return tf.reduce_sum(middle_sums * existence, axis=0) / (tf.reduce_sum(existence, axis=0) + 1e-8), dict()

def end_sum(class_gradients, num_classes):
    end_sums = tf.vectorized_map(
        lambda i: gi_minus_proj_sum_gj(
            class_gradients, i, conflict_only=True, cosine_weighted=False
        ),
        tf.range(num_classes)
    )
    return tf.reduce_sum(end_sums, axis=0), dict()

def end_sum_w_cosine(class_gradients, num_classes):
    end_sums = tf.vectorized_map(
        lambda i: gi_minus_proj_sum_gj(
            class_gradients, i, conflict_only=True, cosine_weighted=True
        ),
        tf.range(num_classes)
    )
    return tf.reduce_sum(end_sums, axis=0), dict()


@tf.function(reduce_retracing=True)
def gi_minus_proj_sum_gj(vectors, index, conflict_only=False, cosine_weighted=False):
    current = vectors[index]

    if conflict_only:
        similarities = tf.linalg.matvec(vectors, current) / (
                tf.norm(vectors, axis=1) * tf.norm(current) + 1e-12
        )

        conflict_mask = tf.cast(similarities < 0, vectors.dtype)

        if cosine_weighted:
            sum_others = tf.reduce_sum(
                vectors * conflict_mask[:, None] * similarities[:, None] * -1,
                axis=0
            )
        else:
            sum_others = tf.reduce_sum(
                vectors * conflict_mask[:, None],
                axis=0
            )

        projection = project(current, sum_others)
    else:
        sum_others = tf.reduce_sum(vectors, axis=0) - current
        projection = project(current, sum_others)

    return current - projection

def strict_conflict_reduction(vectors, num_classes):
    all_positive = tf.reduce_all(vectors > 0, axis=0)
    all_negative = tf.reduce_all(vectors < 0, axis=0)

    average = tf.reduce_mean(vectors, axis=0)

    return tf.where(all_positive | all_negative, average, 0.0), dict()


def log_loss(cosine_similarities):
    return tf.reduce_mean(-tf.math.log((cosine_similarities + 1.0) / 2.0))

def arccos_loss(cosine_similarities):
    return tf.reduce_mean(-tf.math.log(1 - tf.math.acos(cosine_similarities)/math.pi))

def reciprocal_loss(cosine_similarities):
    return tf.reduce_mean(1 / (cosine_similarities + 1) - 0.5)

def cos_squared_loss(cosine_similarities):
    return tf.reduce_mean((1 - cosine_similarities)**2)

def mini_model_arccos(
    vectors,
    num_classes,
    iterations=500,
    learning_rate=1e-2,
    max_patience=20,
    min_delta=1e-3,
):
    return mini_model(
        vectors,
        num_classes,
        iterations,
        learning_rate,
        max_patience,
        min_delta,
        loss_function=arccos_loss,
    )

def mini_model_cos_squared(
    vectors,
    num_classes,
    iterations=500,
    learning_rate=1e-2,
    max_patience=20,
    min_delta=1e-3,
):
    return mini_model(
        vectors,
        num_classes,
        iterations,
        learning_rate,
        max_patience,
        min_delta,
        loss_function=cos_squared_loss,
    )

# @tf.function(reduce_retracing=True)
def mini_model(
    vectors,
    num_classes,
    iterations=500,
    learning_rate=1e-2,
    max_patience=20,
    min_delta=1e-3,
    loss_function=log_loss,
):

    vectors = tf.convert_to_tensor(vectors, dtype=tf.float32)
    vectors_normalized = tf.linalg.l2_normalize(vectors, axis=1)


    logits = tf.Variable(tf.zeros(num_classes))
    optimizer = tf.keras.optimizers.Adam(learning_rate)

    loss=0
    patience=0
    best_loss=None
    best_weights=None
    max_iterations=0

    for i in range(iterations):

        with tf.GradientTape() as tape:

            weights = tf.math.sigmoid(logits)
            weights /= tf.reduce_sum(weights)

            # weights = tf.nn.softmax(logits)

            combined = tf.reduce_sum(
                vectors * weights[:, None],
                axis=0
            )

            combined_normalized = tf.linalg.l2_normalize(combined)

            cosine_similarities = tf.reduce_sum(
                vectors_normalized * combined_normalized[None, :],
                axis=1
            )

            loss = loss_function(cosine_similarities)

            gradients = tape.gradient(loss, [logits])
            optimizer.apply_gradients(zip(gradients, [logits]))

        max_iterations = i + 1
        if best_loss is None or loss < best_loss - min_delta:
            best_loss = loss
            best_weights = weights
            patience = 0
        else:
            patience += 1

        if patience == max_patience:
            break

        # print(
        #     f"Iteration {i}: "
        #     f"loss={loss.numpy():.8f}, "
        #     f"weights={weights.numpy()}, "
        #     f"gradient={gradients[0].numpy()}"
        # )

    weights = best_weights

    combined = tf.reduce_sum(
        vectors * weights[:, None] * num_classes,
        axis=0
    )

    combined_normalized = tf.linalg.l2_normalize(combined)

    cosine_similarities = tf.reduce_sum(
        vectors_normalized * combined_normalized[None, :],
        axis=1
    )

    print(max_iterations - max_patience, cosine_similarities, weights)
    return combined, dict(
        weight=weights
    )

def conflict_reduction_builder(
    binning_method='label',
    conflict_reduction_method=None,
    num_classes=3,
    normalize_before_conflict_reduction=False,
    use_sample_weights=False,
    weight_after_centroids=False,
    scale_to_original=True
):

    def function(
        x_batch,
        y_reg_batch,
        y_pseudo_class_batch,
        batch_weights,
        model,
        loss_fn
    ):
        @tf.function(reduce_retracing=True)
        def get_sample_gradient(inputs):
            x, y = inputs
            with tf.GradientTape() as tape:
                prediction = model(x[None, :], training=False)
                sample_loss = loss_fn(tf.reshape(y, [1, -1]), prediction)

            gradient = tape.gradient(sample_loss, model.trainable_variables)
            flattened_gradient = tf.concat(
                [
                    tf.reshape(g, [-1])
                    for g in gradient
                    if g is not None
                ],
                axis=0
            )

            return flattened_gradient, sample_loss

        if not use_sample_weights:
            batch_weights = tf.ones_like(batch_weights)

        per_sample_gradients, per_sample_loss = tf.vectorized_map(
            get_sample_gradient,
            (x_batch, y_reg_batch),
        )

        batch_loss = tf.reduce_mean(per_sample_loss)

        original_gradient = tf.reduce_mean(per_sample_gradients, axis=0)
        if binning_method == 'label':
            binned_centroids, binned_loss, centroid_weights, bin_labels = get_class_centroids(per_sample_gradients, per_sample_loss, y_pseudo_class_batch, batch_weights, num_classes, weight_after_centroids)
        elif binning_method == 'clustering':
            binned_centroids, binned_loss, centroid_weights, bin_labels = spherical_kmeans(per_sample_gradients, per_sample_loss, num_classes, batch_weights, weight_after_centroids)
        else:
            raise NotImplementedError

        bin_labels = tf.squeeze(bin_labels)

        original_binned_centroids = binned_centroids

        instance_similarities = []
        for i in range(num_classes):
            instance_similarities.append(
                tf.reduce_sum(tf.linalg.l2_normalize(per_sample_gradients[bin_labels == i], axis=1) * tf.linalg.l2_normalize(binned_centroids[i])[None, :], axis=1)
            )

        secondaries = dict()

        if normalize_before_conflict_reduction:
            binned_centroids = tf.linalg.l2_normalize(binned_centroids, axis=1)

        if conflict_reduction_method is None:
            final_gradient = original_gradient
        else:
            final_gradient, secondaries = conflict_reduction_method(binned_centroids, num_classes)
            # print(tf.linalg.norm(final_gradient), tf.linalg.norm(original_gradient))
            if scale_to_original:
                final_gradient = tf.linalg.l2_normalize(final_gradient) * tf.norm(original_gradient)

        return (
            batch_loss,
            original_gradient,
            final_gradient,
            original_binned_centroids,
            secondaries,
            instance_similarities
        )

    return function