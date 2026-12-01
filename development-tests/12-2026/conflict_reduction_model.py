import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class ConflictReductionModel(keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.conv1 = layers.Conv1D(
            16, kernel_size=3, padding="same", activation="relu"
        )

        self.conv2 = layers.Conv1D(
            32, kernel_size=5, padding="same", activation="relu"
        )

        self.conv3 = layers.Conv1D(
            32, kernel_size=5, padding="same", activation="relu"
        )

        self.conv4 = layers.Conv1D(
            16, kernel_size=3, padding="same", activation="relu"
        )

        self.conv5 = layers.Conv1D(
            1, kernel_size=3, padding="same"
        )

    def call(self, inputs):
        shape = tf.shape(inputs)
        batch_size = shape[0]
        M = shape[1]
        N = shape[2]

        x = self.conv1(inputs)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)

        outputs = tf.reshape(x, [batch_size, M])

        return outputs


inputs = keras.Input(shape=(None, 3))
outputs = ConflictReductionModel()(inputs)

model = keras.Model(inputs, outputs)

n = tf.random.uniform((), minval=2, maxval=1001, dtype=tf.int32)
x_train = tf.random.normal(tf.stack([10000, n, 3]))
x_train = tf.math.l2_normalize(x_train, axis=1)

n = tf.random.uniform((), minval=2, maxval=1001, dtype=tf.int32)
x_val = tf.random.normal(tf.stack([10000, n, 3]))
x_val = tf.math.l2_normalize(x_val, axis=1)

optimizer = keras.optimizers.Adam(learning_rate=1e-3)

@tf.function
def negative_log_similarity(centroids, conflict_reduced):
    centroids = tf.math.l2_normalize(centroids, axis=1)
    conflict_reduced = tf.math.l2_normalize(conflict_reduced, axis=1)
    similarities = tf.reduce_sum(centroids * conflict_reduced[:, :, None], axis=1)
    return -tf.math.log(tf.reduce_mean(similarities + 1, axis=1) / 2)

def similarity(centroids, conflict_reduced):
    centroids = tf.math.l2_normalize(centroids, axis=1)
    conflict_reduced = tf.math.l2_normalize(conflict_reduced, axis=1)
    return tf.reduce_sum(centroids * conflict_reduced[:, :, None], axis=1)

@tf.function
def train_step(x, training=True):
    with tf.GradientTape() as tape:
        predictions = model(x, training=training)

        loss = negative_log_similarity(x, predictions)

        # Include any regularization losses, if applicable
        if model.losses:
            loss += tf.add_n(model.losses)

    if training:
        gradients = tape.gradient(loss, model.trainable_variables)

        optimizer.apply_gradients(
            zip(gradients, model.trainable_variables)
        )

    return loss

dataset = tf.data.Dataset.from_tensor_slices(
    x_train
)

dataset = dataset.shuffle(1000).batch(1000)

EPOCHS = 500

for epoch in range(EPOCHS):
    epoch_loss = keras.metrics.Mean()

    for x_batch in dataset:
        loss = train_step(x_batch)
        epoch_loss.update_state(loss)

    val_loss = tf.reduce_mean(train_step(x_val, training=False))

    print(
        f"Epoch {epoch + 1}/{EPOCHS} - "
        f"Loss: {epoch_loss.result().numpy():.6f} - "
        f"Validation Loss: {float(val_loss.numpy()):.6f}"
    )


x_test = tf.constant(
    [
        [[1, -1, 0],
         [0, -1, 1]]
    ], dtype=tf.float32
)

output = model(x_test)
print(output.shape)
print(output)
print(similarity(x_test, output))