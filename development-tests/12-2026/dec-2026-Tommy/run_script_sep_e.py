from conflicting_gradients_sep_e import run_model
from gradient_conflict_tools import *
from conflicting_gradients_sep_c import run_model as run_model_sep_c
import gc
import numpy as np

"""
Label-based binning
"""

# tf.config.run_functions_eagerly(True)


# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_weighted_gradients_{i+1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096
#     )
#     gc.collect()

# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_clustered_weighted_gradients_{i+1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096,
#         GRADIENT_BINNING_METHOD='clustering'
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_normalized_weighted_gradients_{i + 1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         NORMALIZE_GRADIENTS_BEFORE_REDUCTION=True,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_clustered_normalized_weighted_gradients_{i + 1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         NORMALIZE_GRADIENTS_BEFORE_REDUCTION=True,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096,
#         GRADIENT_BINNING_METHOD='clustering'
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_weighted_centroids_{i+1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096,
#         WEIGHT_AFTER_CENTROIDS=True
#     )
#     gc.collect()

# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_clustered_weighted_centroids_{i+1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096,
#         GRADIENT_BINNING_METHOD='clustering',
#         WEIGHT_AFTER_CENTROIDS=True
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_normalized_weighted_centroids_{i + 1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         NORMALIZE_GRADIENTS_BEFORE_REDUCTION=True,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096,
#         WEIGHT_AFTER_CENTROIDS=True
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'end_sum_clustered_normalized_weighted_centroids_{i + 1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         NORMALIZE_GRADIENTS_BEFORE_REDUCTION=True,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096,
#         GRADIENT_BINNING_METHOD='clustering',
#         WEIGHT_AFTER_CENTROIDS=True
#     )
#     gc.collect()

# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight']
#     )
#     gc.collect()

# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_arccos_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model_arccos,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight']
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_clustered_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight'],
#         GRADIENT_BINNING_METHOD='clustering'
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_arccos_clustered_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model_arccos,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight'],
#         GRADIENT_BINNING_METHOD='clustering'
#     )
#     gc.collect()
#
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight']
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_arccos_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model_arccos,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight']
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_clustered_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight'],
#         GRADIENT_BINNING_METHOD='clustering'
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_arccos_clustered_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model_arccos,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight'],
#         GRADIENT_BINNING_METHOD='clustering'
#     )
#     gc.collect()











# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'baseline_{i+1}',
#         CONFLICT_REDUCTION_METHOD=None,
#         BATCH_SIZE=4096
#     )
#     gc.collect()
#
# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         OUTPUT_POSTFIX=f'end_sum_{i + 1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         BATCH_SIZE=4096
#     )
#     gc.collect()

for i in range(3):
    run_model(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'mini_model_{i+1+2}',
        CONFLICT_REDUCTION_METHOD=mini_model,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        SECONDARY_FIELD_NAMES=['weight']
    )
    gc.collect()

for i in range(5):
    run_model_sep_c(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        OUTPUT_POSTFIX=f'baseline_{i+1}',
        CONFLICT_REDUCTION_METHOD=None,
        BATCH_SIZE=512
    )
    gc.collect()

for i in range(5):
    run_model_sep_c(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        OUTPUT_POSTFIX=f'end_sum_{i + 1}',
        CONFLICT_REDUCTION_METHOD=end_sum,
        BATCH_SIZE=512
    )
    gc.collect()

for i in range(5):
    run_model_sep_c(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'mini_model_{i+1}',
        CONFLICT_REDUCTION_METHOD=mini_model,
        BATCH_SIZE=512,
        INCLUDE_SECONDARY_OUTPUT=True,
        SECONDARY_FIELD_NAMES=['weight']
    )
    gc.collect()


for i in range(5):
    run_model(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'mini_model_cos_squared_{i+1}',
        CONFLICT_REDUCTION_METHOD=mini_model_cos_squared,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        SECONDARY_FIELD_NAMES=['weight']
    )
    gc.collect()


for i in range(5):
    run_model(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'mini_model_cos_squared_clustering_{i+1}',
        CONFLICT_REDUCTION_METHOD=mini_model_cos_squared,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        GRADIENT_BINNING_METHOD='clustering',
        SECONDARY_FIELD_NAMES=['weight']
    )
    gc.collect()


for i in range(5):
    run_model_sep_c(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'mini_model_cos_squared_{i+1}',
        CONFLICT_REDUCTION_METHOD=mini_model_cos_squared,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        SECONDARY_FIELD_NAMES=['weight']
    )
    gc.collect()

for i in range(5):
    run_model_sep_c(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'mini_model_cos_squared_clustering_{i+1}',
        CONFLICT_REDUCTION_METHOD=mini_model_cos_squared,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        GRADIENT_BINNING_METHOD='clustering',
        SECONDARY_FIELD_NAMES=['weight']
    )
    gc.collect()

for i in range(1):
    run_model(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'temp_mini_model_label_{i+1}',
        CONFLICT_REDUCTION_METHOD=mini_model,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        SECONDARY_FIELD_NAMES=['weight'],
        SAVE_PER_INSTANCE_SIMILARITIES=True
    )
    gc.collect()

for i in range(1):
    run_model(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'temp_mini_model_clustering_{i + 1}',
        CONFLICT_REDUCTION_METHOD=mini_model,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        SECONDARY_FIELD_NAMES=['weight'],
        GRADIENT_BINNING_METHOD='clustering',
        SAVE_PER_INSTANCE_SIMILARITIES=True
    )
    gc.collect()