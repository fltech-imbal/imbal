from conflicting_gradients_sep_e import run_model
from gradient_conflict_tools import *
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
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'baseline_{i+1}',
#         CONFLICT_REDUCTION_METHOD=None,
#         BATCH_SIZE=4096
#     )
#     gc.collect()

# for i in range(1):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=5e-5,
#         OUTPUT_POSTFIX=f'weighted_gradients_{i+1}',
#         CONFLICT_REDUCTION_METHOD=end_sum,
#         USE_SAMPLE_WEIGHTS=True,
#         BATCH_SIZE=4096
#     )
#     gc.collect()

# for i in range(1):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=4e-4,
#         OUTPUT_POSTFIX=f'strict_conflict_reduction_{i+1}',
#         CONFLICT_REDUCTION_METHOD=strict_conflict_reduction,
#         BATCH_SIZE=4096
#     )
#     gc.collect()


for i in range(5):
    run_model(
        EPOCHS=10000,
        EARLY_STOPPING_PATIENCE=25,
        EARLY_STOPPING_DELTA=1e-4,
        LEARNING_RATE=2e-4,
        OUTPUT_POSTFIX=f'mini_model_unscaled_{i+1}',
        CONFLICT_REDUCTION_METHOD=mini_model,
        BATCH_SIZE=4096,
        INCLUDE_SECONDARY_OUTPUT=True,
        SECONDARY_FIELD_NAMES=['weight'],
        SCALE_TO_ORIGINAL=False
    )
    gc.collect()

# for i in range(5):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'mini_model_reciprocal_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model_reciprocal,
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
#         OUTPUT_POSTFIX=f'clustered_mini_model_{i+1}',
#         GRADIENT_BINNING_METHOD='clustering',
#         CONFLICT_REDUCTION_METHOD=mini_model,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight']
#     )
#     gc.collect()

# for i in range(1):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'tempdelete_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model,
#         BATCH_SIZE=4096,
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight']
#     )
#     gc.collect()


# for i in range(1):
#     run_model(
#         EPOCHS=10000,
#         EARLY_STOPPING_PATIENCE=25,
#         EARLY_STOPPING_DELTA=1e-4,
#         LEARNING_RATE=2e-4,
#         OUTPUT_POSTFIX=f'tempdelete_{i+1}',
#         CONFLICT_REDUCTION_METHOD=mini_model,
#         BATCH_SIZE=4096,
#         # BIN_THRESHOLDS=[-np.log(10), 0, np.log(10)]
#         BIN_THRESHOLDS=[-np.log(10), 0, np.log(10)],
#         INCLUDE_SECONDARY_OUTPUT=True,
#         SECONDARY_FIELD_NAMES=['weight']
#     )
#     gc.collect()