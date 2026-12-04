import os
import tools
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gc

MODE = 'E'

# SECONDARY_PLOT = 'weight'
SECONDARY_PLOT = None

if MODE == 'E':
    PATH = 'results-sep-e'
    OUTPUT_PATH = 'results-sep-e/cosine-similarities'
    DATA_PATH = 'cleaned-dtw-SEP-EC-data'
    DATA_PREFIX = 'sep_e_log_normalized'
    data_load_function = tools.load_sep_ec_data
    BATCHES_PER_EPOCH = 8
else:
    PATH = 'results-sep-c'
    OUTPUT_PATH = 'results-sep-c/cosine-similarities'
    DATA_PATH = 'cleaned-SEP-C-data'
    DATA_PREFIX = 'sep_c'
    data_load_function = tools.load_sep_c_data
    BATCHES_PER_EPOCH = 3


# (x_train, y_train), (x_val, y_val), (x_test, y_test) = data_load_function(
#     f"{DATA_PATH}/{DATA_PREFIX}",
# )

# y_test = y_test.reshape(-1)
# print(np.min(y_test), np.max(y_test))

count = 0
for index, filename in enumerate(os.listdir(PATH)):
    if not '.' in filename or 'secondary' in filename:
        continue
    if 'clustered_normalized_end_sum_with_cosine' not in filename:
        continue

    file_prefix = filename.split('.')[0]

    bin_similarities = []
    magnitudes = []
    secondary_data = []
    num_bins = 0
    epochs = []

    secondary_file_lines = None
    if SECONDARY_PLOT is not None:
        with open(f"{PATH}/{filename[:-4]}_secondary.txt", 'r') as f:
            secondary_file_lines = f.readlines()

    secondary_headers = None

    with open(f"{PATH}/{filename}", 'r') as f:
        for index, line in enumerate(f.readlines()):
            line = line.strip()
            values = line.split(',')
            if index == 0:
                num_bins = int(values[-1][13:-11]) + 1
                bin_similarities = [[] for i in range(num_bins)]
                magnitudes = [[] for i in range(num_bins)]
                secondary_data = [[] for i in range(num_bins)]
                if SECONDARY_PLOT is not None:
                    secondary_headers = secondary_file_lines[index].strip().split(',')
            try:
                values = [float(x) for x in values]
            except ValueError:
                continue
            if values[1] != BATCHES_PER_EPOCH:
                continue

            for i in range(num_bins):
                bin_similarities[i].append(values[2+2*num_bins+i])
                magnitudes[i].append(values[2+i])
            if SECONDARY_PLOT is not None:
                secondary_values = secondary_file_lines[index].strip().split(',')
                current_bin = 0
                current_value = 0
                while current_bin < num_bins:
                    if SECONDARY_PLOT in secondary_headers[current_value]:
                        secondary_data[current_bin].append(secondary_values[current_value])
                        current_bin += 1
                    current_value += 1
            epochs.append(values[0])

    for i in range(num_bins):
        bin_similarities[i] = pd.Series(bin_similarities[i]).rolling(window=10, center=True, min_periods=1).mean()
        magnitudes[i] = pd.Series(magnitudes[i]).rolling(window=10, center=True, min_periods=1).mean()
        if SECONDARY_PLOT is not None:
            secondary_data[i] = pd.Series(secondary_data[i]).rolling(window=10, center=True, min_periods=1).mean()

    fig, ax1 = plt.subplots(figsize=(7, 5))

    bin_similarities = np.array(bin_similarities)
    for i in range(num_bins):
        ax1.plot(epochs, bin_similarities[i], label=f'Bin {i}', linewidth=1.2)
    ax1.set_ylabel('Cosine Similarity / Weight')
    ax1.set_xlabel('Epoch')

    ax1.set_ylim(bottom=min(0.0, np.min(bin_similarities)))
    ax2 = ax1.twinx()
    ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax2.set_ylabel('Gradient Magnitude')

    for i in range(num_bins):
        ax2.plot(epochs, magnitudes[i], linestyle='--', alpha=0.65, label=f'Bin {i}')


    if SECONDARY_PLOT is not None:
        for i in range(num_bins):
            ax1.plot(
                epochs,
                secondary_data[i],
                color=ax1.lines[i].get_color(),
                linestyle=':',
                linewidth=1.2,
                # label=f'Bin {i}'
            )

    ax1.legend(frameon=True, facecolor="white", framealpha=.8)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_PATH}/{file_prefix}-cosine-similarities.png")
    plt.show()

    gc.collect()
