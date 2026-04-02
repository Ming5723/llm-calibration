import numpy as np

def compute_ece(probs, labels, n_bins=10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower = bins[i]
        bin_upper = bins[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        if np.sum(in_bin) > 0:
            acc = np.mean(predictions[in_bin] == labels[in_bin])
            conf = np.mean(confidences[in_bin])
            ece += np.abs(acc - conf) * np.sum(in_bin) / len(labels)

    return ece