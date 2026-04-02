import numpy as np
import matplotlib.pyplot as plt

def plot_reliability_diagram(probs, labels, n_bins=10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)

    bins = np.linspace(0, 1, n_bins + 1)
    accs = []
    confs = []

    for i in range(n_bins):
        bin_lower = bins[i]
        bin_upper = bins[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        if np.sum(in_bin) > 0:
            acc = np.mean(predictions[in_bin] == labels[in_bin])
            conf = np.mean(confidences[in_bin])
        else:
            acc = np.nan
            conf = np.nan

        accs.append(acc)
        confs.append(conf)

    plt.figure()
    plt.plot(confs, accs, marker='o')
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    #plt.show() # close the plot window to end the running process
    plt.savefig("reliability_diagram.png", dpi=300, bbox_inches="tight")
    plt.close()