import numpy as np

def extract_hrv_features(rr_intervals):
    rr = np.array(rr_intervals)

    rmssd = np.sqrt(np.mean(np.diff(rr) ** 2))
    sdnn = np.std(rr)
    mean_rr = np.mean(rr)
    pnn50 = (np.sum(np.abs(np.diff(rr)) > 50) / len(rr)) * 100
    lf_hf = sdnn / rmssd if rmssd != 0 else 0

    return rmssd, sdnn, lf_hf, mean_rr, pnn50
