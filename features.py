import numpy as np
from scipy.stats import skew, kurtosis
FS, WIN = 2000, 2048

def features(x):
    x = x - x.mean()
    a = np.abs(x)
    rms, peak = np.sqrt(np.mean(x**2)), a.max()
    out = {'rms': rms, 'peak': peak, 'p2p': np.ptp(x),
           'skew': skew(x), 'kurtosis': kurtosis(x),
           'crest': peak/rms, 'shape': rms/a.mean(), 'impulse': peak/a.mean()}
    power = np.abs(np.fft.rfft(x))**2
    freq = np.fft.rfftfreq(len(x), 1/FS)
    out['dominant_freq'] = freq[power.argmax()]
    out['centroid'] = (freq*power).sum()/power.sum()
    for i, band in enumerate(np.array_split(power, 8)):
        out[f'band{i+1}'] = band.sum()/power.sum()
    return out
