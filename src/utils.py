import os
import wfdb
import numpy as np
import pandas as pd
import wfdb.processing
from scipy.signal import butter, cheby2, freqz, filtfilt, sosfiltfilt, find_peaks

class LoadDataset:
    def __init__(self, data_path):
        self.data_path = data_path

    def get_data(self):
        bangle_data_path = os.path.join(self.data_path, 'bangle.csv')
        ppg_data = pd.read_csv(f'{self.data_path}/bangle.csv')
        ecg_data = pd.read_csv(f'{self.data_path}/polar.csv')


        # Align timestamp for each signal to start from 0
        self.time_ppg = (ppg_data['timestamp_ms'] - ppg_data['timestamp_ms'][0]).to_numpy()
        self.ppg = ppg_data['value'].to_numpy()
        self.time_ecg = (ecg_data['timestamp_ms'] - ecg_data['timestamp_ms'][0]).to_numpy()
        self.ecg = ecg_data['value'].to_numpy()

        assert (np.diff(self.time_ppg) == np.diff(ppg_data['timestamp_ms'])).all(), "Cannot alignn PPG timestamp to 0. Precision Loss."
        assert (np.diff(self.time_ecg) == np.diff(ecg_data['timestamp_ms'])).all(), "Cannot alignn ECG timestamp to 0. Precision Loss."


        return self.time_ecg, self.ecg, self.time_ppg, self.ppg


class XQRS:
    """
        Peak detection and visualization utility for ECG and PPG signal using the XQRS algorithm.
        This class supports detecting peaks in physiological signals (ECG/PPG),
        refining detected peaks using a local greedy search, and visualizing the results.

        Methods:
            find_peaks: Detects and optionally refines peaks in a time series signal.
            plot_peaks: Plots ECG and PPG signals along with their detected peak locations.
    """
    
    def __init__(self):
        pass


    def find_peaks(self, signal_time, signal_value, search_window = 5, refinement = True):
        """
        Detects R-peaks or pulse peaks using the XQRS algorithm and refines their positions within a local window.

        Args:
            signal_time (np.ndarray): Timestamps of the signal in milliseconds.
            signal_value (np.ndarray): Corresponding amplitude values of the signal.
            search_window (int): Number of sample points to search on each side of the initially detected peak.
            refinement (bool): If True, applies local greedy refinement around each detected peak.

        Returns:
            peak_times (np.ndarray): Refined peak times corresponding to the signal_time axis.
            refined_peaks (np.ndarray): Indices in the signal_value corresponding to refined peak locations.
        """
        
        #fs = 129.99976196332648 if signal_type == 'ECG' else 50

        # get the most frequent interval between consecutive timestamps
        unique, counts = np.unique(np.diff(signal_time), return_counts = True)
        most_frequent = unique[np.argmax(counts)]
        # convert to frequency 
        fs = 1/(most_frequent*1e-3)
        print (f'ECG Signal Frequency = {fs:.3f} Hz')
        print ('')

        rpeaks = wfdb.processing.xqrs_detect(signal_value, fs, verbose = False)
        peak_times = signal_time[rpeaks]

        if refinement == False:
            return peak_times, rpeaks
        else:
            # refine peaks via Local Greedy Refinement
            refined_peaks = []
            for rp in rpeaks:
                start = max(rp - search_window, 0)
                end = min(rp + search_window + 1, len(signal_value))   # +1 to include end index

                local_window = signal_value[start:end]
                if len(local_window) == 0:
                    refined_peaks.append(rp)
                    continue

                # Find local max in the window
                local_max_idx = np.argmax(local_window)
                refined_peak = start + local_max_idx
                refined_peaks.append(refined_peak)

            refined_peaks = np.array(refined_peaks)
            peak_times = signal_time[refined_peaks]

            # Remove duplicate elements (if any)
            unique_times, unique_indices = np.unique(peak_times, return_index=True)
            peak_values = signal_value[refined_peaks]
            unique_peaks = peak_values[unique_indices]

            return unique_times, unique_peaks



class Filters:
    def __init__(self):
        pass
    

    def moving_average(self, time, signal, window_size = 10):
        filtered_signal = np.convolve(signal, np.ones(window_size)/window_size, mode='same')

        return filtered_signal


    def butter_filter(self, time, signal, order = 4):
        """
            signal   : 1D numpy array (PPG signal)
            fs     : Sampling frequency in Hz
            cutoff : Cutoff frequency (Hz) — single value or tuple for bandpass
            btype  : 'low', 'high', or 'bandpass'
            order  : Filter order (typical: 2-5)
        """

        # low = 0.5
        # high = 10

        # get the most frequent interval between consecutive timestamps
        unique, counts = np.unique(np.diff(time), return_counts = True)
        most_frequent = unique[np.argmax(counts)]
        # convert to frequency 
        fs = 1/(most_frequent*1e-3)
        print (f'Signal Frequency = {fs:.3f} Hz')
        print ('')

        b, a = butter(order, [0.528, 8.0], btype = 'bandpass', fs = fs)    # Charlton Paper.
        w, h = freqz(b, a, fs = fs)
        filtered_signal = filtfilt(b, a, signal)
       
        return filtered_signal
    

    def cheby2_filter(self, time, signal, order = 4, rs = 40):
        """
            signal   : 1D numpy array (PPG signal)
            fs     : Sampling frequency in Hz
            cutoff : Cutoff frequency (Hz)
            btype  : 'low', 'high', or 'bandpass'
            order  : Filter order (typical: 2-5)
            rs     : Transition band/ Min attenuation in the stopband (typical: 3-40)
        """

        # get the most frequent interval between consecutive timestamps
        unique, counts = np.unique(np.diff(time), return_counts = True)
        most_frequent = unique[np.argmax(counts)]
        # convert to frequency 
        fs = 1/(most_frequent*1e-3)
        print (f'Signal Frequency = {fs:.3f} Hz')
        print ('')

        sos = cheby2(order, rs, [0.528, 8.0], btype='bandpass', fs=fs, output='sos')
        filtered_signal = sosfiltfilt(sos, signal)
        
        return filtered_signal


    def _find_peaks(self, time, signal):
        peaks, _ = find_peaks(signal, height = np.mean(signal))
        peak_times = time[peaks]
        return peak_times, signal[peaks]


xqrs = XQRS()
filters = Filters()