import os
import numpy as np

def compute_rr_intervals(peak_times, remove_regions):
        """
        Compute RR intervals from peak times, excluding intervals that span removed regions.

        Args:
            peak_times (np.ndarray): 1D array of timestamps (PPG peaks in ms)
            remove_regions (list of (float, float)): List of time intervals that were removed.

        Returns:
            rr_intervals (list): RR intervals computed only within continuous segments.
        """

        rr_intervals = []

        # sort remove_regions just in case
        remove_regions = sorted(remove_regions, key=lambda x:x[0])

        #print (f"\nRemoved regions: {remove_regions}")

        # Iterate over peak intervals
        for i in range(len(peak_times) - 1):
            t1 = peak_times[i]
            t2 = peak_times[i+1]

            # Check if t1 to t2 crosses a removed region
            crosses_gap = False
            for start, end in remove_regions:
                if t1 < start < t2 or t1 < end < t2 or (t1 >= start and t1 <= end) or (t2 >= start and t2 <= end):
                    crosses_gap = True
                    #print (f'Gap Crossed. Not computing RR between {t1:.3f} and {t2:.3f}')
                    break
            
            if not crosses_gap:
                rr_intervals.append((t2 - t1).item())

        return rr_intervals


def hrv_metrics(rr_intervals):
        if len(rr_intervals) < 2:
            return np.nan, np.nan, np.nan, np.nan

        # RMSSD
        diff_rr = np.diff(rr_intervals)
        rmssd = np.sqrt(np.mean(diff_rr**2))

        # SDNN
        sdnn = np.std(rr_intervals, ddof=1)

        # pNN20
        pnn20 = (np.sum(np.abs(diff_rr) > 20) / len(diff_rr) ) * 100

        # pNN50
        pnn50 = (np.sum(np.abs(diff_rr) > 50) / len(diff_rr) ) * 100

        return rmssd.item(), sdnn.item(), pnn20.item(), pnn50.item()

    
def get_statistics(data_loc, peak_times_ppg, remove_regions, peak_times_ecg=None):
    """
    Compute HRV metrics (RMSSD, SDNN, pNN20, pNN50) from peak times and write to console and hrv_log.txt.
    If peak_times_ecg is provided (polar/ECG present), report metrics for both ECG and PPG.

    https://knowledge.time2tri.me/en/articles/main-hrv-parameters-part-1-time-related-parameters
    """
    rr_ppg = compute_rr_intervals(peak_times_ppg, remove_regions)
    rmssd_ppg, sdnn_ppg, pnn20_ppg, pnn50_ppg = hrv_metrics(rr_ppg)

    log_lines = []
    print('======================================================================')
    if peak_times_ecg is not None:
        rr_ecg = compute_rr_intervals(peak_times_ecg, remove_regions)
        rmssd_ecg, sdnn_ecg, pnn20_ecg, pnn50_ecg = hrv_metrics(rr_ecg)
        print('ECG (polar):')
        print(f'  RMSSD: {rmssd_ecg:.3f}  SDNN: {sdnn_ecg:.3f}  pNN20: {pnn20_ecg:.3f}  pNN50: {pnn50_ecg:.3f}')
        print('PPG (bangle):')
        print(f'  RMSSD: {rmssd_ppg:.3f}  SDNN: {sdnn_ppg:.3f}  pNN20: {pnn20_ppg:.3f}  pNN50: {pnn50_ppg:.3f}')
        log_lines.extend([
            f'ECG RMSSD: {rmssd_ecg:.3f}', f'ECG SDNN: {sdnn_ecg:.3f}', f'ECG pNN20: {pnn20_ecg:.3f}', f'ECG pNN50: {pnn50_ecg:.3f}',
            f'PPG RMSSD: {rmssd_ppg:.3f}', f'PPG SDNN: {sdnn_ppg:.3f}', f'PPG pNN20: {pnn20_ppg:.3f}', f'PPG pNN50: {pnn50_ppg:.3f}',
        ])
    else:
        print(f'RMSSD PPG: {rmssd_ppg:.3f}  SDNN PPG: {sdnn_ppg:.3f}  pNN20 PPG: {pnn20_ppg:.3f}  pNN50 PPG: {pnn50_ppg:.3f}')
        log_lines.extend([
            f'RMSSD PPG: {rmssd_ppg:.3f}', f'SDNN PPG: {sdnn_ppg:.3f}', f'pNN20 PPG: {pnn20_ppg:.3f}', f'pNN50 PPG: {pnn50_ppg:.3f}',
        ])
    print('======================================================================')

    log_path = os.path.join(data_loc, 'hrv_log.txt')
    with open(log_path, 'a') as f:
        for line in log_lines:
            f.write(line + '\n')