import os
import sys
from pathlib import Path

# Allow "src" package imports when run as script (e.g. python3 src/peak_correction.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np
import pandas as pd
import matplotlib
# macOS defaults to the "macosx" backend, which cannot position windows
# (they always land on the Main Display) and does not cleanly destroy the
# previous figure window. TkAgg matches the Linux behavior and supports both.
if sys.platform == "darwin" and matplotlib.get_backend().lower() == "macosx":
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass  # fall back to whatever is available
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector


def _place_window(fig):
    """Move a figure window to a target monitor and clear stale windows.

    The offset is read from the HRV_FIG_OFFSET env var as "+X+Y" (Tk geometry,
    logical points in a single virtual desktop spanning all monitors). Default
    keeps the window on the primary display. Example for a monitor to the right
    of a Retina main display: export HRV_FIG_OFFSET="+1728+0".
    """
    offset = os.environ.get("HRV_FIG_OFFSET", "+80+80")
    try:
        mgr = fig.canvas.manager
        win = getattr(mgr, "window", None)
        if win is not None and hasattr(win, "wm_geometry"):
            win.wm_geometry(offset)  # TkAgg
        elif win is not None and hasattr(win, "move"):
            # Qt fallback: "+X+Y" -> move(X, Y)
            x, y = (int(v) for v in offset.replace("+", " +").split())
            win.move(x, y)
    except Exception:
        pass  # positioning is best-effort; never block the plot
from src.utils import filters, xqrs
from scipy.signal import find_peaks
from src.metrics import get_statistics

class PeakCorrection:
    """
    A pipeline for loading PPG singal, detectiong peaks,
    and interactively correcting PPG peaks using GUI.

    This class is designed for HRV analysis workflows where accurate 
    pulse peak detection in PPG signals
    is essential for reliable HRV metrics.
    """

    def __init__(self):
        pass

    def get_data(self, csv_file_path, plot=False):
        """
        Load raw PPG data from a folder containing bangle.csv (PPG).
        If polar.csv (ECG) is present with the same column names (timestamp_ms, value),
        load it too and detect ECG R-peaks with XQRS.

        Args:
            csv_file_path (str): Path to the folder containing bangle.csv (and optionally polar.csv).
        """
        self.data_loc = csv_file_path
        bangle_path = os.path.join(self.data_loc, 'bangle.csv')
        polar_path = os.path.join(self.data_loc, 'polar.csv')

        if not os.path.exists(bangle_path):
            raise FileNotFoundError(f"PPG file not found: {bangle_path}")

        # Load PPG (bangle)
        ppg_data = pd.read_csv(bangle_path)
        self.time_ppg = (ppg_data['timestamp_ms'] - ppg_data['timestamp_ms'].iloc[0]).to_numpy()
        self.ppg = ppg_data['value'].to_numpy()

        # Optional ECG (polar) - same column names
        self.has_ecg = os.path.exists(polar_path)
        if self.has_ecg:
            ecg_data = pd.read_csv(polar_path)
            self.time_ecg = (ecg_data['timestamp_ms'] - ecg_data['timestamp_ms'].iloc[0]).to_numpy()
            self.ecg = ecg_data['value'].to_numpy()
            self.peak_times_ecg, self.peak_values_ecg = xqrs.find_peaks(self.time_ecg, self.ecg, search_window=40, refinement=True)
        else:
            self.time_ecg = self.ecg = self.peak_times_ecg = self.peak_values_ecg = None
        
        


        if plot:
            fig, axes = plt.subplots(2 if self.has_ecg else 1, 1, figsize=(15, 4 * (2 if self.has_ecg else 1)))
            if not self.has_ecg:
                axes = [axes]
            axes[0].plot(self.time_ppg, self.ppg, 'r-', lw=1)
            axes[0].set_title('Raw PPG (bangle)')
            axes[0].set_xlabel('Time (ms)')
            axes[0].set_ylabel('PPG Value')
            axes[0].grid(True)
            if self.has_ecg:
                axes[1].plot(self.time_ecg, self.ecg, 'b-', lw=1)
                axes[1].set_title('Raw ECG (polar)')
                axes[1].set_xlabel('Time (ms)')
                axes[1].set_ylabel('ECG Value')
                axes[1].grid(True)
            plt.tight_layout()
            _place_window(fig)
            plt.show()
            plt.close(fig)


    def get_peaks(self, filter_type = 'Chebyshev'):
        """
        Automatically detect peaks in PPG signal using filtering and peak detection.

        Args:
            filter_type (str): Type of filter for processing PPG signal. (Butterworth or Chebyshev)
        """

        if filter_type.lower() == 'butterworth':
            print('\nUsing Butterworth Type-II Filter')
            print('')
            self.filtered_ppg = filters.butter_filter(self.time_ppg, self.ppg, order=4)

        elif filter_type.lower() == 'chebyshev':
            print('\nUsing Chebyshev Type-II Filter')
            print('')
            self.filtered_ppg = filters.cheby2_filter(self.time_ppg, self.ppg, order=4, rs=40)
            
        # Indices for each peak.
        # Enforce a refractory period so dicrotic notches / shoulders are not
        # detected as extra beats. 200 bpm ceiling => no two real beats closer
        # than 300 ms; this never merges genuinely close beats.
        min_rr_ms = 300  # 200 bpm ceiling
        fs = 1000.0 / np.median(np.diff(self.time_ppg))  # samples/sec (time_ppg in ms)
        distance = max(1, int(round(min_rr_ms / 1000.0 * fs)))
        self.refined_peaks_ppg, _ = find_peaks(
            self.filtered_ppg, height=np.mean(self.filtered_ppg), distance=distance
        )

        self.peak_times_ppg = self.time_ppg[self.refined_peaks_ppg]


        # Plot detected peaks (add ECG when present)
        nrows = 3 if self.has_ecg else 2
        fig, axes = plt.subplots(nrows=nrows, figsize=(25, 4 * nrows), sharex=True)
        ax1, ax2 = axes[0], axes[1]

        # Raw PPG with peaks
        ax1.plot(self.time_ppg, self.ppg, color='red', lw=1, label='Raw PPG')
        ax1.scatter(self.peak_times_ppg, self.ppg[self.refined_peaks_ppg], marker='x', color='black')
        ax1.set_title('Raw PPG Signal with Detected Peaks')
        ax1.legend()
        ax1.grid(which='major', linestyle='--', linewidth=0.7)
        ax1.minorticks_on()
        ax1.grid(which='minor', linestyle=':', linewidth=0.4)

        # Filtered PPG with peaks
        ax2.plot(self.time_ppg, self.filtered_ppg, color='blue', lw=1, label='Filtered PPG')
        ax2.scatter(self.peak_times_ppg, self.filtered_ppg[self.refined_peaks_ppg], marker='x', color='black')
        ax2.set_title('Filtered PPG Signal with Detected Peaks')
        ax2.legend()
        ax2.grid(which='major', linestyle='--', linewidth=0.7)
        ax2.minorticks_on()
        ax2.grid(which='minor', linestyle=':', linewidth=0.4)

        # ECG with detected R-peaks when present
        if self.has_ecg:
            ax3 = axes[2]
            ax3.plot(self.time_ecg, self.ecg, color='green', lw=1, label='ECG (polar)')
            #peak_idx_ecg = np.clip(np.searchsorted(self.time_ecg, self.peak_times_ecg, side='left'), 0, len(self.time_ecg) - 1)
            ax3.scatter(self.peak_times_ecg, self.peak_values_ecg, marker='x', color='black')
            ax3.set_title('ECG Signal with Detected R-peaks')
            ax3.legend()
            ax3.grid(which='major', linestyle='--', linewidth=0.7)
            ax3.minorticks_on()
            ax3.grid(which='minor', linestyle=':', linewidth=0.4)
            ax3.set_xlabel('Time (ms)')

        plt.tight_layout()
        _place_window(fig)
        plt.show()
        plt.close(fig)


    def remove_unusable_signal(self):
        """
            GUI tool to remove unusable parts in the PPG signal.
            Shows both raw and filtered PPG to guide cleaning.
            When ECG (polar) is present, also shows ECG so the same regions apply to both.
        """
        nrows = 3 if self.has_ecg else 2
        fig, axes = plt.subplots(nrows=nrows, figsize=(25, 4 * nrows), sharex=True)
        if nrows == 2:
            ax1, ax2 = axes
        else:
            ax1, ax2, ax3 = axes

        # Plot Raw PPG (reference)
        line_ppg_raw, = ax1.plot(self.time_ppg, self.ppg, color='red', lw=1, label='Raw PPG')
        markers_ppg_raw = ax1.scatter(self.peak_times_ppg, self.ppg[self.refined_peaks_ppg], marker='x', color='black', label='Peaks')
        ax1.set_title('Raw PPG Signal (Reference)')
        ax1.legend()
        ax1.grid(which='major', linestyle='--', linewidth=0.7)
        ax1.minorticks_on()
        ax1.grid(which='minor', linestyle=':', linewidth=0.4)

        # Plot Filtered PPG — select regions here
        line_ppg_filtered, = ax2.plot(self.time_ppg, self.filtered_ppg, color='blue', lw=1, label='Filtered PPG')
        markers_ppg_filtered = ax2.scatter(self.peak_times_ppg, self.filtered_ppg[self.refined_peaks_ppg], marker='x', color='black', label='Peaks')
        ax2.set_title('Filtered PPG — Select Unusable Regions Here')
        ax2.legend()
        ax2.grid(which='major', linestyle='--', linewidth=0.7)
        ax2.minorticks_on()
        ax2.grid(which='minor', linestyle=':', linewidth=0.4)

        # Plot ECG when present (same regions will be removed)
        if self.has_ecg:
            ax3.plot(self.time_ecg, self.ecg, color='green', lw=1, label='ECG (polar)')
            # Nearest sample index for each R-peak time (peak_times may not exactly match time_ecg)
            peak_idx = np.clip(np.searchsorted(self.time_ecg, self.peak_times_ecg, side='left'), 0, len(self.time_ecg) - 1)
            ax3.scatter(self.peak_times_ecg, self.ecg[peak_idx], marker='x', color='black', label='R-peaks')
            ax3.set_title('ECG — same regions will be removed for apples-to-apples comparison')
            ax3.legend()
            ax3.grid(which='major', linestyle='--', linewidth=0.7)
            ax3.minorticks_on()
            ax3.grid(which='minor', linestyle=':', linewidth=0.4)
            ax3.set_xlabel('Time (ms)')

        self.remove_regions = []  # list to store (xmin, xmax) to remove

        def onselect(xmin, xmax):
            xmin, xmax = xmin.item(), xmax.item()
            if xmin < 0:
                xmin = 0
            self.remove_regions.append((xmin, xmax))
            ax1.axvspan(xmin, xmax, color='red', alpha=0.3)
            ax2.axvspan(xmin, xmax, color='red', alpha=0.3)
            if self.has_ecg:
                ax3.axvspan(xmin, xmax, color='red', alpha=0.3)
            fig.canvas.draw()

        span = SpanSelector(
            ax2,
            onselect,
            'horizontal',
            useblit=True,
            props=dict(alpha=0.5, facecolor='red')
        )

        print("Select unusable regions on the filtered PPG plot using mouse. Close the window when done.")
        _place_window(fig)
        plt.show()
        plt.close(fig)

        # After selection, remove all the selected regions from signals.
        def mask_signal(time, regions):
            mask = np.ones_like(time, dtype=bool)
            for xmin, xmax in regions:
                mask &= ~((time >= xmin) & (time <= xmax))
            return mask
    

        # Create mask
        ppg_mask = mask_signal(self.time_ppg, self.remove_regions)

        # Save originals for later mapping
        self.time_ppg_orig = self.time_ppg.copy()
        self.ppg_orig = self.ppg.copy()
        self.filtered_ppg_orig = self.filtered_ppg.copy()
        self.refined_peaks_ppg_orig = self.refined_peaks_ppg.copy()

        # Apply mask
        self.time_ppg = self.time_ppg[ppg_mask]
        self.ppg = self.ppg[ppg_mask]
        self.filtered_ppg = self.filtered_ppg[ppg_mask]

        # Get times of original peaks
        refined_peaks_ppg_times = self.time_ppg_orig[self.refined_peaks_ppg_orig]

        # Keep only those peaks whose time remains in masked signal
        self.refined_peaks_ppg = np.where(np.isin(self.time_ppg, refined_peaks_ppg_times))[0]

        # Apply same remove_regions to ECG when present so PPG and ECG are comparable (apples to apples)
        if self.has_ecg:
            self.time_ecg_orig = self.time_ecg.copy()
            self.ecg_orig = self.ecg.copy()
            self.peak_times_ecg_orig = self.peak_times_ecg.copy()
            ecg_mask = mask_signal(self.time_ecg, self.remove_regions)
            self.time_ecg = self.time_ecg[ecg_mask]
            self.ecg = self.ecg[ecg_mask]
            # Keep only ECG peaks that fall outside removed regions
            peak_keep = np.ones(len(self.peak_times_ecg_orig), dtype=bool)
            for xmin, xmax in self.remove_regions:
                peak_keep &= ~((self.peak_times_ecg_orig >= xmin) & (self.peak_times_ecg_orig <= xmax))
            self.peak_times_ecg = self.peak_times_ecg_orig[peak_keep]

        print(f"Removed {len(self.remove_regions)} region(s) from signals.")
        print ('')


    def correct_peaks(self):
        """
        Launch an interactive matplotlib GUI for manual correction of detected PPG and (optionally) ECG peaks.

        Displays:
            - Raw PPG (reference), Filtered PPG (editable), and optionally ECG (editable when polar present).

        Interaction:
            - On Filtered PPG: Left click add PPG peak, Right click remove PPG peak.
            - On ECG: Left click add R-peak, Right click remove R-peak.
            - Close window to finalize.

        Side Effects:
            - self.corrected_peaks_ppg, self.corrected_peak_times_ppg
            - When has_ecg: self.corrected_peak_times_ecg
        """
        press_event = {'x': None, 'y': None}
        click_threshold = 5  # pixels

        x, y = self.time_ppg, self.ppg
        y_filtered = self.filtered_ppg
        peak_indices = self.refined_peaks_ppg.copy()
        # ECG: work with peak times (ms); copy so we can mutate
        if self.has_ecg:
            time_ecg, ecg_sig = self.time_ecg, self.ecg
            peak_times_ecg = self.peak_times_ecg.copy()
        else:
            time_ecg = ecg_sig = peak_times_ecg = None

        nrows = 3 if self.has_ecg else 2
        fig, axes = plt.subplots(nrows=nrows, figsize=(25, 4 * nrows), sharex=True)
        ax1, ax2 = axes[0], axes[1]

        # Raw PPG (reference only)
        line_raw, = ax1.plot(x, y, color='red', lw=1, label='Raw PPG')
        scatter_raw = ax1.scatter(x[peak_indices], y[peak_indices], c='k', marker='x', label='Peaks')
        ax1.set_title("Raw PPG (Reference Only)")
        ax1.legend()
        ax1.grid(which='major', linestyle='--', linewidth=0.7)
        ax1.minorticks_on()
        ax1.grid(which='minor', linestyle=':', linewidth=0.4)

        # Filtered PPG (interactive)
        line_filtered, = ax2.plot(x, y_filtered, color='blue', lw=1, label='Filtered PPG')
        scatter_filtered = ax2.scatter(x[peak_indices], y_filtered[peak_indices], c='k', marker='x', label='Peaks')
        ax2.set_title("Filtered PPG (Left: Add peak, Right: Remove peak)")
        ax2.legend()
        ax2.grid(which='major', linestyle='--', linewidth=0.7)
        ax2.minorticks_on()
        ax2.grid(which='minor', linestyle=':', linewidth=0.4)

        scatter_ecg = None
        if self.has_ecg:
            ax3 = axes[2]
            ax3.plot(time_ecg, ecg_sig, color='green', lw=1, label='ECG (polar)')
            peak_idx_ecg = np.clip(np.searchsorted(time_ecg, peak_times_ecg, side='left'), 0, len(time_ecg) - 1)
            scatter_ecg = ax3.scatter(peak_times_ecg, ecg_sig[peak_idx_ecg], c='k', marker='x', label='R-peaks')
            ax3.set_title("ECG (Left: Add R-peak, Right: Remove R-peak). Close window when done.")
            ax3.legend()
            ax3.grid(which='major', linestyle='--', linewidth=0.7)
            ax3.minorticks_on()
            ax3.grid(which='minor', linestyle=':', linewidth=0.4)
            ax3.set_xlabel('Time (ms)')

        def ecg_y_at_times(times):
            idx = np.clip(np.searchsorted(time_ecg, times, side='left'), 0, len(time_ecg) - 1)
            return ecg_sig[idx]

        def update_plot():
            scatter_raw.set_offsets(np.c_[x[peak_indices], y[peak_indices]])
            scatter_filtered.set_offsets(np.c_[x[peak_indices], y_filtered[peak_indices]])
            if self.has_ecg and scatter_ecg is not None:
                scatter_ecg.set_offsets(np.c_[peak_times_ecg, ecg_y_at_times(peak_times_ecg)])
            fig.canvas.draw_idle()

        def on_press(event):
            if event.inaxes == ax2 or (self.has_ecg and event.inaxes == axes[2]):
                press_event['x'], press_event['y'] = event.x, event.y

        def on_release(event):
            if event.xdata is None:
                return
            if event.inaxes != ax2 and not (self.has_ecg and event.inaxes == axes[2]):
                return
            # On some macOS/Tk backends the right-button PRESS event is never
            # delivered, so press_event still holds the previous left-click's
            # coordinates. Treat a release with no fresh matching press as an
            # in-place click, and clear the stored press afterwards so stale
            # coordinates can't leak into the next click.
            if press_event['x'] is None:
                dx = dy = 0
            else:
                dx = abs(event.x - press_event['x'])
                dy = abs(event.y - press_event['y'])
            press_event['x'] = press_event['y'] = None
            if dx > click_threshold or dy > click_threshold:
                return

            click_x = event.xdata
            nonlocal peak_indices, peak_times_ecg

            if event.inaxes == ax2:
                # PPG peak edit
                if event.button == 1:
                    idx = np.argmin(np.abs(x - click_x))
                    if idx not in peak_indices:
                        peak_indices = np.sort(np.append(peak_indices, idx))
                        print(f"Added PPG peak at index {idx}, time {x[idx]:.2f} ms")
                        update_plot()
                elif event.button in (2, 3) and len(peak_indices) > 0:
                    nearest_idx = np.argmin(np.abs(x[peak_indices] - click_x))
                    print(f"Removed PPG peak at time {x[peak_indices[nearest_idx]]:.2f} ms")
                    peak_indices = np.delete(peak_indices, nearest_idx)
                    update_plot()

            elif self.has_ecg and event.inaxes == axes[2]:
                # ECG peak edit (click_x is time in ms)
                if event.button == 1:
                    # Add R-peak at nearest sample time
                    idx = np.argmin(np.abs(time_ecg - click_x))
                    t = time_ecg[idx]
                    if len(peak_times_ecg) == 0 or np.min(np.abs(peak_times_ecg - t)) > 1e-6:
                        peak_times_ecg = np.sort(np.append(peak_times_ecg, t))
                        print(f"Added ECG peak at time {t:.2f} ms")
                        update_plot()
                elif event.button in (2, 3) and len(peak_times_ecg) > 0:
                    nearest_idx = np.argmin(np.abs(peak_times_ecg - click_x))
                    print(f"Removed ECG peak at time {peak_times_ecg[nearest_idx]:.2f} ms")
                    peak_times_ecg = np.delete(peak_times_ecg, nearest_idx)
                    update_plot()

        fig.canvas.mpl_connect('button_press_event', on_press)
        fig.canvas.mpl_connect('button_release_event', on_release)
        _place_window(fig)
        plt.show()
        plt.close(fig)

        self.corrected_peaks_ppg = peak_indices
        self.corrected_peak_times_ppg = x[peak_indices]
        print(f"\nTotal PPG peaks after correction: {len(self.corrected_peaks_ppg)}")
        if self.has_ecg:
            self.corrected_peak_times_ecg = peak_times_ecg
            print(f"Total ECG peaks after correction: {len(self.corrected_peak_times_ecg)}")


    def save_data(self):
        folder_name = os.path.basename(self.data_loc.rstrip("/"))
        save_path  = os.path.join(self.data_loc, f'{folder_name}.npz')

        save_kw = dict(
            # Masked PPG signals (final segment used for analysis)
            time_ppg_masked=self.time_ppg,

            ppg_masked=self.ppg,    # masked original ppg
            filtered_ppg_masked=self.filtered_ppg,    # masked filtered ppg

            # Corrected PPG peaks (indices into masked arrays for easy plotting)
            corrected_ppg_peak_idx=self.corrected_peaks_ppg,
            corrected_ppg_peak_times=self.corrected_peak_times_ppg,

            mask_regions=self.remove_regions,
        )
        if getattr(self, 'has_ecg', False):
            save_kw['time_ecg_masked'] = self.time_ecg    # masked original ecg time
            save_kw['ecg_masked'] = self.ecg    # masked original ecg
            save_kw['peak_times_ecg_masked'] = self.peak_times_ecg    # masked original ecg peak times

            # ECG peak indices into masked arrays (for plotting: ecg_masked[idx])
            peak_idx_ecg = np.clip(
                np.searchsorted(self.time_ecg, self.peak_times_ecg, side='left'),
                0, len(self.time_ecg) - 1
            )
            save_kw['peak_idx_ecg_masked'] = peak_idx_ecg
            if getattr(self, 'corrected_peak_times_ecg', None) is not None:
                save_kw['corrected_peak_times_ecg'] = self.corrected_peak_times_ecg
                save_kw['corrected_peak_idx_ecg'] = np.clip(
                    np.searchsorted(self.time_ecg, self.corrected_peak_times_ecg, side='left'),
                    0, len(self.time_ecg) - 1
                )
        np.savez(save_path, **save_kw)
        print(f"Saved corrected data to {save_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run peak detection and manual correction on PPG signal.")
    parser.add_argument("--data_loc", type=str, required=True, help="Path to folder containing bangle.csv (PPG) and optionally polar.csv (ECG)")
    parser.add_argument("--plot", action='store_true', help="Plot raw data.")
    parser.add_argument("--filter_type", type=str, required=True, help="PPG filter type (Butterworth or Chebyshev)")
    parser.add_argument("--correct_peaks", action='store_true', help="Enable manual correction GUI for PPG peaks.")
    parser.add_argument("--save", action='store_true', help="Save corrected peaks and signals.")
    args = parser.parse_args()

    pipeline = PeakCorrection()
    pipeline.get_data(args.data_loc, plot=args.plot)
    pipeline.get_peaks(args.filter_type)
    pipeline.remove_unusable_signal()

    if args.correct_peaks:
        pipeline.correct_peaks()

    _corrected = getattr(pipeline, 'corrected_peak_times_ppg', None)
    ppg_peak_times = _corrected if _corrected is not None else pipeline.peak_times_ppg
    _ecg_corrected = getattr(pipeline, 'corrected_peak_times_ecg', None)
    ecg_peak_times = (_ecg_corrected if _ecg_corrected is not None else pipeline.peak_times_ecg) if getattr(pipeline, 'has_ecg', False) else None
    get_statistics(pipeline.data_loc, ppg_peak_times, pipeline.remove_regions, peak_times_ecg=ecg_peak_times)

    if args.save:
        pipeline.save_data()