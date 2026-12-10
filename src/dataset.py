import math
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Subset

from src.exclusions import find_project_recordings
from src.identity import subject_id
from src.splits import grouped_kfold


def _last_finite(text, key):
    """hrv_log.txt can be appended more than once; take the last finite value."""
    matches = re.findall(rf"{re.escape(key)}:\s*(\S+)", text)
    for raw in reversed(matches):
        try:
            val = float(raw)
        except ValueError:
            continue
        if math.isfinite(val):
            return val
    return None


def create_dataset(data_dir, train_ratio = 0.7, val_ratio = 0.15, test_ratio = 0.15, random_seed = 0):
    """Split into train/val/test without letting a subject span two splits.

    Subject identity explains a large share of SDNN variance (ICC ~0.57), and
    each subject contributes 5-10 recordings, so the previous record-level
    `random_split` put the same person in train and test and inflated every
    metric computed from it. Splitting is now grouped by subject.

    The ratios are honoured in *subject* count rather than recording count, so
    the realised recording proportions vary slightly with how many recordings
    each subject contributed.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum to 1."

    dataset = LoadDataset(data_dir)
    groups = dataset.subjects()

    # Build subject-disjoint blocks with a k-fold whose fold count gives the
    # finest granularity the requested ratios need, then pack folds into splits.
    n_folds = max(2, round(1.0 / min(r for r in (train_ratio, val_ratio, test_ratio) if r > 0)))
    folds = grouped_kfold(groups, n_folds=n_folds, seed=random_seed)
    test_blocks = [sorted(set(te)) for _, te in folds]

    n_test = max(1, round(n_folds * test_ratio))
    n_val = max(1, round(n_folds * val_ratio))
    if n_test + n_val >= n_folds:
        raise ValueError("ratios leave no folds for training; use a coarser split")

    test_idx = [i for b in test_blocks[:n_test] for i in b]
    val_idx = [i for b in test_blocks[n_test:n_test + n_val] for i in b]
    train_idx = [i for b in test_blocks[n_test + n_val:] for i in b]

    for name, a, b in (("train/val", train_idx, val_idx),
                       ("train/test", train_idx, test_idx),
                       ("val/test", val_idx, test_idx)):
        shared = {groups[i] for i in a} & {groups[i] for i in b}
        assert not shared, f"subject leakage across {name}: {sorted(shared)[:5]}"

    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)


class LoadDataset(Dataset):
    def __init__(self, data_dir, transform = None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        # Allowlist-based discovery: only Day_<n>_<Mom|Teen> cohorts. The former
        # filter tested `"At_Home" not in p.parts`, which stopped excluding
        # anything once that directory was renamed and let 931 recordings through.
        self.npz_files = find_project_recordings(self.data_dir)
        # Also need to extract SDNN PPG and ECG from hrv_log.txt file.
        self.file_list = []

        for file in self.npz_files:
            data = np.load(file, allow_pickle=True)
            # only append to file_list if both PPG and ECG SDNN is not NaN.
            if len(data["filtered_ppg_masked"]) == 0:
                continue

            log_path = file.parent / "hrv_log.txt"
            if not log_path.exists():
                continue

            text = log_path.read_text()
            ecg_sdnn = _last_finite(text, "ECG SDNN")
            ppg_sdnn = _last_finite(text, "PPG SDNN")
            if ppg_sdnn is None:
                ppg_sdnn = _last_finite(text, "SDNN PPG")

            if ecg_sdnn is None or ppg_sdnn is None:
                continue

            self.file_list.append({
                "npz_path": file,
                "ecg_sdnn": ecg_sdnn,
                "ppg_sdnn": ppg_sdnn,
            })

    def subjects(self):
        """Subject id per record, parallel to `file_list` - the grouping key
        every split in this project must use."""
        return [subject_id(rec["npz_path"]) for rec in self.file_list]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        rec = self.file_list[idx]
        data = np.load(rec["npz_path"], allow_pickle=True)
        time_ppg_masked = np.asarray(data["time_ppg_masked"], dtype=np.float32)
        #ppg_masked = np.asarray(data["ppg_masked"], dtype=np.float32)
        filtered_ppg_masked = np.asarray(data["filtered_ppg_masked"], dtype=np.float32)
        corrected_ppg_peak_idx = np.asarray(data["corrected_ppg_peak_idx"], dtype=np.int32)
  
        mask_regions = np.asarray(data["mask_regions"], dtype=np.float32)
        time_ecg_masked = np.asarray(data["time_ecg_masked"], dtype=np.float32)
        ecg_masked = np.asarray(data["ecg_masked"], dtype=np.float32)

        corrected_peak_times_ecg = np.asarray(data["corrected_peak_times_ecg"], dtype=np.float32)
        corrected_peak_idx_ecg = np.asarray(data["corrected_peak_idx_ecg"], dtype=np.int32)

        if self.transform is not None:
            filtered_ppg_masked = self.transform(filtered_ppg_masked)

        return {
            "time_ppg_masked": torch.from_numpy(np.asarray(time_ppg_masked, dtype=np.float32)),
            #"ppg_masked": torch.from_numpy(np.asarray(ppg_masked, dtype=np.float32)),
            "filtered_ppg_masked": torch.from_numpy(np.asarray(filtered_ppg_masked, dtype=np.float32)),
            "corrected_ppg_peak_idx": torch.from_numpy(np.asarray(corrected_ppg_peak_idx, dtype=np.int32)),
            
            "mask_regions": torch.from_numpy(np.asarray(mask_regions, dtype=np.float32)),
            
            "time_ecg_masked": torch.from_numpy(np.asarray(time_ecg_masked, dtype=np.float32)),
            "ecg_masked": torch.from_numpy(np.asarray(ecg_masked, dtype=np.float32)),
            "corrected_peak_times_ecg": torch.from_numpy(np.asarray(corrected_peak_times_ecg, dtype=np.float32)),
            "corrected_peak_idx_ecg": torch.from_numpy(np.asarray(corrected_peak_idx_ecg, dtype=np.int32)),

            "ecg_sdnn": torch.tensor(rec["ecg_sdnn"], dtype=torch.float32),
            "ppg_sdnn": torch.tensor(rec["ppg_sdnn"], dtype=torch.float32),
            "path": str(rec["npz_path"]),
        }


def _pad_1d(tensors, padding_value = 0):
    lengths = torch.tensor([t.numel() for t in tensors], dtype=torch.long)
    if int(lengths.max()) == 0:
        padded = torch.zeros(len(tensors), 0, dtype=tensors[0].dtype)
    else:
        padded = pad_sequence(tensors, batch_first=True, padding_value=padding_value)
    mask = torch.arange(padded.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
    return padded, lengths, mask


def _as_regions(t):
    if t.numel() == 0:
        return torch.zeros(0, 2, dtype=torch.float32)
    return t.reshape(-1, 2)


def collate_fn(batch):
    """Pad variable-length arrays so recordings can be batched."""
    time_ppg, ppg_len, ppg_mask = _pad_1d([b["time_ppg_masked"] for b in batch])
    filtered_ppg, _, _ = _pad_1d([b["filtered_ppg_masked"] for b in batch])
    ppg_peak_idx, n_ppg_peaks, ppg_peak_mask = _pad_1d(
        [b["corrected_ppg_peak_idx"] for b in batch], padding_value=-1
    )

    time_ecg, ecg_len, ecg_mask = _pad_1d([b["time_ecg_masked"] for b in batch])
    ecg_masked, _, _ = _pad_1d([b["ecg_masked"] for b in batch])
    ecg_peak_times, n_ecg_peaks, ecg_peak_mask = _pad_1d(
        [b["corrected_peak_times_ecg"] for b in batch]
    )
    ecg_peak_idx, _, _ = _pad_1d(
        [b["corrected_peak_idx_ecg"] for b in batch], padding_value=-1
    )

    regions = [_as_regions(b["mask_regions"]) for b in batch]
    n_mask_regions = torch.tensor([r.size(0) for r in regions], dtype=torch.long)
    if int(n_mask_regions.max()) == 0:
        mask_regions = torch.zeros(len(batch), 0, 2, dtype=torch.float32)
    else:
        mask_regions = pad_sequence(regions, batch_first=True, padding_value=0.0)

    return {
        "time_ppg_masked": time_ppg,
        "filtered_ppg_masked": filtered_ppg,
        "ppg_mask": ppg_mask,
        "ppg_length": ppg_len,
        "corrected_ppg_peak_idx": ppg_peak_idx,
        "ppg_peak_mask": ppg_peak_mask,
        "n_ppg_peaks": n_ppg_peaks,
        "mask_regions": mask_regions,
        "n_mask_regions": n_mask_regions,
        "time_ecg_masked": time_ecg,
        "ecg_masked": ecg_masked,
        "ecg_mask": ecg_mask,
        "ecg_length": ecg_len,
        "corrected_peak_times_ecg": ecg_peak_times,
        "corrected_peak_idx_ecg": ecg_peak_idx,
        "ecg_peak_mask": ecg_peak_mask,
        "n_ecg_peaks": n_ecg_peaks,
        "ecg_sdnn": torch.stack([b["ecg_sdnn"] for b in batch]),
        "ppg_sdnn": torch.stack([b["ppg_sdnn"] for b in batch]),
        "path": [b["path"] for b in batch],
    }
