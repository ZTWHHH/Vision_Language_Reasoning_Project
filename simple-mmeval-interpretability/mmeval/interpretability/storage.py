"""Persist per-sample attention analysis records as .pt files."""

import os
import csv
import fcntl
import torch
from typing import Dict, Any, List, Optional


class AttentionStorage:
    """Manages per-sample .pt files and a CSV manifest.

    Directory layout::

        {base_dir}/
        ├── manifest.csv
        ├── 0000.pt
        ├── 0001.pt
        └── ...
    """

    MANIFEST_FIELDS = [
        "eval_id", "id", "batch_id", "concept_type", "stage_lvl",
        "gold_letter", "pred_letter", "response", "gold_answer",
        "vqa_accuracy", "correct",
        "top1_top2_margin", "decision_pos",
        "total_seq_len", "total_visual_tokens", "total_text_tokens",
        "model_name", "run_id",
    ]

    def __init__(self, base_dir: str, rank: int = 0):
        self.base_dir = base_dir
        self.rank = rank
        os.makedirs(base_dir, exist_ok=True)
        self._manifest_rows: List[Dict[str, Any]] = []

    def _pt_path(self, eval_id: int) -> str:
        return os.path.join(self.base_dir, f"{eval_id:06d}.pt")

    def sample_exists(self, eval_id: int) -> bool:
        return os.path.exists(self._pt_path(eval_id))

    def save_sample(self, eval_id: int, record: Dict[str, Any]) -> None:
        """Save a single sample record (metadata + tensors) as a .pt file."""
        torch.save(record, self._pt_path(eval_id))

        row = {k: record.get(k) for k in self.MANIFEST_FIELDS}
        row["eval_id"] = eval_id
        self._manifest_rows.append(row)

    def flush_manifest(self) -> None:
        """Append buffered manifest rows to a shared CSV manifest.

        Multiple shards may call this concurrently. We guard writes with
        an exclusive file lock so all rows go into one ``manifest.csv``
        without interleaving or duplicate headers.
        """
        if not self._manifest_rows:
            return

        path = os.path.join(self.base_dir, "manifest.csv")
        with open(path, "a+", newline="") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0, os.SEEK_END)
                is_empty = (f.tell() == 0)
                writer = csv.DictWriter(f, fieldnames=self.MANIFEST_FIELDS)
                if is_empty:
                    writer.writeheader()
                writer.writerows(self._manifest_rows)
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        self._manifest_rows.clear()

    @staticmethod
    def merge_results(base_dir: str, output_path: Optional[str] = None) -> Dict:
        """Load all per-sample .pt files and merge into a single dict.

        Parameters
        ----------
        base_dir : str
            Directory containing per-sample .pt files.
        output_path : str, optional
            If provided, saves the merged dict as a .pt file.

        Returns
        -------
        dict mapping eval_id (int) -> sample record
        """
        merged = {}
        pt_files = sorted(
            f for f in os.listdir(base_dir) if f.endswith(".pt") and f[:-3].isdigit()
        )
        for fname in pt_files:
            record = torch.load(
                os.path.join(base_dir, fname), map_location="cpu", weights_only=False
            )
            eval_id = int(fname[:-3])
            merged[eval_id] = record

        if output_path:
            torch.save(merged, output_path)

        return merged
