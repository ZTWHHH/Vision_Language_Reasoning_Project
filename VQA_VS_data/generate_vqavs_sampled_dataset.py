#!/usr/bin/env python3
"""Generate sampled VQA-VS datasets for mmeval local@json.

Modes:
- ood: sample each OOD subset, then deduplicate by (question, media) and merge
  concept labels.
- iid: sample from IID-Test directly (no dedup needed).

Optional controls exported from sampled base data:
- question-only: clear media and remove <image> token in prompt.
- empty-image: replace media with one fixed empty image.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


OOD_SUBSETS = [
    "KO",
    "KOP",
    "KW",
    "KWP",
    "QT",
    "QT+KO",
    "QT+KW",
    "KW+KO",
    "QT+KW+KO",
]

PROMPT_TEMPLATE = "<image> {question}\nRespond with a short answer only.\nDo not explain."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate sampled VQA-VS OOD/IID datasets for mmeval."
    )
    parser.add_argument("--mode", choices=["ood", "iid"], default="ood")

    parser.add_argument(
        "--ood_data_root",
        default="/raid/ztw/VQA-VS/data/OOD-Test",
        help="Root directory containing OOD subset folders.",
    )
    parser.add_argument(
        "--iid_data_root",
        default="/raid/ztw/VQA-VS/data/IID-Test",
        help="Directory containing IID-Test-Ques.json / IID-Test-Ans.json.",
    )
    parser.add_argument(
        "--media_root",
        default="/raid/ztw/data/VQA-VS/media",
        help="Root directory containing train2014/val2014 images.",
    )
    parser.add_argument(
        "--output",
        default="/raid/ztw/data/VQA-VS/vqa_vs_ood_sampled_9000.json",
        help="Output JSON path for sampled base dataset.",
    )
    parser.add_argument(
        "--samples_per_subset",
        type=int,
        default=1000,
        help="Samples per OOD subset (ood mode only).",
    )
    parser.add_argument(
        "--iid_sample_count",
        type=int,
        default=1000,
        help="Number of IID samples (iid mode only).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--question_only_output",
        default="",
        help="Optional output JSON path for question-only control data.",
    )
    parser.add_argument(
        "--empty_image_output",
        default="",
        help="Optional output JSON path for empty-image control data.",
    )
    parser.add_argument(
        "--empty_image_path",
        default="/raid/ztw/data/VQA-VS/media/empty_image.jpg",
        help="Absolute path used by empty-image control data.",
    )
    return parser.parse_args()


def load_json(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_aligned_qa(ques_data: List[dict], ans_data: List[dict], split_name: str) -> None:
    if len(ques_data) != len(ans_data):
        raise ValueError(
            f"{split_name}: Ques/Ans length mismatch ({len(ques_data)} vs {len(ans_data)})."
        )
    for idx, (q_item, a_item) in enumerate(zip(ques_data, ans_data)):
        if q_item["question_id"] != a_item["question_id"]:
            raise ValueError(
                f"{split_name}: question_id mismatch at index={idx}: "
                f"{q_item['question_id']} vs {a_item['question_id']}."
            )
        if q_item["image_id"] != a_item["image_id"]:
            raise ValueError(
                f"{split_name}: image_id mismatch at index={idx}: "
                f"{q_item['image_id']} vs {a_item['image_id']}."
            )


def load_ood_subset(ood_root: Path, subset: str) -> Tuple[List[dict], List[dict]]:
    subset_dir = ood_root / subset
    ques_data = load_json(subset_dir / f"OOD-Test-{subset}-Ques.json")
    ans_data = load_json(subset_dir / f"OOD-Test-{subset}-Ans.json")
    validate_aligned_qa(ques_data, ans_data, split_name=f"OOD-{subset}")
    return ques_data, ans_data


def load_iid_split(iid_root: Path) -> Tuple[List[dict], List[dict]]:
    ques_data = load_json(iid_root / "IID-Test-Ques.json")
    ans_data = load_json(iid_root / "IID-Test-Ans.json")
    validate_aligned_qa(ques_data, ans_data, split_name="IID-Test")
    return ques_data, ans_data


def resolve_image_path(image_id: int, media_root: Path) -> str:
    id12 = f"{image_id:012d}"
    train_path = media_root / "train2014" / f"COCO_train2014_{id12}.jpg"
    val_path = media_root / "val2014" / f"COCO_val2014_{id12}.jpg"
    train_exists = train_path.exists()
    val_exists = val_path.exists()

    if train_exists and val_exists:
        raise RuntimeError(
            f"Ambiguous image_id={image_id}: exists in both train2014 and val2014."
        )
    if train_exists:
        return str(train_path)
    if val_exists:
        return str(val_path)
    raise FileNotFoundError(
        f"image_id={image_id} not found under {media_root}/train2014 or val2014."
    )


def build_sample(
    q_item: dict,
    a_item: dict,
    concept_type: List[str],
    media_root: Path,
    sample_id: int,
) -> Dict:
    question = q_item["question"]
    answer = a_item["multiple_choice_answer"]
    prompt = PROMPT_TEMPLATE.format(question=question)
    return {
        "question": question,
        "media": [resolve_image_path(q_item["image_id"], media_root)],
        "answer": answer,
        "answers": a_item["answers"],
        "concept_type": concept_type,
        "label": answer,
        "type": "OE",
        "id": str(sample_id),
        "question_id": q_item["question_id"],
        "image_id": q_item["image_id"],
        "question_type": a_item["question_type"],
        "answer_type": a_item["answer_type"],
        "messages": [{"role": "user", "prompt": prompt}],
    }


def choose_sorted_indices(total: int, sample_count: int, rng: random.Random) -> List[int]:
    if total < sample_count:
        raise ValueError(f"Requested {sample_count} samples but only {total} available.")
    indices = rng.sample(range(total), sample_count)
    indices.sort()
    return indices


def deduplicate_ood_samples(samples: List[Dict]) -> List[Dict]:
    merged: "OrderedDict[Tuple[str, Tuple[str, ...]], Dict]" = OrderedDict()

    for sample in samples:
        key = (sample["question"], tuple(sample["media"]))
        concept = sample["concept_type"][0]
        if key not in merged:
            base = dict(sample)
            base["_concept_set"] = {concept}
            merged[key] = base
            continue

        existing = merged[key]
        if existing["question_id"] != sample["question_id"]:
            raise ValueError(
                "Found same question+media with different question_id: "
                f"{existing['question_id']} vs {sample['question_id']}."
            )
        if existing["image_id"] != sample["image_id"]:
            raise ValueError(
                "Found same question+media with different image_id: "
                f"{existing['image_id']} vs {sample['image_id']}."
            )
        if existing["answer"] != sample["answer"]:
            raise ValueError(
                "Found same question+media with different answers: "
                f"{existing['answer']} vs {sample['answer']}."
            )
        existing["_concept_set"].add(concept)

    deduped: List[Dict] = []
    for new_id, sample in enumerate(merged.values()):
        sample["concept_type"] = sorted(sample.pop("_concept_set"))
        sample["id"] = str(new_id)
        deduped.append(sample)
    return deduped


def make_question_only_controls(samples: Iterable[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for sample in samples:
        new_sample = dict(sample)
        new_sample["media"] = []
        messages = []
        for msg in new_sample.get("messages", []):
            msg2 = dict(msg)
            prompt = str(msg2.get("prompt", ""))
            prompt = prompt.replace("<image> ", "").replace("<image>", "").strip()
            msg2["prompt"] = prompt
            messages.append(msg2)
        new_sample["messages"] = messages
        out.append(new_sample)
    return out


def make_empty_image_controls(samples: Iterable[Dict], empty_image_path: str) -> List[Dict]:
    out: List[Dict] = []
    for sample in samples:
        new_sample = dict(sample)
        new_sample["media"] = [empty_image_path]
        out.append(new_sample)
    return out


def dump_json(path: Path, data: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def sample_ood(args: argparse.Namespace, rng: random.Random) -> Tuple[List[Dict], Dict[str, int]]:
    all_samples: List[Dict] = []
    per_subset_counts: Dict[str, int] = {}
    current_id = 0

    ood_root = Path(args.ood_data_root)
    media_root = Path(args.media_root)

    for subset in OOD_SUBSETS:
        ques_data, ans_data = load_ood_subset(ood_root, subset)
        chosen_indices = choose_sorted_indices(len(ques_data), args.samples_per_subset, rng)
        per_subset_counts[subset] = len(chosen_indices)

        for idx in chosen_indices:
            all_samples.append(
                build_sample(
                    q_item=ques_data[idx],
                    a_item=ans_data[idx],
                    concept_type=[subset],
                    media_root=media_root,
                    sample_id=current_id,
                )
            )
            current_id += 1

    return deduplicate_ood_samples(all_samples), per_subset_counts


def sample_iid(args: argparse.Namespace, rng: random.Random) -> List[Dict]:
    ques_data, ans_data = load_iid_split(Path(args.iid_data_root))
    chosen_indices = choose_sorted_indices(len(ques_data), args.iid_sample_count, rng)
    media_root = Path(args.media_root)
    return [
        build_sample(
            q_item=ques_data[idx],
            a_item=ans_data[idx],
            concept_type=["IID"],
            media_root=media_root,
            sample_id=i,
        )
        for i, idx in enumerate(chosen_indices)
    ]


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    per_subset_counts: Dict[str, int] = {}
    if args.mode == "ood":
        final_samples, per_subset_counts = sample_ood(args, rng)
    else:
        final_samples = sample_iid(args, rng)

    output_path = Path(args.output)
    dump_json(output_path, final_samples)

    if args.question_only_output:
        dump_json(Path(args.question_only_output), make_question_only_controls(final_samples))
    if args.empty_image_output:
        dump_json(
            Path(args.empty_image_output),
            make_empty_image_controls(final_samples, args.empty_image_path),
        )

    print("Generation complete.")
    print(f"Mode: {args.mode}")
    print(f"Output: {output_path}")
    print(f"Final records: {len(final_samples)}")
    if args.question_only_output:
        print(f"Question-only output: {args.question_only_output}")
    if args.empty_image_output:
        print(f"Empty-image output: {args.empty_image_output}")
    if args.mode == "ood":
        print("Per-subset counts:")
        for subset in OOD_SUBSETS:
            print(f"  {subset}: {per_subset_counts[subset]}")


if __name__ == "__main__":
    main()
