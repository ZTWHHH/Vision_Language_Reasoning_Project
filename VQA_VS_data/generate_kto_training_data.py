#!/usr/bin/env python3
"""Generate VQA-VS KTO multimodal training data for LlamaFactory.

Pipeline:
1) Load and align Training-Ques/Training-Ans.
2) Normalize answers using VQA-style normalization from baseline code.
3) Keep samples where all 10 annotators have answer_confidence=="yes"
   (default behavior) and >=5 identical normalized answers.
4) Stratified random sample: 5000 per answer_type.
5) Resolve image paths from /media/{train2014,val2014}.
6) Build one positive + one swapped-image negative per sample.
7) Export as LlamaFactory sharegpt KTO JSON (+images).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROMPT_TEMPLATE = "<image> {question}\nRespond with a short answer only.\nDo not explain."

# Keep these exactly aligned with baseline preprocessing behavior.
CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldn'tve": "couldn't've",
    "couldnt've": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "Id've": "I'd've",
    "I'dve": "I'd've",
    "Im": "I'm",
    "Ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "she's": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}

MANUAL_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
ARTICLES = ["a", "an", "the"]
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
PUNCT = [
    ";",
    r"/",
    "[",
    "]",
    '"',
    "{",
    "}",
    "(",
    ")",
    "=",
    "+",
    "\\",
    "_",
    "-",
    ">",
    "<",
    "@",
    "`",
    ",",
    "?",
    "!",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate VQA-VS KTO multimodal training data."
    )
    parser.add_argument(
        "--ques_path",
        type=Path,
        default=Path("/raid/ztw/VQA-VS/data/Training/Training-Ques.json"),
    )
    parser.add_argument(
        "--ans_path",
        type=Path,
        default=Path("/raid/ztw/VQA-VS/data/Training/Training-Ans.json"),
    )
    parser.add_argument(
        "--media_root",
        type=Path,
        default=Path("/raid/ztw/data/VQA-VS/media"),
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("/raid/ztw/data/VQA-VS/vqa_vs_kto_training.json"),
    )
    parser.add_argument(
        "--samples_per_type",
        type=int,
        default=2000,
        help="Random samples per answer_type after filtering.",
    )
    parser.add_argument(
        "--min_agreement",
        type=int,
        default=5,
        help="Minimum identical normalized answers required for the golden label.",
    )
    parser.add_argument(
        "--no_require_all_yes",
        action="store_true",
        help="Disable strict all-annotators-yes filter (default requires all 10 yes).",
    )
    parser.add_argument(
        "--keep_metadata",
        action="store_true",
        help="Keep metadata fields in exported records.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_json(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def process_punctuation(in_text: str) -> str:
    out_text = in_text
    for p in PUNCT:
        if (p + " " in in_text or " " + p in in_text) or (
            re.search(COMMA_STRIP, in_text) is not None
        ):
            out_text = out_text.replace(p, "")
        else:
            out_text = out_text.replace(p, " ")
    out_text = PERIOD_STRIP.sub("", out_text, re.UNICODE)
    return out_text


def process_digit_article(in_text: str) -> str:
    out_text: List[str] = []
    temp_text = in_text.lower().split()
    for word in temp_text:
        word = MANUAL_MAP.get(word, word)
        if word not in ARTICLES:
            out_text.append(word)
    for word_id, word in enumerate(out_text):
        if word in CONTRACTIONS:
            out_text[word_id] = CONTRACTIONS[word]
    return " ".join(out_text)


def preprocess_answer(answer: str) -> str:
    answer = process_digit_article(process_punctuation(answer))
    return answer.replace(",", "")


def validate_alignment(ques: List[dict], ans: List[dict]) -> None:
    if len(ques) != len(ans):
        raise ValueError(f"Length mismatch: ques={len(ques)}, ans={len(ans)}")
    for idx, (q_item, a_item) in enumerate(zip(ques, ans)):
        if q_item["question_id"] != a_item["question_id"]:
            raise ValueError(
                f"question_id mismatch at index={idx}: "
                f"{q_item['question_id']} vs {a_item['question_id']}"
            )
        if q_item["image_id"] != a_item["image_id"]:
            raise ValueError(
                f"image_id mismatch at index={idx}: "
                f"{q_item['image_id']} vs {a_item['image_id']}"
            )


def resolve_image_path(image_id: int, media_root: Path, cache: Dict[int, str]) -> str:
    if image_id in cache:
        return cache[image_id]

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
        cache[image_id] = str(train_path)
        return cache[image_id]
    if val_exists:
        cache[image_id] = str(val_path)
        return cache[image_id]
    raise FileNotFoundError(
        f"image_id={image_id} not found under {media_root}/train2014 or val2014."
    )


def compute_golden_label(
    answers: List[dict], min_agreement: int, require_all_yes: bool
) -> Tuple[Optional[str], Optional[int]]:
    if require_all_yes:
        if len(answers) != 10:
            return None, None
        if not all(str(a.get("answer_confidence", "")).lower() == "yes" for a in answers):
            return None, None

    confident_norm_answers = [
        preprocess_answer(a["answer"])
        for a in answers
        if str(a.get("answer_confidence", "")).lower() == "yes"
    ]
    if not confident_norm_answers:
        return None, None

    counts = Counter(confident_norm_answers)
    golden_label, count = counts.most_common(1)[0]
    if count < min_agreement:
        return None, None
    return golden_label, count


def filter_and_merge_records(
    ques_data: List[dict],
    ans_data: List[dict],
    min_agreement: int,
    require_all_yes: bool,
    media_root: Path,
) -> List[dict]:
    image_cache: Dict[int, str] = {}
    merged: List[dict] = []

    for q_item, a_item in zip(ques_data, ans_data):
        golden_label, count = compute_golden_label(
            a_item["answers"], min_agreement=min_agreement, require_all_yes=require_all_yes
        )
        if golden_label is None:
            continue

        merged.append(
            {
                "question_id": q_item["question_id"],
                "image_id": q_item["image_id"],
                "question": q_item["question"],
                "answer_type": a_item["answer_type"],
                "question_type": a_item["question_type"],
                "golden_label": golden_label,
                "agreement_count": count,
                "image_path": resolve_image_path(q_item["image_id"], media_root, image_cache),
            }
        )
    return merged


def stratified_sample(records: List[dict], samples_per_type: int, seed: int) -> List[dict]:
    by_type: Dict[str, List[dict]] = defaultdict(list)
    for rec in records:
        by_type[rec["answer_type"]].append(rec)

    rng = random.Random(seed)
    sampled: List[dict] = []
    for answer_type, group in sorted(by_type.items()):
        k = min(samples_per_type, len(group))
        sampled.extend(rng.sample(group, k))
    return sampled


def build_positive_entry(rec: dict, keep_metadata: bool) -> dict:
    prompt = PROMPT_TEMPLATE.format(question=rec["question"])
    entry = {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": rec["golden_label"]},
        ],
        "images": [rec["image_path"]],
        "label": True,
    }
    if keep_metadata:
        entry["metadata"] = {
            "question_id": rec["question_id"],
            "image_id": rec["image_id"],
            "answer_type": rec["answer_type"],
            "question_type": rec["question_type"],
            "agreement_count": rec["agreement_count"],
        }
    return entry


def build_negative_entries(sampled_records: List[dict], seed: int, keep_metadata: bool) -> List[dict]:
    by_type: Dict[str, List[dict]] = defaultdict(list)
    for rec in sampled_records:
        by_type[rec["answer_type"]].append(rec)

    rng = random.Random(seed + 2024)
    negatives: List[dict] = []

    def pick_candidate(pool: List[dict], is_valid, retries: int = 32) -> Optional[dict]:
        if not pool:
            return None
        for _ in range(retries):
            candidate = rng.choice(pool)
            if is_valid(candidate):
                return candidate
        for candidate in pool:
            if is_valid(candidate):
                return candidate
        return None

    for answer_type, group in by_type.items():

        for src in group:
            img_src = None

            # Prefer harder negatives with different labels in the same answer_type.
            # For yes/no, this preference is strongest; for other types it is still first priority.
            candidate_pools = [
                (group, lambda c: c["image_id"] != src["image_id"] and c["golden_label"] != src["golden_label"]),
                (group, lambda c: c["image_id"] != src["image_id"]),
                (
                    sampled_records,
                    lambda c: c["image_id"] != src["image_id"] and c["golden_label"] != src["golden_label"],
                ),
                (sampled_records, lambda c: c["image_id"] != src["image_id"]),
            ]
            if answer_type == "yes/no":
                candidate_pools = [
                    (
                        group,
                        lambda c: c["image_id"] != src["image_id"] and c["golden_label"] != src["golden_label"],
                    ),
                    (
                        sampled_records,
                        lambda c: c["image_id"] != src["image_id"] and c["golden_label"] != src["golden_label"],
                    ),
                    (group, lambda c: c["image_id"] != src["image_id"]),
                    (sampled_records, lambda c: c["image_id"] != src["image_id"]),
                ]

            for pool, predicate in candidate_pools:
                img_src = pick_candidate(pool, predicate)
                if img_src is not None:
                    break

            if img_src is None:
                raise RuntimeError(
                    "Unable to create negative sample with a different image_id."
                )

            prompt = PROMPT_TEMPLATE.format(question=src["question"])
            entry = {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": src["golden_label"]},
                ],
                "images": [img_src["image_path"]],
                "label": False,
            }
            if keep_metadata:
                entry["metadata"] = {
                        "question_id": src["question_id"],
                        "image_id": src["image_id"],
                        "swapped_image_id": img_src["image_id"],
                        "answer_type": src["answer_type"],
                        "question_type": src["question_type"],
                        "agreement_count": src["agreement_count"],
                }
            negatives.append(entry)
    return negatives


def build_dataset(sampled_records: List[dict], seed: int, keep_metadata: bool) -> List[dict]:
    positives = [build_positive_entry(r, keep_metadata=keep_metadata) for r in sampled_records]
    negatives = build_negative_entries(sampled_records, seed=seed, keep_metadata=keep_metadata)
    if len(positives) != len(negatives):
        raise RuntimeError(
            f"Positive/negative size mismatch: {len(positives)} vs {len(negatives)}"
        )

    # Interleave positive and negative for KTO pair balance.
    interleaved: List[dict] = []
    for pos, neg in zip(positives, negatives):
        interleaved.append(pos)
        interleaved.append(neg)
    return interleaved


def main() -> None:
    args = parse_args()
    require_all_yes = not args.no_require_all_yes
    random.seed(args.seed)

    ques_data = load_json(args.ques_path)
    ans_data = load_json(args.ans_path)
    validate_alignment(ques_data, ans_data)

    filtered_records = filter_and_merge_records(
        ques_data=ques_data,
        ans_data=ans_data,
        min_agreement=args.min_agreement,
        require_all_yes=require_all_yes,
        media_root=args.media_root,
    )
    sampled_records = stratified_sample(
        records=filtered_records,
        samples_per_type=args.samples_per_type,
        seed=args.seed,
    )
    dataset = build_dataset(sampled_records, seed=args.seed, keep_metadata=args.keep_metadata)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    by_type_counts = Counter(r["answer_type"] for r in sampled_records)
    print("KTO dataset generation complete.")
    print(f"Input aligned records: {len(ques_data)}")
    print(f"Filtered records: {len(filtered_records)}")
    print(f"Sampled records (positive base): {len(sampled_records)}")
    print(f"Final records (positive + negative): {len(dataset)}")
    print(f"Output: {args.output_path}")
    print(f"Constraint require_all_yes: {require_all_yes}")
    print("Per answer_type sampled counts:")
    for t, c in sorted(by_type_counts.items()):
        print(f"  {t}: {c}")
    print("Per answer_type question_type sampled counts:")
    qtype_counts: Dict[str, Counter] = defaultdict(Counter)
    for rec in sampled_records:
        qtype_counts[rec["answer_type"]][rec["question_type"]] += 1
    for answer_type, counter in sorted(qtype_counts.items()):
        print(f"  {answer_type}:")
        for question_type, count in counter.most_common():
            print(f"    {question_type}: {count}")


if __name__ == "__main__":
    main()
