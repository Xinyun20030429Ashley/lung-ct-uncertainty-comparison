#!/usr/bin/env python
"""Audit ChestCT-Scan and build reproducible, leakage-resistant splits.

The source dataset does not contain DICOM patient/series metadata.  This script
therefore treats the canonical class plus the first filename ID (after removing
``(n)`` and ``Copy`` suffixes) as a *proxy* scan group.  Exact SHA-256 matches
and optional perceptual-hash near matches merge proxy groups before splitting.

Only one occurrence of an exact byte duplicate is materialized.  Every retained
image in a merged group is assigned to one split, and the output tree contains
symlinks so that ``ChestCTDataset`` can read it without any loader changes.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


CLASS_NAMES = (
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
)
SPLIT_NAMES = ("train", "valid", "test")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
SCHEMA_VERSION = 1


def canonical_class_name(folder_name: str) -> str:
    """Match the canonical class mapping used by ``src/chestct/data.py``."""
    name = folder_name.casefold()
    if name == "normal":
        return "normal"
    if name.startswith("adenocarcinoma"):
        return "adenocarcinoma"
    if name.startswith("large.cell.carcinoma"):
        return "large.cell.carcinoma"
    if name.startswith("squamous.cell.carcinoma"):
        return "squamous.cell.carcinoma"
    raise ValueError("Unknown ChestCT class folder: {}".format(folder_name))


def infer_base_id(filename: str) -> str:
    """Infer a conservative scan/group proxy from a source filename.

    Examples from this dataset:

    * ``000115 (4).png`` -> ``000115``
    * ``7 - Copy (2) - Copy.png`` -> ``7``
    * ``003828_02_01_174.png`` -> ``003828_02_01`` (series proxy)

    This is not a verified patient identifier; the limitation is recorded in
    every audit JSON produced by the script.
    """
    value = Path(filename).stem.casefold().strip()
    # Windows Explorer copy suffixes and collision counters can occur multiple
    # times and in either order, so remove both until the string is stable.
    while True:
        previous = value
        value = re.sub(r"\s*-\s*copy(?:\s*\(\d+\))?", " ", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*\(\d+\)", " ", value)
        value = re.sub(r"\s+", " ", value).strip(" _-")
        if value == previous:
            break

    # Normal images with this pattern expose a likely study/series prefix and
    # a final slice number.  Retain the former as the grouping proxy.
    structured = re.fullmatch(r"(\d{6}_\d{2}_\d{2})_\d+", value)
    if structured:
        return structured.group(1)

    # Prefer the first alphanumeric identifier.  This covers 000108, ad1, l1,
    # n6 and sq1 without assuming that unrelated descriptive text is metadata.
    first_id = re.match(r"^([a-z]*\d+)(?:\b|[_\s-])", value)
    if first_id:
        return first_id.group(1)

    slug = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return slug or "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resize_filter():
    if hasattr(Image, "Resampling"):
        return Image.Resampling.LANCZOS
    return Image.LANCZOS


def perceptual_hash(path: Path, hash_size: int = 8, highfreq_factor: int = 4) -> Tuple[str, int, int]:
    """Return a 64-bit pHash plus source width and height.

    The implementation uses a small orthonormal DCT and deliberately avoids an
    optional third-party ``imagehash`` dependency.
    """
    size = hash_size * highfreq_factor
    try:
        with Image.open(path) as image:
            width, height = image.size
            gray = image.convert("L").resize((size, size), _resize_filter())
            pixels = np.asarray(gray, dtype=np.float64)
    except Exception as exc:
        raise RuntimeError("Could not decode image {}: {}".format(path, exc)) from exc

    positions = np.arange(size, dtype=np.float64)
    frequencies = positions.reshape(-1, 1)
    transform = np.cos(math.pi * (2.0 * positions + 1.0) * frequencies / (2.0 * size))
    transform[0, :] *= math.sqrt(1.0 / size)
    transform[1:, :] *= math.sqrt(2.0 / size)
    dct = transform @ pixels @ transform.T
    low = dct[:hash_size, :hash_size]
    median = float(np.median(low.reshape(-1)[1:]))
    bits = (low > median).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return "{:0{}x}".format(value, hash_size * hash_size // 4), int(width), int(height)


def hamming_distance(left: str, right: str) -> int:
    # ``int.bit_count`` is unavailable in the older system Python used on some
    # HPC login nodes, so retain compatibility with Python 3.7/3.8 here.
    return bin(int(left, 16) ^ int(right, 16)).count("1")


@dataclass(frozen=True)
class ImageRecord:
    index: int
    record_id: str
    path: Path
    relative_path: str
    filename: str
    class_name: str
    original_split: str
    sha256: str
    phash64: str
    width: int
    height: int
    inferred_scan_id: str
    inferred_group_key: str


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1

    def components(self) -> Dict[int, List[int]]:
        result: Dict[int, List[int]] = defaultdict(list)
        for item in range(len(self.parent)):
            result[self.find(item)].append(item)
        return dict(result)


def collect_records(data_dir: Path) -> List[ImageRecord]:
    records: List[ImageRecord] = []
    for split in SPLIT_NAMES:
        split_dir = data_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError("Missing source split directory: {}".format(split_dir))
        class_dirs = sorted(path for path in split_dir.iterdir() if path.is_dir())
        for class_dir in class_dirs:
            class_name = canonical_class_name(class_dir.name)
            paths = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
            )
            for path in paths:
                relative_path = path.relative_to(data_dir).as_posix()
                base_id = infer_base_id(path.name)
                sha = sha256_file(path)
                phash, width, height = perceptual_hash(path)
                index = len(records)
                records.append(
                    ImageRecord(
                        index=index,
                        record_id="img_{:06d}".format(index),
                        path=path.resolve(),
                        relative_path=relative_path,
                        filename=path.name,
                        class_name=class_name,
                        original_split=split,
                        sha256=sha,
                        phash64=phash,
                        width=width,
                        height=height,
                        inferred_scan_id=base_id,
                        inferred_group_key="{}:{}".format(class_name, base_id),
                    )
                )
    if not records:
        raise RuntimeError("No supported images found below {}".format(data_dir))

    missing = sorted(set(CLASS_NAMES) - {record.class_name for record in records})
    if missing:
        raise RuntimeError("Source dataset is missing canonical classes: {}".format(", ".join(missing)))
    return records


def stable_group_id(prefix: str, records: Sequence[ImageRecord], indices: Iterable[int]) -> str:
    payload = "\n".join(sorted(records[index].relative_path for index in indices)).encode("utf-8")
    return "{}_{}".format(prefix, hashlib.sha256(payload).hexdigest()[:16])


@dataclass
class GroupAnalysis:
    exact_by_sha: Dict[str, List[int]]
    label_conflict_hashes: Dict[str, List[int]]
    included: Dict[int, bool]
    exclusion_reason: Dict[int, str]
    exact_group_id: Dict[int, str]
    exact_group_size: Dict[int, int]
    near_pairs: List[Dict[str, object]]
    near_group_id: Dict[int, str]
    near_group_size: Dict[int, int]
    split_group_id: Dict[int, str]
    split_group_source_size: Dict[int, int]
    split_group_kept_size: Dict[int, int]
    component_by_index: Dict[int, str]
    kept_by_component: Dict[str, List[int]]


def analyze_groups(records: Sequence[ImageRecord], near_threshold: int) -> GroupAnalysis:
    exact_by_sha: Dict[str, List[int]] = defaultdict(list)
    by_inferred_group: Dict[str, List[int]] = defaultdict(list)
    for record in records:
        exact_by_sha[record.sha256].append(record.index)
        by_inferred_group[record.inferred_group_key].append(record.index)

    label_conflict_hashes: Dict[str, List[int]] = {}
    for sha, indices in exact_by_sha.items():
        labels = {records[index].class_name for index in indices}
        if len(labels) > 1:
            label_conflict_hashes[sha] = indices

    included = {record.index: True for record in records}
    exclusion_reason = {record.index: "" for record in records}
    exact_group_id: Dict[int, str] = {}
    exact_group_size: Dict[int, int] = {}

    for sha, indices in exact_by_sha.items():
        group_size = len(indices)
        group_id = "exact_{}".format(sha[:16]) if group_size > 1 else ""
        for index in indices:
            exact_group_id[index] = group_id
            exact_group_size[index] = group_size
        if sha in label_conflict_hashes:
            for index in indices:
                included[index] = False
                exclusion_reason[index] = "label_conflict_exact_duplicate"
        elif group_size > 1:
            # Records are collected in a stable train/valid/test + lexical order.
            for index in indices[1:]:
                included[index] = False
                exclusion_reason[index] = "redundant_exact_duplicate"

    duplicate_union = UnionFind(len(records))
    split_union = UnionFind(len(records))

    # Filename-derived proxy scan groups are always kept intact.
    for indices in by_inferred_group.values():
        for index in indices[1:]:
            split_union.union(indices[0], index)

    # Same-label exact matches merge filename groups.  Cross-label matches are
    # excluded above and intentionally do not join otherwise valid components.
    for sha, indices in exact_by_sha.items():
        if sha in label_conflict_hashes:
            continue
        for index in indices[1:]:
            duplicate_union.union(indices[0], index)
            split_union.union(indices[0], index)

    near_pairs: List[Dict[str, object]] = []
    if near_threshold >= 0:
        # Compare one representative per unique SHA to avoid a combinatorial
        # explosion from byte-identical copies.
        representatives_by_class: Dict[str, List[int]] = defaultdict(list)
        for sha, indices in exact_by_sha.items():
            if sha in label_conflict_hashes:
                continue
            representatives_by_class[records[indices[0]].class_name].append(indices[0])

        for class_name in CLASS_NAMES:
            candidates = sorted(representatives_by_class[class_name])
            for left_position, left_index in enumerate(candidates):
                left = records[left_index]
                for right_index in candidates[left_position + 1 :]:
                    right = records[right_index]
                    distance = hamming_distance(left.phash64, right.phash64)
                    if distance > near_threshold:
                        continue
                    duplicate_union.union(left_index, right_index)
                    split_union.union(left_index, right_index)
                    near_pairs.append(
                        {
                            "class": class_name,
                            "left_source_path": left.relative_path,
                            "right_source_path": right.relative_path,
                            "left_sha256": left.sha256,
                            "right_sha256": right.sha256,
                            "phash_hamming_distance": distance,
                            "crosses_original_split": left.original_split != right.original_split,
                        }
                    )

    duplicate_components = duplicate_union.components()
    near_group_id: Dict[int, str] = {}
    near_group_size: Dict[int, int] = {}
    for indices in duplicate_components.values():
        group_id = stable_group_id("dup", records, indices) if len(indices) > 1 else ""
        for index in indices:
            near_group_id[index] = group_id
            near_group_size[index] = len(indices)

    split_components = split_union.components()
    split_group_id: Dict[int, str] = {}
    split_group_source_size: Dict[int, int] = {}
    split_group_kept_size: Dict[int, int] = {}
    component_by_index: Dict[int, str] = {}
    kept_by_component: Dict[str, List[int]] = {}
    for indices in split_components.values():
        group_id = stable_group_id("splitgrp", records, indices)
        kept = [index for index in indices if included[index]]
        if kept:
            labels = {records[index].class_name for index in kept}
            if len(labels) != 1:
                raise RuntimeError(
                    "Merged split group {} contains multiple retained labels: {}".format(
                        group_id, sorted(labels)
                    )
                )
            kept_by_component[group_id] = kept
        for index in indices:
            split_group_id[index] = group_id
            split_group_source_size[index] = len(indices)
            split_group_kept_size[index] = len(kept)
            component_by_index[index] = group_id

    return GroupAnalysis(
        exact_by_sha=dict(exact_by_sha),
        label_conflict_hashes=label_conflict_hashes,
        included=included,
        exclusion_reason=exclusion_reason,
        exact_group_id=exact_group_id,
        exact_group_size=exact_group_size,
        near_pairs=near_pairs,
        near_group_id=near_group_id,
        near_group_size=near_group_size,
        split_group_id=split_group_id,
        split_group_source_size=split_group_source_size,
        split_group_kept_size=split_group_kept_size,
        component_by_index=component_by_index,
        kept_by_component=kept_by_component,
    )


def _seed_for_class(seed: int, class_name: str) -> int:
    value = hashlib.sha256("{}:{}".format(seed, class_name).encode("utf-8")).hexdigest()
    return int(value[:16], 16)


def assign_components(
    records: Sequence[ImageRecord],
    analysis: GroupAnalysis,
    seed: int,
    ratios: Sequence[float],
) -> Dict[str, str]:
    """Greedily stratify indivisible groups with deterministic seeded ties."""
    assignments: Dict[str, str] = {}
    for class_name in CLASS_NAMES:
        groups: List[Tuple[str, int]] = []
        for group_id, indices in analysis.kept_by_component.items():
            if records[indices[0]].class_name == class_name:
                groups.append((group_id, len(indices)))
        if len(groups) < len(SPLIT_NAMES):
            raise RuntimeError(
                "Class {} has only {} independent groups; cannot create three disjoint splits".format(
                    class_name, len(groups)
                )
            )

        rng = random.Random(_seed_for_class(seed, class_name))
        rng.shuffle(groups)
        groups.sort(key=lambda item: item[1], reverse=True)
        total = sum(size for _, size in groups)
        targets = [total * ratio for ratio in ratios]
        counts = [0, 0, 0]
        tie_order = list(range(len(SPLIT_NAMES)))
        rng.shuffle(tie_order)
        tie_rank = {split_index: rank for rank, split_index in enumerate(tie_order)}

        for group_id, group_size in groups:
            choices = []
            for split_index in range(len(SPLIT_NAMES)):
                proposed = list(counts)
                proposed[split_index] += group_size
                squared_error = sum(
                    (proposed[index] - targets[index]) ** 2
                    for index in range(len(SPLIT_NAMES))
                )
                # Prefer a split that has not yet received a group when the
                # fit is otherwise close, then use the seeded tie order.
                empty_penalty = 0 if counts[split_index] == 0 else 1
                choices.append((squared_error, empty_penalty, tie_rank[split_index], split_index))
            selected = min(choices)[-1]
            assignments[group_id] = SPLIT_NAMES[selected]
            counts[selected] += group_size

        # A final guard prevents a rare highly imbalanced group-size pattern
        # from silently producing an empty validation or test split.
        if any(count == 0 for count in counts):
            raise RuntimeError(
                "Grouped split for class {} and seed {} produced empty counts {}".format(
                    class_name, seed, counts
                )
            )
    return assignments


MANIFEST_FIELDS = (
    "seed",
    "record_id",
    "source_path",
    "filename",
    "class",
    "original_split",
    "new_split",
    "materialized",
    "exclusion_reason",
    "sha256",
    "exact_duplicate_group",
    "exact_duplicate_count",
    "phash64",
    "width",
    "height",
    "inferred_scan_id",
    "inferred_group_key",
    "near_duplicate_group",
    "near_duplicate_group_size",
    "split_group_id",
    "split_group_source_count",
    "split_group_kept_count",
    "link_path",
)


def write_csv(path: Path, rows: Iterable[Mapping[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def prepare_seed_dir(output_dir: Path, seed: int, overwrite: bool) -> Tuple[Path, Path]:
    final_dir = output_dir / "seed_{}".format(seed)
    temporary_dir = output_dir / ".seed_{}.tmp".format(seed)
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    if final_dir.exists():
        marker = final_dir / ".clean_split_marker.json"
        if not overwrite:
            raise FileExistsError(
                "{} already exists; pass --overwrite to replace generated output".format(final_dir)
            )
        if not marker.is_file():
            raise RuntimeError(
                "Refusing to replace unmarked directory {}; remove it manually if intended".format(
                    final_dir
                )
            )
        shutil.rmtree(final_dir)
    temporary_dir.mkdir(parents=True, exist_ok=False)
    return temporary_dir, final_dir


def build_manifest_rows(
    records: Sequence[ImageRecord],
    analysis: GroupAnalysis,
    assignments: Mapping[str, str],
    seed: int,
    temporary_seed_dir: Path,
    materialize: bool,
    symlink_mode: str,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for record in records:
        group_id = analysis.component_by_index[record.index]
        if analysis.exclusion_reason[record.index] == "label_conflict_exact_duplicate":
            new_split = "excluded"
        else:
            new_split = assignments[group_id]
        should_materialize = bool(analysis.included[record.index] and new_split in SPLIT_NAMES)
        link_relative = ""
        if should_materialize:
            link_name = "{}__{}__{}".format(
                record.record_id, record.original_split, record.filename
            )
            link_within_seed = Path(new_split) / record.class_name / link_name
            link_relative = (Path("seed_{}".format(seed)) / link_within_seed).as_posix()
            if materialize:
                link_path = temporary_seed_dir / link_within_seed
                link_path.parent.mkdir(parents=True, exist_ok=True)
                if symlink_mode == "absolute":
                    target = str(record.path)
                else:
                    target = os.path.relpath(str(record.path), start=str(link_path.parent.resolve()))
                link_path.symlink_to(target)

        rows.append(
            {
                "seed": seed,
                "record_id": record.record_id,
                "source_path": record.relative_path,
                "filename": record.filename,
                "class": record.class_name,
                "original_split": record.original_split,
                "new_split": new_split,
                "materialized": str(should_materialize).lower(),
                "exclusion_reason": analysis.exclusion_reason[record.index],
                "sha256": record.sha256,
                "exact_duplicate_group": analysis.exact_group_id[record.index],
                "exact_duplicate_count": analysis.exact_group_size[record.index],
                "phash64": record.phash64,
                "width": record.width,
                "height": record.height,
                "inferred_scan_id": record.inferred_scan_id,
                "inferred_group_key": record.inferred_group_key,
                "near_duplicate_group": analysis.near_group_id[record.index],
                "near_duplicate_group_size": analysis.near_group_size[record.index],
                "split_group_id": analysis.split_group_id[record.index],
                "split_group_source_count": analysis.split_group_source_size[record.index],
                "split_group_kept_count": analysis.split_group_kept_size[record.index],
                "link_path": link_relative,
            }
        )
    return rows


def _counts_by_split_class(
    records: Sequence[ImageRecord],
    analysis: GroupAnalysis,
    assignments: Mapping[str, str],
) -> Dict[str, Dict[str, int]]:
    counts = {split: {class_name: 0 for class_name in CLASS_NAMES} for split in SPLIT_NAMES}
    for record in records:
        if not analysis.included[record.index]:
            continue
        split = assignments[analysis.component_by_index[record.index]]
        counts[split][record.class_name] += 1
    return counts


def validate_seed(
    records: Sequence[ImageRecord],
    analysis: GroupAnalysis,
    assignments: Mapping[str, str],
    temporary_seed_dir: Path,
    materialize: bool,
) -> Dict[str, object]:
    violations: List[str] = []

    def check_group_disjoint(name: str, keys: Mapping[int, str]) -> None:
        splits_by_key: Dict[str, set] = defaultdict(set)
        for record in records:
            key = keys.get(record.index, "")
            if not key or analysis.exclusion_reason[record.index] == "label_conflict_exact_duplicate":
                continue
            splits_by_key[key].add(assignments[analysis.component_by_index[record.index]])
        leaks = [key for key, splits in splits_by_key.items() if len(splits) > 1]
        if leaks:
            violations.append("{} has {} cross-split groups".format(name, len(leaks)))

    check_group_disjoint("exact_duplicates", analysis.exact_group_id)
    check_group_disjoint(
        "inferred_scan_groups", {record.index: record.inferred_group_key for record in records}
    )
    check_group_disjoint("near_duplicates", analysis.near_group_id)
    check_group_disjoint("merged_split_groups", analysis.split_group_id)

    counts = _counts_by_split_class(records, analysis, assignments)
    for split in SPLIT_NAMES:
        for class_name in CLASS_NAMES:
            if counts[split][class_name] == 0:
                violations.append("empty class {} in {}".format(class_name, split))

    expected_links = sum(1 for value in analysis.included.values() if value)
    actual_links = 0
    broken_links = 0
    if materialize:
        links = list(temporary_seed_dir.glob("*/*/*"))
        actual_links = len(links)
        broken_links = sum(1 for link in links if not link.is_symlink() or not link.exists())
        if actual_links != expected_links:
            violations.append(
                "materialized {} links, expected {}".format(actual_links, expected_links)
            )
        if broken_links:
            violations.append("{} materialized symlinks are broken".format(broken_links))

    if violations:
        raise RuntimeError("Clean-split validation failed: {}".format("; ".join(violations)))
    return {
        "passed": True,
        "exact_duplicate_cross_split_groups": 0,
        "inferred_scan_cross_split_groups": 0,
        "near_duplicate_cross_split_groups": 0,
        "merged_group_cross_split_groups": 0,
        "expected_materialized_images": expected_links,
        "actual_symlinks": actual_links if materialize else None,
        "broken_symlinks": broken_links if materialize else None,
    }


def seed_audit(
    records: Sequence[ImageRecord],
    analysis: GroupAnalysis,
    assignments: Mapping[str, str],
    seed: int,
    ratios: Sequence[float],
    validation: Mapping[str, object],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    counts = _counts_by_split_class(records, analysis, assignments)
    class_totals = {
        class_name: sum(counts[split][class_name] for split in SPLIT_NAMES)
        for class_name in CLASS_NAMES
    }
    rows: List[Dict[str, object]] = []
    targets: Dict[str, Dict[str, float]] = {
        split: {} for split in SPLIT_NAMES
    }
    group_counts: Dict[str, Dict[str, int]] = {
        split: {class_name: 0 for class_name in CLASS_NAMES} for split in SPLIT_NAMES
    }
    for group_id, indices in analysis.kept_by_component.items():
        split = assignments[group_id]
        group_counts[split][records[indices[0]].class_name] += 1

    for split_index, split in enumerate(SPLIT_NAMES):
        for class_name in CLASS_NAMES:
            target = class_totals[class_name] * ratios[split_index]
            targets[split][class_name] = target
            count = counts[split][class_name]
            rows.append(
                {
                    "seed": seed,
                    "split": split,
                    "class": class_name,
                    "count": count,
                    "target_count": "{:.3f}".format(target),
                    "deviation_from_target": "{:+.3f}".format(count - target),
                    "within_class_fraction": "{:.6f}".format(
                        count / class_totals[class_name]
                    ),
                    "independent_group_count": group_counts[split][class_name],
                }
            )

    audit = {
        "seed": seed,
        "counts": counts,
        "targets": targets,
        "independent_group_counts": group_counts,
        "validation": dict(validation),
    }
    return audit, rows


def nested_original_counts(records: Sequence[ImageRecord]) -> Dict[str, Dict[str, int]]:
    counts = {split: {class_name: 0 for class_name in CLASS_NAMES} for split in SPLIT_NAMES}
    for record in records:
        counts[record.original_split][record.class_name] += 1
    return counts


def count_cross_original_split_groups(
    records: Sequence[ImageRecord], keys: Mapping[int, str]
) -> int:
    splits_by_key: Dict[str, set] = defaultdict(set)
    for record in records:
        key = keys.get(record.index, "")
        if key:
            splits_by_key[key].add(record.original_split)
    return sum(1 for splits in splits_by_key.values() if len(splits) > 1)


def source_summary(records: Sequence[ImageRecord], analysis: GroupAnalysis) -> Dict[str, object]:
    duplicate_groups = [indices for indices in analysis.exact_by_sha.values() if len(indices) > 1]
    exact_keys = analysis.exact_group_id
    inferred_keys = {record.index: record.inferred_group_key for record in records}
    near_keys = analysis.near_group_id
    dimension_counts = Counter("{}x{}".format(record.width, record.height) for record in records)
    return {
        "source_occurrences": len(records),
        "original_counts": nested_original_counts(records),
        "unique_sha256_images": len(analysis.exact_by_sha),
        "retained_after_exact_deduplication": sum(analysis.included.values()),
        "redundant_exact_occurrences_excluded": sum(
            1
            for reason in analysis.exclusion_reason.values()
            if reason == "redundant_exact_duplicate"
        ),
        "label_conflict_occurrences_excluded": sum(
            1
            for reason in analysis.exclusion_reason.values()
            if reason == "label_conflict_exact_duplicate"
        ),
        "exact_duplicate_groups": len(duplicate_groups),
        "exact_duplicate_groups_crossing_original_splits": count_cross_original_split_groups(
            records, exact_keys
        ),
        "inferred_scan_groups": len({record.inferred_group_key for record in records}),
        "inferred_scan_groups_crossing_original_splits": count_cross_original_split_groups(
            records, inferred_keys
        ),
        "near_duplicate_pairs": len(analysis.near_pairs),
        "near_duplicate_pairs_crossing_original_splits": sum(
            bool(pair["crosses_original_split"]) for pair in analysis.near_pairs
        ),
        "near_duplicate_groups_crossing_original_splits": count_cross_original_split_groups(
            records, near_keys
        ),
        "merged_split_groups_with_retained_images": len(analysis.kept_by_component),
        "source_dimension_counts": dict(sorted(dimension_counts.items())),
    }


def source_manifest_rows(
    records: Sequence[ImageRecord], analysis: GroupAnalysis
) -> List[Dict[str, object]]:
    rows = []
    for record in records:
        rows.append(
            {
                "record_id": record.record_id,
                "source_path": record.relative_path,
                "filename": record.filename,
                "class": record.class_name,
                "original_split": record.original_split,
                "sha256": record.sha256,
                "exact_duplicate_group": analysis.exact_group_id[record.index],
                "exact_duplicate_count": analysis.exact_group_size[record.index],
                "phash64": record.phash64,
                "width": record.width,
                "height": record.height,
                "inferred_scan_id": record.inferred_scan_id,
                "inferred_group_key": record.inferred_group_key,
                "near_duplicate_group": analysis.near_group_id[record.index],
                "near_duplicate_group_size": analysis.near_group_size[record.index],
                "split_group_id": analysis.split_group_id[record.index],
                "split_group_source_count": analysis.split_group_source_size[record.index],
                "split_group_kept_count": analysis.split_group_kept_size[record.index],
                "keep_after_exact_deduplication": str(analysis.included[record.index]).lower(),
                "exclusion_reason": analysis.exclusion_reason[record.index],
            }
        )
    return rows


SOURCE_MANIFEST_FIELDS = tuple(field for field in MANIFEST_FIELDS if field not in {
    "seed", "new_split", "materialized", "link_path"
}) + ("keep_after_exact_deduplication",)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ChestCT-Scan", help="Original dataset root")
    parser.add_argument(
        "--output-dir",
        default="data/clean_splits",
        help="Audit and materialized split output root",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="One or more grouped split seeds (default: 42 43 44 45 46)",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        metavar=("TRAIN", "VALID", "TEST"),
        default=[0.70, 0.15, 0.15],
        help="Target retained-image ratios (default: 0.70 0.15 0.15)",
    )
    parser.add_argument(
        "--near-hamming-threshold",
        type=int,
        default=4,
        help="Maximum 64-bit pHash distance to merge; -1 disables (default: 4)",
    )
    parser.add_argument(
        "--symlink-mode",
        choices=("relative", "absolute"),
        default="relative",
        help="How materialized links point to source images (default: relative)",
    )
    parser.add_argument(
        "--no-materialize",
        action="store_true",
        help="Write manifests/audits without creating loader-compatible image links",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace seed directories previously generated by this script",
    )
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    if any(ratio <= 0 for ratio in args.ratios) or not math.isclose(
        sum(args.ratios), 1.0, rel_tol=0.0, abs_tol=1e-8
    ):
        parser.error("--ratios must contain three positive values summing to 1")
    if args.near_hamming_threshold < -1 or args.near_hamming_threshold > 64:
        parser.error("--near-hamming-threshold must be between -1 and 64")
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    data_dir = Path(args.data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = collect_records(data_dir)
    analysis = analyze_groups(records, args.near_hamming_threshold)

    write_csv(
        output_dir / "source_manifest.csv",
        source_manifest_rows(records, analysis),
        SOURCE_MANIFEST_FIELDS,
    )
    write_csv(
        output_dir / "near_duplicate_pairs.csv",
        analysis.near_pairs,
        (
            "class",
            "left_source_path",
            "right_source_path",
            "left_sha256",
            "right_sha256",
            "phash_hamming_distance",
            "crosses_original_split",
        ),
    )
    conflict_rows = []
    for sha, indices in sorted(analysis.label_conflict_hashes.items()):
        conflict_rows.append(
            {
                "sha256": sha,
                "classes": ";".join(sorted({records[index].class_name for index in indices})),
                "source_paths": ";".join(records[index].relative_path for index in indices),
            }
        )
    write_csv(
        output_dir / "label_conflicts.csv",
        conflict_rows,
        ("sha256", "classes", "source_paths"),
    )

    all_manifest_rows: List[Dict[str, object]] = []
    all_audit_rows: List[Dict[str, object]] = []
    per_seed_audit: Dict[str, object] = {}
    materialize = not args.no_materialize

    for seed in args.seeds:
        temporary_seed_dir, final_seed_dir = prepare_seed_dir(output_dir, seed, args.overwrite)
        try:
            assignments = assign_components(records, analysis, seed, args.ratios)
            rows = build_manifest_rows(
                records=records,
                analysis=analysis,
                assignments=assignments,
                seed=seed,
                temporary_seed_dir=temporary_seed_dir,
                materialize=materialize,
                symlink_mode=args.symlink_mode,
            )
            validation = validate_seed(
                records, analysis, assignments, temporary_seed_dir, materialize
            )
            audit, audit_rows = seed_audit(
                records, analysis, assignments, seed, args.ratios, validation
            )
            write_csv(temporary_seed_dir / "manifest.csv", rows, MANIFEST_FIELDS)
            write_json(temporary_seed_dir / "audit.json", audit)
            write_json(
                temporary_seed_dir / ".clean_split_marker.json",
                {"schema_version": SCHEMA_VERSION, "seed": seed},
            )
            temporary_seed_dir.rename(final_seed_dir)
        except Exception:
            if temporary_seed_dir.exists():
                shutil.rmtree(temporary_seed_dir)
            raise

        all_manifest_rows.extend(rows)
        all_audit_rows.extend(audit_rows)
        per_seed_audit[str(seed)] = audit

    write_csv(output_dir / "manifest.csv", all_manifest_rows, MANIFEST_FIELDS)
    write_csv(
        output_dir / "audit.csv",
        all_audit_rows,
        (
            "seed",
            "split",
            "class",
            "count",
            "target_count",
            "deviation_from_target",
            "within_class_fraction",
            "independent_group_count",
        ),
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "configuration": {
            "seeds": args.seeds,
            "ratios": dict(zip(SPLIT_NAMES, args.ratios)),
            "near_hash": "64-bit DCT perceptual hash (pHash)",
            "near_hamming_threshold": args.near_hamming_threshold,
            "materialized": materialize,
            "symlink_mode": args.symlink_mode,
            "exact_duplicate_policy": "retain one deterministic occurrence per same-label SHA-256",
        },
        "grouping_assumptions": [
            "No DICOM patient or series metadata is present in the source tree.",
            "canonical class + filename base ID is used only as a proxy scan group.",
            "Numeric parenthetical and Copy suffixes are treated as variants of one base ID.",
            "For NNNNNN_NN_NN_slice normal filenames, NNNNNN_NN_NN is the series proxy.",
            "Same-class pHash pairs at the configured threshold are conservatively kept in one split.",
            "Perceptual matches are candidates, not proof of shared patient identity; inspect near_duplicate_pairs.csv.",
        ],
        "source_summary": source_summary(records, analysis),
        "per_seed": per_seed_audit,
    }
    write_json(output_dir / "audit.json", summary)

    print(json.dumps({
        "audit": str(output_dir / "audit.json"),
        "manifest": str(output_dir / "manifest.csv"),
        "source_occurrences": len(records),
        "retained_unique_images": sum(analysis.included.values()),
        "seeds": args.seeds,
        "all_validations_passed": True,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
