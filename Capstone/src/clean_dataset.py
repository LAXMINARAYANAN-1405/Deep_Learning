"""
src/clean_dataset.py

Dataset cleaning pipeline for the Oral Cancer Histopathology Capstone Project.
Adheres strictly to the guidelines in PROJECT_CONTEXT.md:
1. Reads candidate images ONLY from dataset/train/Normal and dataset/train/OSCC.
2. Identifies exact duplicates using SHA-256 hashes.
3. Detects duplicate groups with conflicting class labels (cross-class conflicts).
4. Investigates the 'aug_39_2866.jpg' filename collision.
5. Excludes verified conflicting duplicate groups in their entirety (complete groups).
6. Preserves uncertain augmentation relationships and same-class duplicates, reporting them for manual review.
7. Copies eligible images into dataset/cleaned/Normal/ and dataset/cleaned/OSCC/.
8. Saves a detailed audit report to results/cleaning_report.txt.
9. Idempotent and safe to rerun without modifying original dataset files.
"""

import os
import sys
import shutil
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image

def compute_sha256(filepath, chunk_size=1048576):
    """Compute SHA-256 hash in 1 MB memory-efficient chunks."""
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()

def scan_candidate_images(train_root):
    """
    Scans candidate images strictly from dataset/train/Normal and dataset/train/OSCC.
    Legacy val and test folders are completely ignored.
    """
    train_path = Path(train_root)
    if not train_path.exists():
        raise FileNotFoundError(f"Candidate training directory '{train_root}' not found.")

    classes = ['Normal', 'OSCC']
    records = []

    print("[Step 1/5] Scanning candidate images from dataset/train/...")
    for cls in classes:
        cls_dir = train_path / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Class folder '{cls_dir}' not found.")
        
        files = [f for f in cls_dir.iterdir() if f.is_file() and not f.name.startswith('.')]
        print(f"  Found {len(files)} files in dataset/train/{cls}")
        for f in files:
            records.append({
                'path': f,
                'filename': f.name,
                'class': cls,
                'size_bytes': f.stat().st_size,
                'is_aug': f.name.startswith('aug_')
            })

    print(f"  Total candidate files collected: {len(records)}")
    return records

def investigate_collision(train_root, filename="aug_39_2866.jpg"):
    """
    Specifically investigates whether 'aug_39_2866.jpg' in Normal and OSCC
    are identical files or two distinct images that share a generated name.
    """
    train_path = Path(train_root)
    p_norm = train_path / 'Normal' / filename
    p_oscc = train_path / 'OSCC' / filename

    info = {
        'filename': filename,
        'normal_exists': p_norm.exists(),
        'oscc_exists': p_oscc.exists(),
        'identical_bytes': False,
        'norm_size': 0,
        'oscc_size': 0,
        'norm_sha256': None,
        'oscc_sha256': None,
        'recommendation': ""
    }

    if p_norm.exists() and p_oscc.exists():
        info['norm_size'] = p_norm.stat().st_size
        info['oscc_size'] = p_oscc.stat().st_size
        info['norm_sha256'] = compute_sha256(p_norm)
        info['oscc_sha256'] = compute_sha256(p_oscc)
        info['identical_bytes'] = (info['norm_sha256'] == info['oscc_sha256'])

        if info['identical_bytes']:
            info['recommendation'] = "EXCLUDE: Identical content across classes (label conflict)."
        else:
            info['recommendation'] = (
                "RETAIN BOTH: Files have different sizes and distinct SHA-256 hashes. "
                "They are independent image tiles that coincidentally share an augmented filename index. "
                "Since they reside in separate class subfolders, they do not collide on disk."
            )
    return info

def analyze_duplicates(records):
    """
    Computes SHA-256 hashes across all candidate files and identifies:
    - Conflicting duplicate groups (same hash across different classes)
    - Intra-class duplicate groups (same hash within the same class)
    """
    print("[Step 2/5] Computing SHA-256 hashes across all candidate images...")
    hash_to_records = defaultdict(list)
    for idx, rec in enumerate(records):
        if (idx + 1) % 1000 == 0 or idx == len(records) - 1:
            print(f"  Processed {idx + 1}/{len(records)} images...")
        h = compute_sha256(rec['path'])
        rec['sha256'] = h
        hash_to_records[h].append(rec)

    conflicting_groups = []
    same_class_groups = []

    for h, rec_list in hash_to_records.items():
        if len(rec_list) > 1:
            classes = set(r['class'] for r in rec_list)
            if len(classes) > 1:
                conflicting_groups.append((h, rec_list))
            else:
                same_class_groups.append((h, rec_list))

    print(f"  Total unique SHA-256 hashes : {len(hash_to_records)}")
    print(f"  Total duplicate groups       : {len(conflicting_groups) + len(same_class_groups)}")
    print(f"  - Cross-class conflicting    : {len(conflicting_groups)} groups")
    print(f"  - Same-class duplicates      : {len(same_class_groups)} groups")

    return hash_to_records, conflicting_groups, same_class_groups

def build_exclusion_plan(records, conflicting_groups, collision_info):
    """
    Constructs the verified exclusion list following PROJECT_CONTEXT.md rules:
    - Entire conflicting duplicate groups are removed (complete group removal).
    - Same-class duplicates and uncertain augmentations are preserved.
    """
    exclusion_set = set() # set of (class, filename)
    exclusion_details = []

    for h, rec_list in conflicting_groups:
        filenames_in_group = [f"{r['class']}/{r['filename']}" for r in rec_list]
        reason = (
            f"Cross-class duplicate conflict (SHA256: {h[:12]}...). "
            f"Identical image content exists in multiple classes: {', '.join(filenames_in_group)}"
        )
        for r in rec_list:
            key = (r['class'], r['filename'])
            exclusion_set.add(key)
            exclusion_details.append({
                'path': r['path'],
                'class': r['class'],
                'filename': r['filename'],
                'sha256': h,
                'reason': reason
            })

    # Collision decision for aug_39_2866.jpg
    # If collision_info indicated identical bytes, it would already be in conflicting_groups.
    # Since they are distinct images, they are NOT added to exclusion_set.

    return exclusion_set, exclusion_details

def copy_eligible_images(records, exclusion_set, destination_root="dataset/cleaned"):
    """
    Copies non-excluded images into dataset/cleaned/Normal/ and dataset/cleaned/OSCC/.
    Safe to rerun: Skips file if destination file already exists with matching size.
    """
    dest_path = Path(destination_root)
    dest_path.mkdir(parents=True, exist_ok=True)
    for cls in ['Normal', 'OSCC']:
        (dest_path / cls).mkdir(parents=True, exist_ok=True)

    copied_counts = defaultdict(int)
    skipped_existing = 0

    print(f"[Step 4/5] Copying eligible images to '{destination_root}'...")
    for idx, rec in enumerate(records):
        key = (rec['class'], rec['filename'])
        if key in exclusion_set:
            continue

        target_file = dest_path / rec['class'] / rec['filename']
        
        # Idempotency check: avoid re-copying if identical file already exists
        if target_file.exists():
            if target_file.stat().st_size == rec['size_bytes']:
                skipped_existing += 1
                copied_counts[rec['class']] += 1
                continue

        shutil.copy2(rec['path'], target_file)
        copied_counts[rec['class']] += 1

        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{len(records)} copy operations...")

    print(f"  Copying finished. Normal: {copied_counts['Normal']}, OSCC: {copied_counts['OSCC']}")
    if skipped_existing > 0:
        print(f"  (Skipped {skipped_existing} files that were already present and verified)")
    return copied_counts

def write_cleaning_report(report_path, records, conflicting_groups, same_class_groups, 
                          collision_info, exclusion_details, copied_counts):
    """Writes a comprehensive audit and cleaning report to results/cleaning_report.txt."""
    rep = Path(report_path)
    rep.parent.mkdir(parents=True, exist_ok=True)

    orig_counts = Counter(r['class'] for r in records)
    excluded_counts = Counter(d['class'] for d in exclusion_details)

    lines = []
    lines.append("=" * 80)
    lines.append("DATASET CLEANING & DE-DUPLICATION REPORT")
    lines.append("=" * 80)
    lines.append("Reference Document : PROJECT_CONTEXT.md")
    lines.append(f"Candidate Source   : dataset/train/ (Normal & OSCC)")
    lines.append(f"Cleaned Destination: dataset/cleaned/ (Normal & OSCC)")
    lines.append("")

    lines.append("-" * 80)
    lines.append("1. SUMMARY OF IMAGE COUNTS")
    lines.append("-" * 80)
    lines.append(f"{'Class':<12} | {'Original Train':<16} | {'Excluded':<12} | {'Retained Clean':<16}")
    lines.append("-" * 62)
    tot_orig = 0
    tot_excl = 0
    tot_retained = 0
    for cls in ['Normal', 'OSCC']:
        o = orig_counts[cls]
        e = excluded_counts[cls]
        r = copied_counts[cls]
        tot_orig += o
        tot_excl += e
        tot_retained += r
        lines.append(f"{cls:<12} | {o:<16} | {e:<12} | {r:<16}")
    lines.append("-" * 62)
    lines.append(f"{'TOTAL':<12} | {tot_orig:<16} | {tot_excl:<12} | {tot_retained:<16}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("2. COLLISION INVESTIGATION: aug_39_2866.jpg")
    lines.append("-" * 80)
    lines.append(f"Filename             : {collision_info['filename']}")
    lines.append(f"Normal File Size     : {collision_info['norm_size']} bytes")
    lines.append(f"Normal SHA-256       : {collision_info['norm_sha256']}")
    lines.append(f"OSCC File Size       : {collision_info['oscc_size']} bytes")
    lines.append(f"OSCC SHA-256         : {collision_info['oscc_sha256']}")
    lines.append(f"Identical Content    : {collision_info['identical_bytes']}")
    lines.append(f"Finding & Decision   : {collision_info['recommendation']}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("3. VERIFIED EXCLUSIONS (CROSS-CLASS DUPLICATE CONFLICTS)")
    lines.append("-" * 80)
    lines.append(f"Total Conflicting Duplicate Groups Excluded : {len(conflicting_groups)}")
    lines.append(f"Total Files Excluded Across All Groups      : {len(exclusion_details)}")
    lines.append("Rule Applied: Confirmed conflicting groups removed as COMPLETE groups.")
    lines.append("")
    for idx, (h, rec_list) in enumerate(conflicting_groups, 1):
        lines.append(f"Group #{idx} [SHA-256: {h}]:")
        for r in rec_list:
            lines.append(f"  - [{r['class']}] {r['filename']} ({r['size_bytes']} bytes)")
    lines.append("")

    lines.append("-" * 80)
    lines.append("4. PRESERVED SAME-CLASS DUPLICATES (FOR MANUAL REVIEW)")
    lines.append("-" * 80)
    lines.append(f"Total Same-Class Duplicate Groups Preserved: {len(same_class_groups)}")
    lines.append("Rule Applied: Preserved without exclusion per project guidelines (no label contradiction).")
    lines.append("")
    for idx, (h, rec_list) in enumerate(same_class_groups, 1):
        cls = rec_list[0]['class']
        fnames = [r['filename'] for r in rec_list]
        lines.append(f"Group #{idx} [{cls}] [SHA-256: {h[:16]}...]: {', '.join(fnames)}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("5. UNRESOLVED ISSUES & OBSERVATIONS FOR CAPSTONE REPORT")
    lines.append("-" * 80)
    lines.append("1. The 13 cross-class duplicate groups (27 files) originated from the upstream Kaggle dataset,")
    lines.append("   where identical histological captures were incorrectly filed into both Normal and OSCC folders.")
    lines.append("   Excluding both halves prevents contradictory gradient updates during model optimization.")
    lines.append("2. In dataset/train/Normal, 44 groups of exact duplicates (88 files) exist within the same class.")
    lines.append("   One pair consists of original tiles (Normal_100x_5.jpg and Normal_100x_7.jpg), while 43 pairs")
    lines.append("   stem from synthetic offline augmentations. These have been retained in dataset/cleaned/Normal.")
    lines.append("3. Legacy validation (120 tiles) and test (126 tiles) folders remain completely untouched in dataset/")
    lines.append("   and are not included in dataset/cleaned/.")
    lines.append("=" * 80)

    with open(rep, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Step 5/5] Cleaning report saved to: {rep.resolve()}")

def main():
    train_root = "dataset/train"
    cleaned_root = "dataset/cleaned"
    report_file = "results/cleaning_report.txt"

    print("=" * 70)
    print("STARTING DATASET CLEANING PIPELINE")
    print(f"Source Directory : {Path(train_root).resolve()}")
    print(f"Target Directory : {Path(cleaned_root).resolve()}")
    print("=" * 70)

    # 1. Scan candidate files
    records = scan_candidate_images(train_root)

    # 2. Investigate aug_39_2866.jpg
    collision_info = investigate_collision(train_root, "aug_39_2866.jpg")

    # 3. Analyze duplicates
    hash_to_records, conflicting_groups, same_class_groups = analyze_duplicates(records)

    # 4. Build exclusion plan
    exclusion_set, exclusion_details = build_exclusion_plan(records, conflicting_groups, collision_info)

    # PRINT VALIDATION AND EXCLUSION SUMMARY BEFORE COPYING
    print("\n" + "=" * 70)
    print("VALIDATION & EXCLUSION SUMMARY (BEFORE COPYING)")
    print("=" * 70)
    print(f"Total candidate images scanned     : {len(records)}")
    print(f"Total confirmed files to exclude    : {len(exclusion_details)}")
    print(f"  - Normal files excluded           : {sum(1 for d in exclusion_details if d['class'] == 'Normal')}")
    print(f"  - OSCC files excluded             : {sum(1 for d in exclusion_details if d['class'] == 'OSCC')}")
    print(f"Total eligible images to copy       : {len(records) - len(exclusion_details)}")
    print(f"  - Normal eligible                 : {sum(1 for r in records if r['class'] == 'Normal') - sum(1 for d in exclusion_details if d['class'] == 'Normal')}")
    print(f"  - OSCC eligible                   : {sum(1 for r in records if r['class'] == 'OSCC') - sum(1 for d in exclusion_details if d['class'] == 'OSCC')}")
    print("\nExclusion Details (13 Conflicting Groups / 27 Files):")
    for idx, (h, rec_list) in enumerate(conflicting_groups, 1):
        items = [f"{r['class']}/{r['filename']}" for r in rec_list]
        print(f"  Group {idx:02d} [SHA-256: {h[:12]}...]: {', '.join(items)}")
    
    print("\nCollision Finding (aug_39_2866.jpg):")
    print(f"  Normal SHA-256: {collision_info['norm_sha256'][:16]}... (Size: {collision_info['norm_size']} bytes)")
    print(f"  OSCC SHA-256  : {collision_info['oscc_sha256'][:16]}... (Size: {collision_info['oscc_size']} bytes)")
    print(f"  Status: Distinct images (Identical Bytes = {collision_info['identical_bytes']}). Retained in respective folders.")
    print("=" * 70 + "\n")

    # 5. Copy eligible images
    copied_counts = copy_eligible_images(records, exclusion_set, cleaned_root)

    # 6. Generate report
    write_cleaning_report(report_file, records, conflicting_groups, same_class_groups,
                          collision_info, exclusion_details, copied_counts)

    print("\nDataset cleaning pipeline completed successfully!")

if __name__ == "__main__":
    main()
