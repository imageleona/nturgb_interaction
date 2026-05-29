"""Delete (zero out) a fixed percentage of skeleton joints from training/test JSONs.

Simulates missing skeleton data to probe model robustness. Each joint's (x, y) is
set to (0, 0) -- the same value dataset.py treats as missing/padding.

Deletion is per joint-per-frame: a "unit" is one joint in one frame. Only joints
that are currently present (not already (0, 0)) are eligible for deletion, so the
realized deletion matches --amount as a fraction of genuinely tracked data. Every
sample loses the same fraction; which joints are removed is random but seeded.
"""

import argparse
import json
import os
import sys

import numpy as np

INPUT_CHANNELS = 2


def split_sequences(raw_data):
    """Return a list of sequences. Handles both a single sequence and a list of them."""
    if not isinstance(raw_data, list) or len(raw_data) == 0:
        return []
    if (
        isinstance(raw_data[0], list)
        and len(raw_data[0]) > 0
        and isinstance(raw_data[0][0], list)
    ):
        return raw_data
    return [raw_data]


def occlude_sequence(seq, amount_frac, rng):
    """Zero out amount_frac of currently-present joints in one sequence.

    seq: (frames, feat_dim) list. feat_dim must be even (joints x 2).
    Returns (new_seq_list, n_present, n_deleted).
    """
    arr = np.asarray(seq, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] % INPUT_CHANNELS != 0:
        return seq, 0, 0

    frames, feat_dim = arr.shape
    n_joints = feat_dim // INPUT_CHANNELS
    joints = arr.reshape(frames, n_joints, INPUT_CHANNELS)

    # A joint is "present" if it is not exactly (0, 0).
    present = np.any(joints != 0.0, axis=2)  # (frames, n_joints)
    present_idx = np.argwhere(present)       # (n_present, 2) -> [frame, joint]
    n_present = len(present_idx)
    if n_present == 0:
        return seq, 0, 0

    n_delete = int(round(amount_frac * n_present))
    n_delete = min(n_delete, n_present)
    if n_delete > 0:
        chosen = rng.choice(n_present, size=n_delete, replace=False)
        for fi, ji in present_idx[chosen]:
            joints[fi, ji, :] = 0.0

    new_seq = joints.reshape(frames, feat_dim).tolist()
    return new_seq, n_present, n_delete


def process_file(in_path, out_path, amount_frac, rng):
    with open(in_path, "r", encoding="utf-8") as f:
        content = json.load(f)

    sequences = split_sequences(content.get("data", []))
    total_present = total_deleted = 0
    new_sequences = []
    for seq in sequences:
        new_seq, n_present, n_deleted = occlude_sequence(seq, amount_frac, rng)
        new_sequences.append(new_seq)
        total_present += n_present
        total_deleted += n_deleted

    # Preserve original nesting: if input was a single sequence, write a single one.
    raw = content.get("data", [])
    if new_sequences and not (
        isinstance(raw, list) and raw and isinstance(raw[0], list)
        and raw[0] and isinstance(raw[0][0], list)
    ):
        content["data"] = new_sequences[0]
    else:
        content["data"] = new_sequences

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(content, f)

    return total_present, total_deleted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input-dir", required=True, help="Root dir of input JSONs (recursed)")
    parser.add_argument("-o", "--output-dir", required=True, help="Root dir for output (structure mirrored)")
    parser.add_argument("-a", "--amount", type=float, required=True,
                        help="Percentage 0-100 of present joints to delete per sample")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    args = parser.parse_args()

    if not 0.0 <= args.amount <= 100.0:
        parser.error("--amount must be between 0 and 100")
    if not os.path.isdir(args.input_dir):
        parser.error(f"input dir not found: {args.input_dir}")

    amount_frac = args.amount / 100.0
    rng = np.random.default_rng(args.seed)

    # Sorted walk -> deterministic ordering -> reproducible from --seed.
    json_files = []
    for root, _, files in os.walk(args.input_dir):
        for name in sorted(files):
            if name.lower().endswith(".json"):
                json_files.append(os.path.join(root, name))
    json_files.sort()

    if not json_files:
        print(f"No JSON files found under {args.input_dir}")
        sys.exit(1)

    grand_present = grand_deleted = 0
    for in_path in json_files:
        rel = os.path.relpath(in_path, args.input_dir)
        out_path = os.path.join(args.output_dir, rel)
        present, deleted = process_file(in_path, out_path, amount_frac, rng)
        grand_present += present
        grand_deleted += deleted
        print(f"{rel}: deleted {deleted}/{present} present joints")

    realized = (100.0 * grand_deleted / grand_present) if grand_present else 0.0
    print(f"\nDone. {len(json_files)} files -> {args.output_dir}")
    print(f"Requested {args.amount:.1f}%  |  realized {realized:.2f}% "
          f"({grand_deleted}/{grand_present} present joints zeroed)")


if __name__ == "__main__":
    main()
