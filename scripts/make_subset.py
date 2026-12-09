
"""
make_subset.py
 
Pull a small, manageable subset out of the full MIMIC-III-Ext-PPG metadata.csv.
 
What it does:
  1. Reads metadata.csv in chunks (so the whole file never sits in memory),
     keeping only the columns we need for quality classification.
  2. Keeps only rows from one top-level folder (e.g. "p00").
  3. Picks patients, one of two ways:
       --max-patients N   N patients at random (the original 20-patient subset)
       --per-fold N       N patients from EACH of the 10 strat_folds, so every
                          fold is filled evenly. Patients already downloaded
                          are picked first, to save download time.
  4. Checks which segments actually exist on disk in data/raw/.
  5. Saves the subset to data/processed/, plus a list of the patient folders
     that still need downloading, and prints a summary.
 
Run from the project root (ppg-signal-quality-ml/):
    python scripts/make_subset.py --folder p00 --max-patients 20
    python scripts/make_subset.py --folder p00 --per-fold 5 --keep-missing
    python scripts/make_subset.py --folder p00 --per-fold 5 --af-per-fold 2 --keep-missing
"""
 
import argparse
import os
 
import pandas as pd
 
# ---------------------------------------------------------------------------
# Paths (relative to the project root)
# ---------------------------------------------------------------------------
METADATA_PATH = os.path.join("data", "metadata", "metadata.csv")
RAW_DIR = os.path.join("data", "raw")              # p00/ should live in here
PROCESSED_DIR = os.path.join("data", "processed")
 
# Only the columns we need right now
USECOLS = [
    "subject_id",
    "folder_path",
    "signal_file_name",
    "event_rhythm",
    "vector_10s_pleth_sqi",
    "vector_10s_ecg_sqi",
    "vector_10s_hr",
    "strat_fold",
]
 
CHUNKSIZE = 500_000
APPROX_KB_PER_SEGMENT = 27   # .dat (22-30 KB) + .hea (~0.2 KB)
 
 
def load_folder_subset(folder: str) -> pd.DataFrame:
    """Stream through metadata.csv and keep rows whose folder_path starts with `folder/`."""
    prefix = folder.rstrip("/") + "/"
    kept = []
    total_rows = 0
 
    for chunk in pd.read_csv(METADATA_PATH, usecols=USECOLS, chunksize=CHUNKSIZE):
        total_rows += len(chunk)
        kept.append(chunk[chunk["folder_path"].str.startswith(prefix)])
        print(f"  scanned {total_rows:,} rows...", end="\r")
 
    print()
    df = pd.concat(kept, ignore_index=True)
    print(f"Kept {len(df):,} of {total_rows:,} rows for folder '{folder}'")
    return df
 
 
def patient_folder(folder_path: str) -> str:
    """'p00/p000262/3021418_0006_0_7' -> 'p00/p000262'"""
    return "/".join(folder_path.split("/")[:2])
 
 
def patients_on_disk(df: pd.DataFrame) -> set:
    """subject_ids whose patient folder already exists (and isn't empty) in RAW_DIR."""
    folders = df[["subject_id", "folder_path"]].drop_duplicates("subject_id")
    have = set()
    for sid, fp in zip(folders["subject_id"], folders["folder_path"]):
        path = os.path.join(RAW_DIR, patient_folder(fp))
        if os.path.isdir(path) and os.listdir(path):
            have.add(sid)
    return have
 
 
def cap_patients(df: pd.DataFrame, max_patients: int, seed: int = 0) -> pd.DataFrame:
    """Randomly keep at most `max_patients` patients (all of their segments)."""
    patients = df["subject_id"].drop_duplicates()
    if len(patients) <= max_patients:
        return df
    chosen = patients.sample(n=max_patients, random_state=seed)
    return df[df["subject_id"].isin(chosen)].reset_index(drop=True)
 
 
def pick_per_fold(df: pd.DataFrame, per_fold: int, seed: int = 0, prefer: set = frozenset(),
                  af_per_fold: int = 0) -> pd.DataFrame:
    """Keep `per_fold` patients from each strat_fold (all of their segments).
 
    Within each fold:
      1. First pick up to `af_per_fold` patients who have any AF segments.
      2. Then fill the remaining spots from everyone else.
    In both steps, patients in `prefer` (already downloaded) come first and
    the rest are picked at random.
    """
    patients = df[["subject_id", "strat_fold"]].drop_duplicates()
 
    # Each patient should live in exactly one fold
    n_folds = patients.groupby("subject_id")["strat_fold"].nunique()
    if (n_folds > 1).any():
        raise ValueError("Some patients appear in more than one fold")
 
    af_patients = set(df.loc[df["event_rhythm"] == "AF", "subject_id"])
 
    def ranked(grp):
        """Random order, but already-downloaded patients first."""
        grp = grp.sample(frac=1, random_state=seed)
        grp = grp.assign(have=grp["subject_id"].isin(prefer))
        return grp.sort_values("have", ascending=False, kind="stable")["subject_id"].tolist()
 
    chosen = []
    for fold, grp in patients.groupby("strat_fold"):
        order = ranked(grp)
        picked = [s for s in order if s in af_patients][:min(af_per_fold, per_fold)]
        if len(picked) < min(af_per_fold, per_fold):
            print(f"  note: fold {fold} only has {len(picked)} AF patients in this folder")
        picked += [s for s in order if s not in picked][:per_fold - len(picked)]
        if len(picked) < per_fold:
            print(f"  note: fold {fold} only has {len(picked)} patients in this folder")
        chosen += picked
 
    return df[df["subject_id"].isin(chosen)].reset_index(drop=True)
 
 
def mark_files_on_disk(df: pd.DataFrame) -> pd.DataFrame:
    """Add an `on_disk` column: True if the .hea file for that segment exists in RAW_DIR."""
    df = df.copy()
    df["on_disk"] = df["folder_path"].apply(
        lambda p: os.path.exists(os.path.join(RAW_DIR, p + ".hea"))
    )
    return df
 
 
def print_summary(df: pd.DataFrame) -> None:
    print("\n=== Summary ===")
    print(f"Segments: {len(df):,}")
    print(f"Unique patients: {df['subject_id'].nunique():,}")
    print(f"Segments found on disk: {df['on_disk'].sum():,} / {len(df):,}")
 
    print("\nRhythm counts:")
    print(df["event_rhythm"].value_counts().to_string())
 
    print("\nPer fold:")
    per_fold = df.groupby("strat_fold").agg(
        patients=("subject_id", "nunique"),
        segments=("subject_id", "size"),
        af_patients=("subject_id", lambda s: s[df.loc[s.index, "event_rhythm"] == "AF"].nunique()),
    )
    print(per_fold.to_string())
 
    missing = df[~df["on_disk"]]
    if len(missing):
        gb = len(missing) * APPROX_KB_PER_SEGMENT / 1024 / 1024
        print(f"\nStill to download: {missing['subject_id'].nunique()} patients, "
              f"{len(missing):,} segments (~{gb:.1f} GB, ~{2 * len(missing):,} files)")
 
    sample = df["vector_10s_pleth_sqi"].iloc[0]
    print(f"\nType of vector_10s_pleth_sqi entries: {type(sample)}")
 
 
def main():
    parser = argparse.ArgumentParser(description="Make a subset of MIMIC-III-Ext-PPG metadata.")
    parser.add_argument("--folder", default="p00", help="Top-level folder to keep, e.g. p00")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--max-patients", type=int, default=None,
                      help="Keep N patients at random")
    pick.add_argument("--per-fold", type=int, default=None,
                      help="Keep N patients from each of the 10 strat_folds")
    parser.add_argument("--af-per-fold", type=int, default=0,
                        help="With --per-fold: guarantee at least this many AF patients per fold")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for picking patients")
    parser.add_argument("--keep-missing", action="store_true",
                        help="Keep rows whose signal files aren't downloaded yet")
    args = parser.parse_args()
 
    df = load_folder_subset(args.folder)
 
    if args.max_patients is not None:
        df = cap_patients(df, args.max_patients, seed=args.seed)
        tag = f"{args.max_patients}pts"
        print(f"Capped to {df['subject_id'].nunique()} patients ({len(df):,} segments)")
    elif args.per_fold is not None:
        have = patients_on_disk(df)
        print(f"Patients already downloaded in '{args.folder}': {len(have)}")
        df = pick_per_fold(df, args.per_fold, seed=args.seed, prefer=have, af_per_fold=args.af_per_fold)
        tag = f"{args.per_fold}perfold" + (f"_{args.af_per_fold}af" if args.af_per_fold else "")
        print(f"Picked {df['subject_id'].nunique()} patients ({len(df):,} segments)")
    else:
        tag = ""
 
    df = mark_files_on_disk(df)
    print_summary(df)
 
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
 
    # Patient folders that still need downloading (feed this to the wget loop)
    todo = sorted(df.loc[~df["on_disk"], "folder_path"].map(patient_folder).unique())
    todo_path = os.path.join(PROCESSED_DIR, f"patients_to_download_{args.folder}{suffix}.txt")
    with open(todo_path, "w") as f:
        f.write("\n".join(todo) + ("\n" if todo else ""))
    print(f"\nWrote {len(todo)} patient folders still to download to {todo_path}")
 
    if not args.keep_missing:
        df = df[df["on_disk"]].reset_index(drop=True)
 
    out_path = os.path.join(PROCESSED_DIR, f"metadata_{args.folder}{suffix}.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} rows to {out_path}")
 
 
if __name__ == "__main__":
    main()
 