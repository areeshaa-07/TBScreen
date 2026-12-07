"""Build train/val/test manifests.

- TBX11K: 70/15/15 stratified split, after deduplication of 126 duplicate pairs.
  Source: TBX11K_train.txt + TBX11K_val.txt (native only — NOT all_*.txt, which
  include Montgomery/Shenzhen images in imgs/extra/ and would leak into the
  cross-dataset test).
- Montgomery, Shenzhen: test-only manifests (no training on them).

Documents a known limitation: TBX11K does not expose patient IDs, so we cannot
guarantee patient-level grouping. Byte-identical duplicates are removed
(verified 126 pairs, 0 class-spanning); this is the best we can do without IDs.
"""
import json
import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW  = ROOT / "data" / "raw"
MAN  = ROOT / "data" / "manifests"
TBX  = RAW / "tbx11k" / "TBX11K"
MS   = RAW / "montgomery_shenzhen"


def tbx_binary(rel: str) -> int:
    cls = rel.split("/")[0]
    if cls == "tb":
        return 1
    if cls in ("health", "sick"):
        return 0
    raise ValueError(f"unexpected class: {rel}")


def clinical_label(txt: Path) -> int:
    """0 if last non-empty line is 'normal'/'normale', else 1.
    Matches official Montgomery (58/80) and Shenzhen (336/326) counts.
    Correctly handles negation traps like 'pt had previously normal cxr ... active TB'."""
    lines = [ln.strip().lower() for ln in txt.read_text(errors="ignore").splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    return 0 if last in ("normal", "normale") else 1


def main() -> None:
    MAN.mkdir(parents=True, exist_ok=True)
    random.seed(42)

    # -- 1. Load duplicate map, drop second copies deterministically
    dup_map = json.loads((MAN / "_duplicates.json").read_text())
    drop = set()
    for h, entries in dup_map.items():
        classes = {c for c, _ in entries}
        if len(classes) > 1:
            print(f"WARN class-spanning duplicate {h[:12]}: {entries} — skipping")
            continue
        keep = sorted(e[1] for e in entries)[0]
        for _, rel in entries:
            if rel != keep:
                drop.add(rel)
    print(f"Duplicate second copies to drop: {len(drop)}")

    # -- 2. Build TBX11K pool (native train+val only)
    lists = TBX / "lists"
    pool = []
    for fname in ("TBX11K_train.txt", "TBX11K_val.txt"):
        for ln in (lists / fname).read_text().splitlines():
            rel = ln.strip()
            if rel and rel not in drop:
                pool.append((rel, tbx_binary(rel)))
    print(f"TBX11K pool after dedup: {len(pool)}")

    rels   = [r for r, _ in pool]
    labels = [y for _, y in pool]

    # -- 3. Stratified 70/15/15
    tr_r, tmp_r, tr_y, tmp_y = train_test_split(
        rels, labels, test_size=0.30, stratify=labels, random_state=42)
    va_r, te_r, va_y, te_y = train_test_split(
        tmp_r, tmp_y, test_size=0.50, stratify=tmp_y, random_state=42)

    def make_df(split_rels, split_ys, split_name):
        return pd.DataFrame({
            "path":    [str(TBX / "imgs" / r) for r in split_rels],
            "relpath": split_rels,
            "label":   split_ys,
            "dataset": "tbx11k",
            "split":   split_name,
        })

    df_tr = make_df(tr_r, tr_y, "train")
    df_va = make_df(va_r, va_y, "val")
    df_te = make_df(te_r, te_y, "test")
    df_tbx = pd.concat([df_tr, df_va, df_te], ignore_index=True)
    df_tbx.to_csv(MAN / "tbx11k.csv", index=False)

    print(f"TBX11K saved: train={len(df_tr)} val={len(df_va)} test={len(df_te)}")
    for name, df in [("train", df_tr), ("val", df_va), ("test", df_te)]:
        pos = int(df.label.sum())
        print(f"  {name:6s}: n={len(df):5d}  pos={pos:4d}  neg={len(df)-pos:5d}")

    # -- 4. External test manifests
    def make_external(base_dir: Path, clin_dir: Path, name: str) -> None:
        img_dir = base_dir / "CXR_png"
        rows = []
        for txt in sorted(clin_dir.glob("*.txt")):
            img = img_dir / f"{txt.stem}.png"
            if not img.exists():
                print(f"  WARN missing {img.name}")
                continue
            rows.append({
                "path":    str(img),
                "relpath": f"{name}/{txt.stem}.png",
                "label":   clinical_label(txt),
                "dataset": name,
                "split":   "test",
            })
        df = pd.DataFrame(rows)
        df.to_csv(MAN / f"{name}.csv", index=False)
        pos = int(df.label.sum())
        print(f"{name}: n={len(df)}  pos={pos}  neg={len(df)-pos}")

    make_external(MS / "montgomery" / "MontgomerySet",
                  MS / "montgomery" / "MontgomerySet" / "ClinicalReadings",
                  "montgomery")
    make_external(MS / "shenzhen" / "ChinaSet_AllFiles",
                  MS / "shenzhen" / "ChinaSet_AllFiles" / "ClinicalReadings",
                  "shenzhen")


if __name__ == "__main__":
    main()