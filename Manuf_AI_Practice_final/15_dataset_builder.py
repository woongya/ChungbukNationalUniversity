from __future__ import annotations

import argparse
import json
import shutil
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_labeler = import_module("14_defect_ball_labeler_ui")
build_ball_keys_series = _labeler.build_ball_keys_series
compute_shadow_metrics = _labeler.compute_shadow_metrics
resolve_ball_image_path = _labeler.resolve_ball_image_path

ROOT_DIR = Path(__file__).resolve().parent


def enrich_and_copy_split(
    split_df: pd.DataFrame,
    source_dir: Path,
    split_out_dir: Path,
    split_name: str,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for _, row in split_df.iterrows():
        label = int(row["y_true"])
        cls_name = "defect" if label == 1 else "good"
        cls_dir = split_out_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        img_path = resolve_ball_image_path(source_dir, row)
        if img_path is None or not img_path.is_file():
            continue

        dst_path = cls_dir / img_path.name
        shutil.copy2(img_path, dst_path)

        img_bgr = cv2.imread(str(dst_path))
        if img_bgr is None or img_bgr.size == 0:
            continue
        shadow = compute_shadow_metrics(img_bgr)

        rec: dict[str, object] = {
            "split": split_name,
            "ball_key": str(row["_ball_key"]),
            "y_true": label,
            "class_name": cls_name,
            "defect_type": str(row.get("defect_type", "") or ""),
            "dataset_image_path": str(dst_path),
            "shadow_contrast": shadow["shadow_contrast"],
            "lower_p15": shadow["lower_p15"],
            "bg_intensity": shadow["bg_intensity"],
        }
        for col in (
            "tray_image",
            "chip_row",
            "chip_col",
            "ball_row",
            "ball_col",
            "cx",
            "cy",
            "width",
            "height",
            "roi_radius",
            "status",
            "defect_prob",
            "area",
            "diameter",
            "diameter_deviation",
            "circularity",
            "aspect_ratio",
            "fill_ratio",
            "solidity",
            "mean_intensity",
            "std_intensity",
        ):
            if col in row:
                rec[col] = row[col]
        records.append(rec)

    return pd.DataFrame(records)


def make_dataset_sample_grid(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_path: Path,
    samples_per_row: int = 8,
    thumb_size: int = 84,
) -> None:
    good_samples = train_df.head(samples_per_row)
    defect_df = test_df[test_df["y_true"] == 1]
    defect_samples = defect_df.head(samples_per_row)

    rows_spec = [
        ("Normal (Good - Train)", good_samples, (34, 139, 34)),
        ("Defect (Manual Confirmed - Test)", defect_samples, (40, 40, 210)),
    ]

    pad = 10
    label_h = 28
    section_h = 34
    cell_w = thumb_size + pad
    cell_h = thumb_size + label_h + pad

    canvas_w = samples_per_row * cell_w + pad
    canvas_h = len(rows_spec) * (section_h + cell_h) + pad
    canvas = np.full((canvas_h, canvas_w, 3), 248, dtype=np.uint8)

    y_cursor = 0
    for title, sub_df, color in rows_spec:
        cv2.rectangle(canvas, (0, y_cursor), (canvas_w, y_cursor + section_h), color, -1)
        cv2.putText(
            canvas,
            title,
            (12, y_cursor + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y_cursor += section_h

        for idx, (_, row) in enumerate(sub_df.iterrows()):
            x0 = pad // 2 + idx * cell_w
            y0 = y_cursor + pad // 2
            img = cv2.imread(str(row["dataset_image_path"]))
            if img is not None:
                up = cv2.resize(img, (thumb_size, thumb_size), interpolation=cv2.INTER_CUBIC)
                canvas[y0 : y0 + thumb_size, x0 : x0 + thumb_size] = up
            cv2.rectangle(canvas, (x0, y0), (x0 + thumb_size, y0 + thumb_size), (180, 185, 195), 1)
            caption = (
                f"sh={float(row['shadow_contrast']):+.0f} c={float(row['circularity']):.2f}"
                if "shadow_contrast" in row and "circularity" in row
                else str(row["class_name"])
            )
            cv2.putText(
                canvas,
                caption,
                (x0, y0 + thumb_size + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (40, 40, 40),
                1,
                cv2.LINE_AA,
            )
        y_cursor += cell_h

    cv2.imwrite(str(out_path), canvas)


def build_dataset(
    source_dir: Path,
    output_dir: Path,
    train_tray: str = "TB_002.tiff",
    val_tray: str = "TB_001.tiff",
    test_tray: str = "TB_000.tiff",
    train_good_count: int = 3000,
    val_good_count: int = 500,
    test_good_count: int = 500,
    seed: int = 42,
) -> dict[str, object]:
    meta_path = source_dir / "balls_metadata.csv"
    manual_path = source_dir / "confirmed_defects" / "manual_labels.csv"

    if not meta_path.is_file():
        raise FileNotFoundError(f"balls_metadata.csv를 찾을 수 없습니다: {meta_path}")
    if not manual_path.is_file():
        raise FileNotFoundError(f"confirmed_defects/manual_labels.csv를 찾을 수 없습니다: {manual_path}")

    meta_df = pd.read_csv(meta_path).reset_index(drop=True)
    meta_df["_ball_key"] = build_ball_keys_series(meta_df)

    manual_df = pd.read_csv(manual_path)
    confirmed_defects = manual_df[manual_df["manual_label"] == "defect"].copy()
    defect_key_set = set(confirmed_defects["ball_key"].astype(str))
    defect_type_map = dict(
        zip(
            confirmed_defects["ball_key"].astype(str),
            confirmed_defects["defect_type"].fillna("일반 불량").astype(str),
        )
    )

    # Train clean good pool: status == 'good' AND NOT manually marked as defect
    clean_good_df = meta_df[(meta_df["status"] == "good") & (~meta_df["_ball_key"].isin(defect_key_set))].copy()
    clean_good_df["y_true"] = 0
    clean_good_df["defect_type"] = ""

    # Realistic Val/Test normal pool: ALL balls in tray EXCEPT manually confirmed defects
    # (includes good + warning + unconfirmed boundary defect candidates, matching real production)
    realistic_normal_df = meta_df[~meta_df["_ball_key"].isin(defect_key_set)].copy()
    realistic_normal_df["y_true"] = 0
    realistic_normal_df["defect_type"] = ""

    # Confirmed defect pool
    defect_pool_df = meta_df[meta_df["_ball_key"].isin(defect_key_set)].copy()
    defect_pool_df["y_true"] = 1
    defect_pool_df["defect_type"] = defect_pool_df["_ball_key"].map(defect_type_map)

    def sample_from_pool(pool_df: pd.DataFrame, tray_name: str, count: int, rs: int) -> pd.DataFrame:
        sub = pool_df[pool_df["tray_image"] == tray_name]
        if count <= 0 or len(sub) <= count:
            return sub.copy()
        return sub.sample(n=count, random_state=rs).copy()

    # 1) Train: ONLY clean normal (status=='good') balls from train_tray
    train_raw = sample_from_pool(clean_good_df, train_tray, train_good_count, seed)

    # 2) Val: realistic normals (all non-confirmed balls) + confirmed defects from val_tray
    val_good = sample_from_pool(realistic_normal_df, val_tray, val_good_count, seed + 1)
    val_def = defect_pool_df[defect_pool_df["tray_image"] == val_tray].copy()
    val_raw = pd.concat([val_good, val_def], ignore_index=True)

    # 3) Test: realistic normals (all non-confirmed balls) + confirmed defects from test_tray
    test_good = sample_from_pool(realistic_normal_df, test_tray, test_good_count, seed + 2)
    test_def = defect_pool_df[defect_pool_df["tray_image"] == test_tray].copy()
    test_raw = pd.concat([test_good, test_def], ignore_index=True)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Train 생성 중 ({train_tray}, good only)...")
    train_out = enrich_and_copy_split(train_raw, source_dir, output_dir / "train", "train")
    print(f"  -> train: good={(train_out['y_true'] == 0).sum()}, defect={(train_out['y_true'] == 1).sum()}")

    print(f"[2/3] Val 생성 중 ({val_tray})...")
    val_out = enrich_and_copy_split(val_raw, source_dir, output_dir / "val", "val")
    print(f"  -> val  : good={(val_out['y_true'] == 0).sum()}, defect={(val_out['y_true'] == 1).sum()}")

    print(f"[3/3] Test 생성 중 ({test_tray})...")
    test_out = enrich_and_copy_split(test_raw, source_dir, output_dir / "test", "test")
    print(f"  -> test : good={(test_out['y_true'] == 0).sum()}, defect={(test_out['y_true'] == 1).sum()}")

    train_out.to_csv(output_dir / "train.csv", index=False, encoding="utf-8-sig")
    val_out.to_csv(output_dir / "val.csv", index=False, encoding="utf-8-sig")
    test_out.to_csv(output_dir / "test.csv", index=False, encoding="utf-8-sig")

    make_dataset_sample_grid(train_out, test_out, output_dir / "dataset_samples_grid.png")

    summary = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "split_policy": "tray-level separation; train=clean good only; val/test normals sampled from all non-confirmed balls (good+warning+unconfirmed defect)",
        "train_tray": train_tray,
        "val_tray": val_tray,
        "test_tray": test_tray,
        "seed": seed,
        "counts": {
            "train": {"total": len(train_out), "good": int((train_out["y_true"] == 0).sum()), "defect": 0},
            "val": {
                "total": len(val_out),
                "good": int((val_out["y_true"] == 0).sum()),
                "defect": int((val_out["y_true"] == 1).sum()),
            },
            "test": {
                "total": len(test_out),
                "good": int((test_out["y_true"] == 0).sum()),
                "defect": int((test_out["y_true"] == 1).sum()),
            },
        },
        "test_defect_types": test_out[test_out["y_true"] == 1]["defect_type"].value_counts().to_dict(),
        "val_defect_types": val_out[val_out["y_true"] == 1]["defect_type"].value_counts().to_dict(),
    }
    with (output_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[DONE] 데이터셋 생성 완료: {output_dir}")
    print(f"[SUMMARY] {output_dir / 'dataset_summary.json'}")
    print(f"[SAMPLES] {output_dir / 'dataset_samples_grid.png'}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VAD/TAD 이상 감지 학습용 데이터셋 구축 (Train=good만, Val/Test=good+수동확정defect, Tray 단위 분리)"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("outputs/extracted_balls_1.5"),
        help="원본 추출 폴더 (기본값: outputs/extracted_balls_1.5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/datasets/scale_1.5"),
        help="데이터셋 저장 폴더 (기본값: outputs/datasets/scale_1.5)",
    )
    parser.add_argument("--train-tray", type=str, default="TB_002.tiff", help="Train용 정상(good) 트레이")
    parser.add_argument("--val-tray", type=str, default="TB_001.tiff", help="Validation용 트레이")
    parser.add_argument("--test-tray", type=str, default="TB_000.tiff", help="Test용 트레이")
    parser.add_argument("--train-good", type=int, default=3000, help="Train 정상(good) 샘플 수 (0이면 전체)")
    parser.add_argument("--val-good", type=int, default=500, help="Val 정상(good) 샘플 수 (0이면 전체)")
    parser.add_argument("--test-good", type=int, default=500, help="Test 정상(good) 샘플 수 (0이면 전체)")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드 (기본값: 42)")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    build_dataset(
        source_dir=args.source,
        output_dir=args.output,
        train_tray=args.train_tray,
        val_tray=args.val_tray,
        test_tray=args.test_tray,
        train_good_count=args.train_good,
        val_good_count=args.val_good,
        test_good_count=args.test_good,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
