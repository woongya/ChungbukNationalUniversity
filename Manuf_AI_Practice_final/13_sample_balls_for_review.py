from __future__ import annotations

import argparse
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
STATUS_ORDER = ("good", "warning", "defect")
STATUS_HEADER_COLORS = {
    "good": (34, 139, 34),      # BGR green
    "warning": (0, 165, 255),   # BGR orange
    "defect": (40, 40, 210),    # BGR red
}


def load_candidates_by_status(source_dir: Path) -> dict[str, list[dict[str, object]]]:
    metadata_path = source_dir / "balls_metadata.csv"
    buckets: dict[str, list[dict[str, object]]] = {status: [] for status in STATUS_ORDER}

    if metadata_path.exists():
        df = pd.read_csv(metadata_path)
        if "status" in df.columns and "file_path" in df.columns:
            for status in STATUS_ORDER:
                sub = df[df["status"] == status]
                for _, row in sub.iterrows():
                    raw_path = Path(str(row["file_path"]))
                    if not raw_path.is_absolute():
                        candidate_path = raw_path if raw_path.exists() else (source_dir / raw_path.name)
                        if not candidate_path.exists():
                            candidate_path = source_dir / status / raw_path.name
                    else:
                        candidate_path = raw_path
                    if candidate_path.exists():
                        item = row.to_dict()
                        item["resolved_path"] = candidate_path
                        buckets[status].append(item)
            if any(buckets.values()):
                return buckets

    # Fallback: scan good/warning/defect directories directly
    for status in STATUS_ORDER:
        status_dir = source_dir / status
        if not status_dir.is_dir():
            continue
        files = sorted(p for p in status_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for path in files:
            buckets[status].append(
                {
                    "status": status,
                    "file_path": str(path),
                    "resolved_path": path,
                }
            )
    return buckets


def build_contact_sheet(
    status: str,
    sampled_items: list[dict[str, object]],
    out_path: Path,
    cols: int = 10,
    thumb_size: int = 96,
) -> None:
    if not sampled_items:
        return

    count = len(sampled_items)
    cols = max(1, min(cols, count))
    rows = math.ceil(count / cols)

    pad = 8
    label_h = 34
    cell_w = thumb_size + pad * 2
    cell_h = thumb_size + label_h + pad * 2
    header_h = 46

    canvas_w = cols * cell_w + pad
    canvas_h = header_h + rows * cell_h + pad
    canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)

    header_color = STATUS_HEADER_COLORS.get(status, (60, 60, 60))
    cv2.rectangle(canvas, (0, 0), (canvas_w, header_h), header_color, -1)
    cv2.putText(
        canvas,
        f"{status.upper()} - Random Sample ({count} balls)",
        (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for idx, item in enumerate(sampled_items):
        r = idx // cols
        c = idx % cols
        x0 = pad // 2 + c * cell_w
        y0 = header_h + pad // 2 + r * cell_h

        cv2.rectangle(
            canvas,
            (x0 + 2, y0 + 2),
            (x0 + cell_w - 2, y0 + cell_h - 2),
            (255, 255, 255),
            -1,
        )
        cv2.rectangle(
            canvas,
            (x0 + 2, y0 + 2),
            (x0 + cell_w - 2, y0 + cell_h - 2),
            (210, 214, 220),
            1,
        )

        img_path = Path(str(item["resolved_path"]))
        img = cv2.imread(str(img_path))
        if img is not None and img.size > 0:
            resized = cv2.resize(img, (thumb_size, thumb_size), interpolation=cv2.INTER_CUBIC)
            tx = x0 + pad
            ty = y0 + pad
            canvas[ty : ty + thumb_size, tx : tx + thumb_size] = resized

        prob_val = item.get("defect_prob")
        if prob_val is not None and not pd.isna(prob_val):
            line1 = f"#{idx + 1:03d} p={float(prob_val):.2f}"
        else:
            line1 = f"#{idx + 1:03d}"

        reasons = item.get("defect_reasons")
        if reasons is not None and not pd.isna(reasons) and str(reasons).strip():
            line2 = str(reasons).strip()[:16]
        else:
            line2 = img_path.stem[-16:]

        text_x = x0 + pad
        text_y1 = y0 + pad + thumb_size + 14
        text_y2 = y0 + pad + thumb_size + 29
        cv2.putText(canvas, line1, (text_x, text_y1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (text_x, text_y2), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (95, 95, 95), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def sample_balls(
    source_dir: Path,
    output_dir: Path,
    per_class: int = 100,
    seed: int = 42,
    cols: int = 10,
    thumb_size: int = 96,
    make_grid: bool = True,
    keep_existing: bool = False,
) -> None:
    if not source_dir.exists():
        raise FileNotFoundError(f"원본 폴더를 찾을 수 없습니다: {source_dir}")

    buckets = load_candidates_by_status(source_dir)
    rng = random.Random(None if seed < 0 else seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    sampled_records: list[dict[str, object]] = []

    for status in STATUS_ORDER:
        items = buckets.get(status, [])
        status_out_dir = output_dir / status
        if status_out_dir.exists() and not keep_existing:
            shutil.rmtree(status_out_dir)
        status_out_dir.mkdir(parents=True, exist_ok=True)

        if not items:
            print(f"[{status:7s}] 추출할 이미지가 없습니다 (0개)")
            continue

        sample_count = min(per_class, len(items))
        chosen = rng.sample(items, sample_count)

        for idx, item in enumerate(chosen, start=1):
            src_path = Path(str(item["resolved_path"]))
            dst_name = f"{idx:03d}_{src_path.name}"
            dst_path = status_out_dir / dst_name
            shutil.copy2(src_path, dst_path)

            record = {k: v for k, v in item.items() if k != "resolved_path"}
            record["sample_index"] = idx
            record["sampled_file_path"] = str(dst_path)
            sampled_records.append(record)

        if make_grid:
            grid_path = output_dir / f"{status}_grid.png"
            build_contact_sheet(
                status=status,
                sampled_items=chosen,
                out_path=grid_path,
                cols=cols,
                thumb_size=thumb_size,
            )

        note = " (전체 보유량)" if sample_count < per_class else ""
        print(f"[{status:7s}] {sample_count}/{per_class}개 추출 완료{note} -> {status_out_dir}")

    metadata_out = output_dir / "sampled_metadata.csv"
    pd.DataFrame(sampled_records).to_csv(metadata_out, index=False, encoding="utf-8-sig")
    print(f"[DONE] 총 {len(sampled_records)}개 샘플 저장 완료")
    print(f"[METADATA] {metadata_out}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="양품(good)/주의(warning)/불량(defect) 볼 이미지를 클래스별 N개씩 랜덤 추출해 육안 확인용으로 저장합니다."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("outputs/extracted_balls"),
        help="12_ball_image_extractor.py 출력 폴더 경로 (기본값: outputs/extracted_balls)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/review_samples"),
        help="랜덤 추출 결과를 저장할 폴더 경로 (기본값: outputs/review_samples)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="클래스당 랜덤 추출 개수 (기본값: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="랜덤 시드 (-1이면 실행할 때마다 다른 랜덤 샘플 추출, 기본값: 42)",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=10,
        help="모아보기 그리드 이미지 가로 열 수 (기본값: 10)",
    )
    parser.add_argument(
        "--thumb-size",
        type=int,
        default=96,
        help="모아보기 그리드 내 개별 볼 확대 크기(px) (기본값: 96)",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="모아보기 그리드 이미지(*_grid.png)를 생성하지 않음",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="기존 출력 폴더의 파일을 지우지 않고 유지",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    sample_balls(
        source_dir=args.source,
        output_dir=args.output,
        per_class=args.count,
        seed=args.seed,
        cols=args.cols,
        thumb_size=args.thumb_size,
        make_grid=not args.no_grid,
        keep_existing=args.keep_existing,
    )


if __name__ == "__main__":
    main()
