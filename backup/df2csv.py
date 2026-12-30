"""UCI #198 Steel Plates Faults 원본 zip 아카이브를 분석용 CSV로 변환하는 스크립트.

사용법 (레포 루트 기준):
    python backup/df2csv.py
    python backup/df2csv.py --add-fault-type   # 7개 원-핫 열을 합친 단일 라벨 열 추가
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

# backup/ 폴더에 zip과 스크립트가 함께 있으므로, 출력 CSV는 상위 폴더의 data/ 아래에 저장
BACKUP_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKUP_DIR.parent
DEFAULT_ZIP_PATH = BACKUP_DIR / "steel+plates+faults.zip"
DEFAULT_CSV_PATH = ROOT_DIR / "data" / "steel_plates_faults.csv"

# UCI 공식 7개 결함 유형 (원본 오타 'K_Scatch' 그대로 유지)
FAULT_COLUMNS = [
    "Pastry",
    "Z_Scratch",
    "K_Scatch",
    "Stains",
    "Dirtiness",
    "Bumps",
    "Other_Faults",
]


def load_dataframe(
    zip_path: Path | str = DEFAULT_ZIP_PATH,
    add_fault_type: bool = False,
) -> pd.DataFrame:
    """UCI zip 내부의 변수명 파일(Faults27x7_var)과 탭 구분 본문(Faults.NNA)을 합쳐 로드."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        # 34개 열 이름 (27개 입력 특성 + 7개 원-핫 타깃)
        with zf.open("Faults27x7_var") as f:
            columns = [line.decode("utf-8").strip() for line in f if line.strip()]
        # 1,941행 탭(	) 구분 수치 데이터
        with zf.open("Faults.NNA") as f:
            df = pd.read_csv(f, sep="\t", header=None, names=columns)

    if add_fault_type:
        # 모든 행의 원-핫 타깃 합이 1이므로 idxmax로 단일 결함 유형 추출 가능
        df["Fault_Type"] = df[FAULT_COLUMNS].idxmax(axis=1)

    return df


def convert_to_csv(
    zip_path: Path | str = DEFAULT_ZIP_PATH,
    csv_path: Path | str = DEFAULT_CSV_PATH,
    add_fault_type: bool = False,
) -> Path:
    """UCI zip을 data/steel_plates_faults.csv로 변환 저장."""
    df = load_dataframe(zip_path=zip_path, add_fault_type=add_fault_type)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert UCI Steel Plates Faults zip archive to CSV."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=DEFAULT_ZIP_PATH,
        help="원본 UCI zip 파일 경로 (기본값: backup/steel+plates+faults.zip)",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="출력 CSV 파일 경로 (기본값: data/steel_plates_faults.csv)",
    )
    parser.add_argument(
        "--add-fault-type",
        action="store_true",
        help="7개 원-핫 타깃을 단일 'Fault_Type' 열로 합쳐서 함께 저장",
    )
    args = parser.parse_args()

    out_path = convert_to_csv(
        zip_path=args.zip_path,
        csv_path=args.csv_path,
        add_fault_type=args.add_fault_type,
    )
    df = pd.read_csv(out_path)
    print(f"Saved: {out_path} ({df.shape[0]} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
