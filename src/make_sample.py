"""Buat sampel kecil dari steam_reviews.csv untuk uji cepat.

    python src/make_sample.py
    STEAM_CSV=sample/steam_reviews_sample.csv STEAM_PARQUET=sample/parquet jupyter lab

Sampel diambil berdasarkan hash review_id, sehingga hasilnya selalu sama dan
kedua salinan review duplikat ikut terambil. Semua baris dengan jumlah tidak valid
atau timestamp_updated yang salah juga disertakan, karena terlalu jarang untuk
terambil secara acak.
"""

import argparse
import shutil
from functools import reduce
from operator import or_
from pathlib import Path

from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

import steam_pipeline as sp

BUCKETS = 1_000_000


def make_sample(spark, source: Path, target: Path, fraction: float) -> None:
    # Semua kolom dibaca sebagai teks supaya nilainya ditulis ulang tanpa berubah.
    text_schema = StructType(
        [StructField(field.name, StringType(), True) for field in sp.REVIEW_SCHEMA]
    )
    raw_df = sp.read_reviews_csv(spark, source, text_schema)
    names = ["_index", *[c.replace(".", "_") for c in raw_df.columns[1:]]]
    df = raw_df.toDF(*names)

    # Aturan kualitas membutuhkan angka, jadi dihitung dari salinan bertipe long.
    numeric = (*sp.COUNT_COLUMNS, "timestamp_created", "timestamp_updated")
    typed = df.select(
        F.struct(*names).alias("row"),
        F.col("review_id").try_cast("long").alias("review_id"),
        *[F.col(column).try_cast("long").alias(column) for column in numeric],
    )
    rare = reduce(
        or_,
        [sp.is_invalid_count(column) for column in sp.COUNT_COLUMNS],
        sp.is_updated_before_created(),
    )
    sampled = F.pmod(F.xxhash64("review_id"), F.lit(BUCKETS)) < int(fraction * BUCKETS)

    target.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = target.with_name(target.name + ".tmp")
    (
        typed.filter(sampled | rare)
        .select("row.*")
        .toDF(*raw_df.columns)
        .coalesce(1)
        .write.mode("overwrite")
        .options(header="true", quote='"', escape='"', encoding="UTF-8")
        # Bawaannya true, dan akan menghapus isi review yang hanya whitespace.
        .options(ignoreLeadingWhiteSpace="false", ignoreTrailingWhiteSpace="false")
        .csv(str(temp_dir))
    )
    [part] = temp_dir.glob("part-*.csv")
    part.replace(target)
    shutil.rmtree(temp_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Buat sampel kecil dari CSV Steam.")
    parser.add_argument("--source", type=Path, default=sp.PROJECT_DIR / "steam_reviews.csv")
    parser.add_argument(
        "--target",
        type=Path,
        default=sp.PROJECT_DIR / "sample" / "steam_reviews_sample.csv",
    )
    parser.add_argument("--fraction", type=float, default=0.001)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"CSV tidak ditemukan: {args.source}")
    if args.source.resolve() == args.target.resolve():
        parser.error("--target tidak boleh sama dengan --source")

    spark = sp.create_spark("SteamReviews-Sample")
    try:
        make_sample(spark, args.source, args.target, args.fraction)
        rows = sp.read_reviews_csv(spark, args.target).count()
    finally:
        spark.stop()
    print(f"{args.target}: {rows:,} baris, {args.target.stat().st_size / 1024**2:,.1f} MB")


if __name__ == "__main__":
    main()
