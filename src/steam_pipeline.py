"""Schema, aturan pembersihan, dan pembentukan tabel untuk data Steam Reviews.

Semua tahap pipeline (notebook, pembuat sampel, dan tes) memakai modul ini,
supaya aturannya hanya ditulis di satu tempat.
"""

import os
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession, functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Kolom pertama CSV adalah indeks tanpa nama. Kolom jumlah dibaca sebagai long
# karena sebagian nilainya melebihi integer dan akan menjadi null tanpa peringatan.
REVIEW_SCHEMA = StructType([
    StructField("", LongType(), True),
    StructField("app_id", IntegerType(), True),
    StructField("app_name", StringType(), True),
    StructField("review_id", LongType(), True),
    StructField("language", StringType(), True),
    StructField("review", StringType(), True),
    StructField("timestamp_created", LongType(), True),
    StructField("timestamp_updated", LongType(), True),
    StructField("recommended", BooleanType(), True),
    StructField("votes_helpful", LongType(), True),
    StructField("votes_funny", LongType(), True),
    StructField("weighted_vote_score", DoubleType(), True),
    StructField("comment_count", IntegerType(), True),
    StructField("steam_purchase", BooleanType(), True),
    StructField("received_for_free", BooleanType(), True),
    StructField("written_during_early_access", BooleanType(), True),
    StructField("author.steamid", LongType(), True),
    StructField("author.num_games_owned", LongType(), True),
    StructField("author.num_reviews", LongType(), True),
    StructField("author.playtime_forever", DoubleType(), True),
    StructField("author.playtime_last_two_weeks", DoubleType(), True),
    StructField("author.playtime_at_review", DoubleType(), True),
    StructField("author.last_played", DoubleType(), True),
])

# multiLine diperlukan karena review bisa berisi baris baru.
CSV_OPTIONS = {
    "header": "true",
    "enforceSchema": "false",
    "encoding": "UTF-8",
    "multiLine": "true",
    "quote": '"',
    "escape": '"',
    "mode": "PERMISSIVE",
}

INT_MAX = 2_147_483_647
TEXT_COLUMNS = ("app_name", "language", "review")
COUNT_COLUMNS = (
    "votes_helpful",
    "votes_funny",
    "author_num_games_owned",
    "author_num_reviews",
)


def create_spark(app_name: str, config: dict[str, str] | None = None) -> SparkSession:
    """Buat session Spark lokal. `config` menimpa pengaturan bawaan."""
    # Tanpa ini, startup bisa tertahan sekitar 2 menit menunggu reverse DNS.
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    settings = {
        "spark.driver.memory": os.environ.get("STEAM_DRIVER_MEMORY", "8g"),
        # /tmp di sebagian Linux memakai RAM.
        "spark.local.dir": str(PROJECT_DIR / ".spark-tmp"),
        "spark.sql.shuffle.partitions": "64",
        # Batch cache kecil supaya task memakai memori lebih sedikit.
        "spark.sql.inMemoryColumnarStorage.batchSize": "2000",
        "spark.ui.showConsoleProgress": "false",
        "spark.sql.session.timeZone": "UTC",
        "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS",
        **(config or {}),
    }
    builder = SparkSession.builder.appName(app_name).master("local[*]")
    for key, value in settings.items():
        builder = builder.config(key, value)
    return builder.getOrCreate()


def read_reviews_csv(
    spark: SparkSession, path: str | Path, schema: StructType = REVIEW_SCHEMA
) -> DataFrame:
    """Baca CSV mentah apa adanya, termasuk kolom indeks tanpa nama."""
    return spark.read.schema(schema).options(**CSV_OPTIONS).csv(str(path))


def normalize_columns(raw_df: DataFrame) -> DataFrame:
    """Buang kolom indeks dan ganti titik pada nama kolom dengan garis bawah."""
    df = raw_df.drop("")
    return df.toDF(*[column.replace(".", "_") for column in df.columns])


# Aturan kualitas. Semuanya memakai nama kolom hasil normalize_columns, dengan
# timestamp yang masih berupa epoch detik. Hasilnya selalu true atau false.

def is_blank(column: str) -> Column:
    """Teks terisi tetapi hanya berisi whitespace, termasuk whitespace Unicode."""
    return F.coalesce(~F.col(column).rlike(r"(?U)\S"), F.lit(False))


def is_invalid_count(column: str) -> Column:
    """Jumlah terisi tetapi negatif atau melebihi integer 32-bit."""
    return F.coalesce(~F.col(column).between(0, INT_MAX), F.lit(False))


def is_updated_before_created() -> Column:
    return F.coalesce(
        F.col("timestamp_updated") < F.col("timestamp_created"), F.lit(False)
    )


def is_playtime_inconsistent() -> Column:
    return F.coalesce(
        F.col("author_playtime_at_review") > F.col("author_playtime_forever"),
        F.lit(False),
    )


def clean_reviews(df: DataFrame) -> DataFrame:
    """Deduplikasi dan bersihkan hasil normalize_columns."""
    last_played = F.col("author_last_played").cast("long")
    return (
        df.dropDuplicates(["review_id"])
        .withColumns({
            **{
                column: F.when(~is_blank(column), F.col(column))
                for column in TEXT_COLUMNS
            },
            **{
                column: F.when(~is_invalid_count(column), F.col(column)).cast("int")
                for column in COUNT_COLUMNS
            },
            "playtime_inconsistent": is_playtime_inconsistent(),
            "timestamp_updated": F.timestamp_seconds(
                F.when(~is_updated_before_created(), F.col("timestamp_updated"))
            ),
            "timestamp_created": F.timestamp_seconds("timestamp_created"),
            "author_last_played": F.timestamp_seconds(
                F.when(last_played > 0, last_played)
            ),
        })
        .withColumn("year", F.year("timestamp_created"))
    )


def build_fact_reviews(clean_df: DataFrame) -> DataFrame:
    """Satu baris per review, tanpa kolom yang dipindah ke tabel dimensi."""
    return clean_df.drop("app_name", "author_num_games_owned", "author_num_reviews")


def build_dim_game(clean_df: DataFrame) -> DataFrame:
    """Satu baris per game."""
    return clean_df.groupBy("app_id").agg(F.min("app_name").alias("app_name"))


def build_dim_author(clean_df: DataFrame) -> DataFrame:
    """Satu baris per pemain, dengan nilai dari review terbarunya.

    Jika waktunya sama, dipilih review_id terbesar supaya hasilnya selalu sama.
    """
    latest = F.max(
        F.struct(
            "timestamp_created",
            "review_id",
            "author_num_games_owned",
            "author_num_reviews",
        )
    ).alias("latest")
    return (
        clean_df.groupBy("author_steamid")
        .agg(latest)
        .select(
            "author_steamid",
            F.col("latest.author_num_games_owned").alias("num_games_owned"),
            F.col("latest.author_num_reviews").alias("num_reviews"),
        )
    )
