import csv

import pytest

import steam_pipeline as sp

HEADER = [field.name for field in sp.REVIEW_SCHEMA]
DEFAULTS = {
    "": "0",
    "app_id": "10",
    "app_name": "Game A",
    "review_id": "1",
    "language": "english",
    "review": "bagus",
    "timestamp_created": "1577836800",  # 2020-01-01 00:00:00 UTC
    "timestamp_updated": "1577836800",
    "recommended": "True",
    "votes_helpful": "0",
    "votes_funny": "0",
    "weighted_vote_score": "0.5",
    "comment_count": "0",
    "steam_purchase": "True",
    "received_for_free": "False",
    "written_during_early_access": "False",
    "author.steamid": "100",
    "author.num_games_owned": "5",
    "author.num_reviews": "2",
    "author.playtime_forever": "20.0",
    "author.playtime_last_two_weeks": "0.0",
    "author.playtime_at_review": "10.0",
    "author.last_played": "1577836800.0",
}


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    session = sp.create_spark("SteamReviews-Tests", {
        "spark.driver.memory": "1g",
        "spark.local.dir": str(tmp_path_factory.mktemp("spark")),
        "spark.sql.shuffle.partitions": "2",
        "spark.ui.enabled": "false",
    })
    yield session
    session.stop()


@pytest.fixture
def write_csv(tmp_path):
    """Tulis CSV berformat sama dengan dataset. Tiap baris hanya menyebut nilai yang beda."""

    def write(*rows, header=HEADER):
        path = tmp_path / "reviews.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            for row in rows:
                assert not row.keys() - DEFAULTS.keys(), "nama kolom salah"
                writer.writerow([{**DEFAULTS, **row}[name] for name in HEADER])
        return path

    return write


@pytest.fixture
def clean(spark, write_csv):
    """Jalankan baris uji dari CSV sampai clean_reviews."""

    def run(*rows):
        raw_df = sp.read_reviews_csv(spark, write_csv(*rows))
        return sp.clean_reviews(sp.normalize_columns(raw_df))

    return run
