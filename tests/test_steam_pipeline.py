import pytest
from pyspark.sql import functions as F

import steam_pipeline as sp

OVERFLOW = str(sp.INT_MAX + 1)


def by_id(df):
    return {row["review_id"]: row for row in df.collect()}


def test_csv_keeps_newlines_quotes_and_commas(spark, write_csv):
    text = 'baris satu\nbaris "dua", selesai\n\nakhir'
    path = write_csv({"review": text}, {"review_id": "2"})
    rows = by_id(sp.read_reviews_csv(spark, path))
    assert rows.keys() == {1, 2}
    assert rows[1]["review"] == text


def test_csv_with_wrong_header_is_rejected(spark, write_csv):
    header = [field.name for field in sp.REVIEW_SCHEMA]
    header[1], header[3] = header[3], header[1]
    with pytest.raises(Exception, match="(?i)header"):
        sp.read_reviews_csv(spark, write_csv({}, header=header)).collect()


def test_normalize_columns(spark, write_csv):
    columns = sp.normalize_columns(sp.read_reviews_csv(spark, write_csv({}))).columns
    assert len(columns) == 22
    assert "author_steamid" in columns
    assert not [column for column in columns if column == "" or "." in column]


def test_duplicates_are_removed(clean):
    df = clean({"": "0"}, {"": "1"}, {"review_id": "2"})
    assert sorted(row["review_id"] for row in df.collect()) == [1, 2]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", None),
        ("   ", None),
        ("\n\t \r\n", None),
        ("\u3000\u00a0", None),
        (" ok \n", " ok \n"),
        ("好", "好"),
        ("👍", "👍"),
    ],
)
def test_blank_text_becomes_null(clean, text, expected):
    assert clean({"review": text}).first()["review"] == expected


@pytest.mark.parametrize("column", sp.COUNT_COLUMNS)
def test_invalid_counts_become_null(clean, column):
    source = column.replace("author_", "author.")
    values = ["0", str(sp.INT_MAX), OVERFLOW, "-1", ""]
    df = clean(*[{"review_id": str(i), source: v} for i, v in enumerate(values)])
    rows = by_id(df)
    assert [rows[i][column] for i in range(5)] == [0, sp.INT_MAX, None, None, None]
    assert dict(df.dtypes)[column] == "int"


def test_timestamps(clean):
    df = clean(
        {"timestamp_created": "1577836799", "timestamp_updated": "1577836800"},
        {"review_id": "2", "timestamp_updated": "1577836799"},
        {"review_id": "3", "author.last_played": "0.0"},
    ).select(
        "review_id",
        "year",
        F.date_format("timestamp_created", "yyyy-MM-dd HH:mm:ss").alias("created"),
        F.unix_timestamp("timestamp_updated").alias("updated"),
        F.unix_timestamp("author_last_played").alias("last_played"),
    )
    rows = by_id(df)
    # Satu detik sebelum 2020 (UTC) harus tetap masuk partisi 2019.
    assert (rows[1]["year"], rows[1]["created"]) == (2019, "2019-12-31 23:59:59")
    assert rows[1]["updated"] == 1577836800
    assert (rows[2]["year"], rows[2]["updated"]) == (2020, None)
    assert rows[2]["last_played"] == 1577836800
    assert rows[3]["last_played"] is None


def test_inconsistent_playtime_is_flagged_not_changed(clean):
    rows = by_id(clean(
        {"author.playtime_at_review": "21.0"},
        {"review_id": "2", "author.playtime_at_review": "20.0"},
        {"review_id": "3", "author.playtime_at_review": ""},
    ))
    assert [rows[i]["playtime_inconsistent"] for i in (1, 2, 3)] == [True, False, False]
    assert rows[1]["author_playtime_at_review"] == 21.0


def test_quality_rules_never_return_null(spark, write_csv):
    empty = {
        name: ""
        for name in ("review", "votes_funny", "timestamp_updated", "author.playtime_at_review")
    }
    df = sp.normalize_columns(sp.read_reviews_csv(spark, write_csv(empty)))
    row = df.select(
        sp.is_blank("review"),
        sp.is_invalid_count("votes_funny"),
        sp.is_updated_before_created(),
        sp.is_playtime_inconsistent(),
    ).first()
    assert list(row) == [False] * 4


def test_dim_author_uses_latest_review(clean):
    df = clean(
        {"review_id": "9", "timestamp_created": "1500000000", "author.num_reviews": "1"},
        {"review_id": "2", "author.num_reviews": "2"},
        # Waktu sama dengan review 2, jadi review_id terbesar yang dipakai.
        {"review_id": "3", "author.num_reviews": "3"},
        {"review_id": "4", "author.steamid": "200", "author.num_reviews": "7"},
    )
    rows = sp.build_dim_author(df).collect()
    assert {row["author_steamid"]: row["num_reviews"] for row in rows} == {100: 3, 200: 7}


def test_star_schema_join_keeps_every_review(clean):
    df = clean(
        {},
        {"review_id": "2", "app_id": "20", "app_name": "Game B"},
        {"review_id": "3", "author.steamid": "200"},
    )
    fact = sp.build_fact_reviews(df)
    games = sp.build_dim_game(df)
    authors = sp.build_dim_author(df)
    assert not {"app_name", "author_num_games_owned", "author_num_reviews"} & set(fact.columns)
    assert {tuple(row) for row in games.collect()} == {(10, "Game A"), (20, "Game B")}
    assert fact.join(games, "app_id").join(authors, "author_steamid").count() == 3
