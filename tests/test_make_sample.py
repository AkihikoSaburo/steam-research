import steam_pipeline as sp
from make_sample import make_sample


def test_sample_keeps_values_and_rare_rows(spark, write_csv, tmp_path):
    source = write_csv(
        {"review": ' a "b",\nc '},
        {"review_id": "2", "review": "\n\t "},
        {"review_id": "3", "votes_funny": str(sp.INT_MAX + 1)},
        {"review_id": "4", "timestamp_updated": "1"},
        {"review_id": "5", "review": ""},
    )
    original = sorted(sp.read_reviews_csv(spark, source).collect(), key=lambda r: r["review_id"])
    target = tmp_path / "out" / "sample.csv"

    make_sample(spark, source, target, fraction=1.0)
    copy = sorted(sp.read_reviews_csv(spark, target).collect(), key=lambda r: r["review_id"])
    assert copy == original

    # Tanpa pengambilan acak, hanya baris bermasalah yang tersisa.
    make_sample(spark, source, target, fraction=0.0)
    ids = {row["review_id"] for row in sp.read_reviews_csv(spark, target).collect()}
    assert ids == {3, 4}
    assert [path.name for path in target.parent.iterdir()] == ["sample.csv"]
