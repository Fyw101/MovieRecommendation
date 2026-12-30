from __future__ import annotations

import pytest

from movierec.store import CUSTOM_ID_BASE, Store


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "t.db")


def test_custom_ids_never_collide_with_movielens(store):
    first = store.add_movie("My Movie", ["Drama", "Sci-Fi"], 2024, "space opera")
    second = store.add_movie("Another", ["Comedy"])
    assert first > CUSTOM_ID_BASE
    assert second == first + 1
    assert store.count_movies() == 2


def test_movie_roundtrip_keeps_genres_and_year(store):
    mid = store.add_movie("Cold Start", ["Animation", "Children"], 2021, "kids space", "tt123")
    movie = [m for m in store.list_movies() if m["movie_id"] == mid][0]
    assert movie["genres"] == ["Animation", "Children"]
    assert movie["year"] == 2021
    assert movie["tags"] == "kids space"
    assert movie["source"] == "user"


def test_empty_title_rejected(store):
    with pytest.raises(ValueError):
        store.add_movie("   ", ["Drama"])


def test_store_persists_across_connections(tmp_path):
    path = tmp_path / "t.db"
    first = Store(path)
    mid = first.add_movie("Persisted", ["Drama"])
    again = Store(path)
    assert again.count_movies() == 1
    assert again.list_movies()[0]["movie_id"] == mid


def test_delete_movie(store):
    mid = store.add_movie("Doomed", ["Horror"])
    assert store.delete_movie(mid) is True
    assert store.delete_movie(mid) is False
    assert store.count_movies() == 0


def test_visitor_and_ratings(store):
    vid = store.create_visitor(gender="f", age_bucket="25", education="bachelor",
                               favorite_genres=["Sci-Fi"], name="tester")
    store.rate(vid, 1, 5.0)
    store.rate(vid, 2, 3.0)
    store.rate(vid, 1, 4.5)  # 覆盖同一部，不应重复插入
    profile = store.get_visitor(vid)
    assert profile["gender"] == "F"  # 统一大写
    assert profile["age_bucket"] == "25"
    assert [r["movie_id"] for r in profile["ratings"]] == [1, 2]
    assert profile["ratings"][0]["rating"] == 4.5
    assert store.stats()["visitor_ratings"] == 2


def test_rating_bounds_and_unknown_visitor(store):
    vid = store.create_visitor(gender="M")
    with pytest.raises(ValueError):
        store.rate(vid, 1, 9.0)
    with pytest.raises(KeyError):
        store.rate(4242, 1, 4.0)


def test_delete_visitor_cascades_ratings(store):
    vid = store.create_visitor()
    store.rate(vid, 1, 5.0)
    assert store.delete_visitor(vid) is True
    assert store.get_visitor(vid) is None
    assert store.stats()["visitor_ratings"] == 0


def test_list_visitors_reports_counts(store):
    for _ in range(2):
        vid = store.create_visitor(gender="M", age_bucket="18")
        store.rate(vid, 1, 4.0)
    rows = store.list_visitors()
    assert len(rows) == 2
    assert {r["rated_count"] for r in rows} == {1}
    assert store.get_visitor(999) is None
