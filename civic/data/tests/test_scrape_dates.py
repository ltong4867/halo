"""Checks that only a byline date is read as a page's publication date, and never a future one."""

import datetime as dt

from civic.data.scrape import find_published_date, parse_date


def test_prose_dates_are_not_publication_dates():
    html = (
        "<html><body><p>The list of qualified SGOs will be posted on December 31, 2026.</p>"
        "<p>HETS2026-4 Release - 12/4/2026</p><p>The order was issued on June 3, 2025 by the board.</p></body></html>"
    )
    assert find_published_date(html) == (None, None)


def test_a_byline_date_is_read():
    html = "<html><body><h1>Rental aid</h1><div><span>Published: March 4, 2025</span></div><p>Body.</p></body></html>"
    assert find_published_date(html) == ("2025-03-04", "visible")


def test_future_dates_are_rejected():
    tomorrow = dt.datetime.now(dt.UTC).date() + dt.timedelta(days=1)
    assert parse_date(tomorrow.isoformat()) is None
    assert parse_date("2025-03-04") == "2025-03-04"
