"""Benchmark console summary must use actual category counts, not fixed 20/20/10."""

from benchmark.run_benchmark import format_summary_line, summarize


def _results(real: int, hoax: int, satire: int) -> list[dict]:
    rows = []
    for category, count in (("real", real), ("hoax", hoax), ("satire", satire)):
        for index in range(count):
            rows.append(
                {
                    "category": category,
                    "hits": {
                        stage: index == 0
                        for stage in ("web", "transformer", "legacy", "pipeline")
                    },
                }
            )
    return rows


def test_summary_line_uses_actual_totals():
    row = summarize(_results(real=3, hoax=2, satire=1))["web"]

    line = format_summary_line("web", row)

    assert "real 1/3" in line
    assert "hoax 1/2" in line
    assert "satire 1/1" in line
    assert "overall 3/6" in line
    assert "/20" not in line
    assert "/10" not in line


def test_summary_line_with_empty_categories():
    row = summarize(_results(real=0, hoax=0, satire=2))["pipeline"]

    line = format_summary_line("pipeline", row)

    assert "real 0/0" in line
    assert "hoax 0/0" in line
    assert "satire 1/2" in line
