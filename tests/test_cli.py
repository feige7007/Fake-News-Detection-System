from __future__ import annotations

import json

import pytest
from helpers import FakeModel

from fnd import __main__ as cli
from fnd.config import Settings
from fnd.detector import Detector

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)


def _fake_detector(monkeypatch):
    def build(settings: Settings) -> Detector:
        return Detector(
            settings,
            transformer=FakeModel("Fake", 91.5),
            legacy=FakeModel("Real", 60.0),
            web_checker=None,
        )

    monkeypatch.setattr(cli, "build_detector", build)


def test_cli_check_prints_text_and_json(monkeypatch, capsys):
    _fake_detector(monkeypatch)
    assert cli.main(["check", ARTICLE]) == 0
    output = capsys.readouterr().out
    assert "Label:      Fake" in output
    assert "Confidence: 91.5" in output
    assert "separate signal" in output

    assert cli.main(["check", ARTICLE, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == "Fake"
    assert payload["confidence"] == 91.5
    assert payload["trail"]


def test_cli_check_offline_rejects_url_without_network(monkeypatch, capsys):
    def boom(_url, _settings):
        raise AssertionError("scrape_url must not be called in offline mode")

    monkeypatch.setattr(cli, "_scrape", boom)

    assert cli.main(["check", "--offline", "--url", "https://example.com/story"]) == 2
    assert "offline" in capsys.readouterr().err.lower()


def test_cli_check_rejects_short_text_and_missing_input(monkeypatch, capsys):
    assert cli.main(["check", "short"]) == 2
    assert "few sentences" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["check"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["check", ARTICLE, "--url", "https://example.com"])
    assert excinfo.value.code == 2


def test_cli_check_url_uses_scraper(monkeypatch, capsys):
    _fake_detector(monkeypatch)

    class FakeArticle:
        full_text = ARTICLE

    monkeypatch.setattr(cli, "_scrape", lambda _url, _settings: FakeArticle.full_text)
    assert cli.main(["check", "--url", "https://example.com/news", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == "Fake"


def test_cli_url_failure_returns_input_error(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_scrape", lambda _url, _settings: "")
    assert cli.main(["check", "--url", "https://example.com/missing"]) == 2
    assert "Could not read that URL" in capsys.readouterr().err


def test_cli_media_reports_hashes(tmp_path, capsys):
    image = tmp_path / "sample.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake-image-body")
    assert cli.main(["media", str(image), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["media_type"] == "image"
    assert len(payload["sha256"]) == 64
    assert payload["filename"] == "sample.png"

    assert cli.main(["media", str(image)]) == 0
    output = capsys.readouterr().out
    assert "SHA-256:" in output
    assert "Label:" in output


def test_cli_media_missing_file_returns_error(tmp_path, capsys):
    assert cli.main(["media", str(tmp_path / "missing.jpg")]) == 2
    assert "File not found" in capsys.readouterr().err


def test_cli_version(capsys):
    assert cli.main(["version"]) == 0
    assert capsys.readouterr().out.startswith("fnd ")


def test_cli_serve_starts_the_app(monkeypatch, capsys):
    import fnd.app as app_module

    calls = []

    class FakeApp:
        def run(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(app_module, "create_app", lambda _settings: FakeApp())
    assert cli.main(["serve", "--host", "127.0.0.2", "--port", "5999"]) == 0
    output = capsys.readouterr().out
    assert "http://127.0.0.2:5999" in output
    assert calls == [{"host": "127.0.0.2", "port": 5999, "debug": False}]
