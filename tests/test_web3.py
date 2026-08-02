"""Tests for messageinfra.web3 — deterministic web3 categorization."""

from __future__ import annotations

from messageinfra.web3 import (
    CATEGORY_CHAIN,
    CATEGORY_TECH,
    CATEGORY_VULN,
    CATEGORY_WALLET,
    build_web3_overview,
    categorize_web3_item,
    is_web3_item,
)


def _item(
    title: str = "",
    summary: str = "",
    source: str = "rss:test",
    topics: list[str] | None = None,
    **kw,
) -> dict:
    base = {
        "id": "x1",
        "title": title,
        "url": "https://example.com/1",
        "source": source,
        "topics": topics or [],
        "summary": summary,
        "urgency": "medium",
        "credibility_score": 0.6,
        "processed_at": "2026-07-29T00:00:00+00:00",
    }
    base.update(kw)
    return base


class TestIsWeb3Item:
    def test_keyword_match(self):
        assert is_web3_item(_item(title="New Ethereum scaling proposal")) is True

    def test_chinese_keyword_match(self):
        assert is_web3_item(_item(title="某公链完成重大升级", summary="智能合约性能提升")) is True

    def test_source_match(self):
        assert is_web3_item(_item(title="Weekly roundup", source="SlowMist")) is True

    def test_reddit_web3_source(self):
        assert is_web3_item(_item(title="Daily discussion", source="reddit:r/ethereum/hot")) is True

    def test_non_web3(self):
        assert is_web3_item(_item(title="Quarterly earnings report", source="Reuters")) is False


class TestCategorizeWeb3Item:
    def test_vulnerability(self):
        item = _item(title="DeFi protocol exploited for $2M", source="Decrypt")
        assert categorize_web3_item(item) == CATEGORY_VULN

    def test_phishing_is_vuln(self):
        item = _item(title="Wallet users targeted by phishing campaign")
        assert categorize_web3_item(item) == CATEGORY_VULN

    def test_wallet(self):
        item = _item(title="MetaMask adds hardware wallet support")
        assert categorize_web3_item(item) == CATEGORY_WALLET

    def test_vuln_beats_wallet(self):
        """A hack involving a wallet is first and foremost a vulnerability."""
        item = _item(title="Wallet private keys stolen in breach")
        assert categorize_web3_item(item) == CATEGORY_VULN

    def test_chain(self):
        item = _item(title="Ethereum mainnet upgrade activates")
        assert categorize_web3_item(item) == CATEGORY_CHAIN

    def test_tech_fallback(self):
        item = _item(title="New DeFi yield strategy explained")
        assert categorize_web3_item(item) == CATEGORY_TECH

    def test_source_fallback_vuln(self):
        item = _item(title="Weekly report", source="SlowMist")
        assert categorize_web3_item(item) == CATEGORY_VULN

    def test_source_fallback_chain(self):
        item = _item(title="Dev update", source="Ethereum Blog")
        assert categorize_web3_item(item) == CATEGORY_CHAIN

    def test_non_web3_returns_none(self):
        item = _item(title="Quarterly earnings report", source="Reuters")
        assert categorize_web3_item(item) is None


class TestBuildWeb3Overview:
    def test_groups_and_counts(self):
        items = [
            _item(id="1", title="DeFi protocol exploited", source="Decrypt"),
            _item(id="2", title="Ethereum mainnet upgrade activates", source="Ethereum Blog"),
            _item(id="3", title="MetaMask adds hardware wallet support"),
            _item(id="4", title="New DeFi yield strategy explained"),
            _item(id="5", title="Quarterly earnings report", source="Reuters"),
        ]
        overview = build_web3_overview(items)

        assert overview["total"] == 4
        assert overview["counts"] == {"vuln": 1, "chain": 1, "wallet": 1, "tech": 1}
        assert [i["id"] for i in overview["categories"]["vuln"]] == ["1"]
        assert [i["id"] for i in overview["categories"]["chain"]] == ["2"]

    def test_chain_and_wallet_marked_detail(self):
        items = [
            _item(id="1", title="Ethereum mainnet upgrade activates"),
            _item(id="2", title="MetaMask adds hardware wallet support"),
            _item(id="3", title="DeFi protocol exploited"),
        ]
        overview = build_web3_overview(items)

        assert overview["categories"]["chain"][0]["detail"] is True
        assert overview["categories"]["wallet"][0]["detail"] is True
        assert overview["categories"]["vuln"][0]["detail"] is False

    def test_entry_fields(self):
        items = [_item(id="1", title="Ethereum mainnet upgrade activates", source="Ethereum Blog")]
        entry = build_web3_overview(items)["categories"]["chain"][0]

        assert entry["title"] == "Ethereum mainnet upgrade activates"
        assert entry["url"] == "https://example.com/1"
        assert entry["source"] == "Ethereum Blog"
        assert entry["category"] == "chain"
        assert "credibility_score" in entry
        assert "processed_at" in entry

    def test_empty_input(self):
        overview = build_web3_overview([])
        assert overview["total"] == 0
        assert overview["counts"] == {"vuln": 0, "chain": 0, "wallet": 0, "tech": 0}
