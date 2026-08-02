"""Deterministic Web3 categorization for stored items.

Groups web3-related items into learning categories so the /web3 page can
present them differently: public-chain and wallet items get the detailed
treatment (prominent source + link + summary), vulnerabilities are flagged,
and everything else lands in the tech/learning bucket.

Pure functions over the plain dicts returned by ``Storage.items_in_window``
(no DB or LLM access), so the logic is fully unit-testable.
"""

from __future__ import annotations

from typing import Any

# Category keys (stable — used by the API payload and the web3 page)
CATEGORY_VULN = "vuln"
CATEGORY_CHAIN = "chain"
CATEGORY_WALLET = "wallet"
CATEGORY_TECH = "tech"

CATEGORIES = (CATEGORY_VULN, CATEGORY_CHAIN, CATEGORY_WALLET, CATEGORY_TECH)

# Categories rendered with full detail (source badge, link, summary, scores)
DETAIL_CATEGORIES = (CATEGORY_CHAIN, CATEGORY_WALLET)

# Broad web3 detection — matched against title + topics + summary.
WEB3_KEYWORDS: tuple[str, ...] = (
    "web3", "blockchain", "区块链",
    "ethereum", "以太坊", "ether",
    "solana", "bitcoin", "比特币", "btc",
    "avalanche", "polygon", "arbitrum", "optimism", "base chain",
    "smart contract", "智能合约", "solidity",
    "defi", "dex", "nft", "dao",
    "layer2", "layer 2", "l2", "rollup", "evm", "zk", "零知识",
    "代币", "tokenomics", "tokenized", "stablecoin", "稳定币",
    "crypto", "加密货币", "链上", "onchain", "on-chain",
    "wallet", "钱包", "dapp", "airdrop", "空投",
)

# Known web3 source names (fetched via the web3 topic) — items from these
# sources count as web3 even when keywords miss.
WEB3_SOURCES: tuple[str, ...] = (
    "decrypt", "cointelegraph", "coindesk",
    "ethereum blog", "vitalik", "bitcoin optech",
    "solana", "avalanche", "slowmist", "trail of bits", "coinmonks",
    "r/ethereum", "r/ethdev", "r/cryptotechnology", "r/cryptocurrency",
    "github:topic:web3",
)

_VULN_KEYWORDS: tuple[str, ...] = (
    "exploit", "hack", "hacked", "漏洞", "vulnerability", "vulnerable",
    "reentrancy", "重入", "flash loan", "闪电贷",
    "phishing", "钓鱼", "rug pull", "rugpull",
    "被盗", "stolen", "breach", "attack", "攻击",
    "private key", "私钥", "助记词", "seed phrase",
    "scam", "诈骗", "drainer", "恶意授权", "approval",
)

_CHAIN_KEYWORDS: tuple[str, ...] = (
    "ethereum", "以太坊", "solana", "bitcoin", "比特币",
    "avalanche", "polygon", "arbitrum", "optimism", "base",
    "layer2", "layer 2", "rollup", "mainnet", "testnet", "主网",
    "hard fork", "分叉", "eip", "consensus", "共识",
    "升级", "upgrade", "validator", "验证者", "staking", "质押",
    "公链", "gas", "blob", "danksharding",
)

_WALLET_KEYWORDS: tuple[str, ...] = (
    "wallet", "钱包", "metamask", "ledger", "trezor", "phantom", "rabby",
    "助记词", "seed phrase", "keystore", "私钥", "private key",
    "eip-4337", "account abstraction", "账户抽象",
    "multisig", "多签", "mpc", "social recovery", "社交恢复",
    "passkey", "硬件钱包", "hardware wallet", "custody", "托管",
)


def _haystack(item: dict[str, Any]) -> str:
    """Lowercased text used for keyword matching."""
    parts = [str(item.get("title") or ""), str(item.get("summary") or "")]
    topics = item.get("topics") or []
    if isinstance(topics, (list, tuple)):
        parts.extend(str(t) for t in topics)
    return " ".join(parts).lower()


def _source_name(item: dict[str, Any]) -> str:
    return str(item.get("source") or "").lower()


def is_web3_item(item: dict[str, Any]) -> bool:
    """Whether a stored item counts as web3-related."""
    source = _source_name(item)
    if any(s in source for s in WEB3_SOURCES):
        return True
    text = _haystack(item)
    return any(kw in text for kw in WEB3_KEYWORDS)


def categorize_web3_item(item: dict[str, Any]) -> str | None:
    """Return the web3 category for an item, or None if it is not web3.

    Priority: vuln > wallet > chain > tech — a hack involving a wallet is
    first and foremost a vulnerability.
    """
    if not is_web3_item(item):
        return None
    text = _haystack(item)
    source = _source_name(item)
    if any(kw in text for kw in _VULN_KEYWORDS):
        return CATEGORY_VULN
    if any(kw in text for kw in _WALLET_KEYWORDS):
        return CATEGORY_WALLET
    if any(kw in text for kw in _CHAIN_KEYWORDS):
        return CATEGORY_CHAIN
    # Source-based fallback: security-research sources default to vuln,
    # chain blogs default to chain.
    if any(s in source for s in ("slowmist", "trail of bits")):
        return CATEGORY_VULN
    if any(s in source for s in ("ethereum blog", "vitalik", "bitcoin optech", "solana", "avalanche")):
        return CATEGORY_CHAIN
    return CATEGORY_TECH


def build_web3_overview(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Group stored items into web3 categories for the /web3 page.

    Each entry keeps the fields the page needs (id/title/url/source/summary/
    urgency/credibility/processed_at) plus ``category`` and a ``detail`` flag
    that is True for chain/wallet items (rendered with full source + summary).
    """
    categories: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for item in items:
        category = categorize_web3_item(item)
        if category is None:
            continue
        entry = {
            "id": item.get("id"),
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "source": item.get("source", ""),
            "summary": item.get("summary", ""),
            "urgency": item.get("urgency", "low"),
            "credibility_score": item.get("credibility_score", 0.5),
            "topics": item.get("topics", []),
            "processed_at": item.get("processed_at", ""),
            "category": category,
            "detail": category in DETAIL_CATEGORIES,
        }
        categories[category].append(entry)

    return {
        "total": sum(len(v) for v in categories.values()),
        "categories": categories,
        "counts": {c: len(v) for c, v in categories.items()},
    }
