# Documentation Index and System Notes

## Documentation Index

Primary index URL: `https://docs.polymarket.com/llms.txt`

Use this index to discover current CLOB documentation pages before drilling into specific topics.

## CLOB Introduction

- Polymarket CLOB is hybrid-decentralized.
- Matching and ordering are managed off-chain by an operator.
- Settlement is non-custodial and executed on-chain via signed orders.
- Exchange contract supports atomic swaps between CTF ERC1155 outcome tokens and ERC20 collateral/token assets.
- Orders are EIP-712 signed structured data.
- Price improvement benefits the taker.

## API Scope

- Programmatic order management and market data access.
- REST and WebSocket endpoints.
- Supports order creation, posting, listing, cancellation, history, and market data retrieval.

## Security Notes

- Exchange contract audited by Chainsecurity.
- Operator is limited to matching/order operations and cannot execute unauthorized user trades.
- Users can cancel orders on-chain independently.

## Fees

Current schedule in provided source:
- Maker fee base rate: `0 bps`
- Taker fee base rate: `0 bps`

Fee formulas from docs:

- Selling base for quote:

`feeQuote = baseRate * min(price, 1 - price) * size`

- Buying base with quote:

`feeBase = baseRate * min(price, 1 - price) * (size / price)`

## Additional references

- Exchange source: `https://github.com/Polymarket/ctf-exchange/tree/main/src`
- Exchange docs: `https://github.com/Polymarket/ctf-exchange/blob/main/docs/Overview.md`
