# Methods Overview

## Method Groups

- Public methods: no signer or creds needed.
- L1 methods: signer/private key needed.
- L2 methods: API creds needed (and signer for order creation).
- Builder methods: builder credentials for builders program methods.

## Initialization by Use Case

### Read market data only

- Initialize client with host + chain ID.
- Available: public market/orderbook/pricing methods.

### Generate API credentials

- Initialize with signer/private key.
- Use L1 methods:
- `createApiKey` / `create_api_key`
- `deriveApiKey` / `derive_api_key`
- `createOrDeriveApiKey` / `create_or_derive_api_key`

### Create and post orders

- Initialize with signer + user API creds + signature type + funder.
- Use order create/post and L2 account methods.

### Builder operations

- Add builder signing credentials/config in client setup.
- Use builder-specific methods such as builder trades retrieval.

## Resource links from docs

- TS client: `https://github.com/Polymarket/clob-client`
- Python client: `https://github.com/Polymarket/py-clob-client`
- Rust client: `https://github.com/Polymarket/rs-clob-client`
