# Quickstart

## Install

- TypeScript: `npm install @polymarket/clob-client ethers`
- Python: `pip install py-clob-client`
- Rust: `cargo add polymarket-client-sdk`

## Setup Flow

1. Use host `https://clob.polymarket.com` and chain ID `137` (Polygon mainnet).
2. Initialize temporary client with signer/private key.
3. Call `createOrDeriveApiKey()` (`create_or_derive_api_key()` in Python).
4. Choose `signatureType`:
- `0` EOA
- `1` Custom proxy (Magic Link specific)
- `2` Gnosis Safe
5. Initialize trading client with creds + signature type (+ funder where needed).

## First Order

- Use `createAndPostOrder` / `create_and_post_order` with:
- `tokenID`/`token_id`
- `price`
- `size`
- `side` (`BUY`/`SELL`)

## Check Orders/Trades

- `getOpenOrders()` / `get_open_orders()`
- `getTrades()` / `get_trades()`

## Common Errors

- `L2_AUTH_NOT_AVAILABLE`: API credentials were not created/derived.
- Insufficient balance: need USDC (buy) or outcome tokens (sell) in funder.
- Insufficient allowance: exchange approval missing.
- Wrong funder: use Polymarket profile/proxy wallet address.
