# OpenAPI Subset: Orderbook and Pricing Endpoints

Base server in provided OpenAPI snippets:
- `https://clob.polymarket.com/`

## GET /book

Query:
- `token_id` (required)

200 response:
- `OrderBookSummary`

Errors:
- 400 invalid token/payload
- 404 no orderbook for token
- 500 internal error

## POST /books

Body:
- array of `{ token_id, side? }`
- max items: 500

200 response:
- array of `OrderBookSummary`

Errors:
- 400 invalid payload or payload exceeds limit
- 500 internal error

## GET /price

Query:
- `token_id` (required)
- `side` (required, `BUY|SELL`)

200 response:
- `{ price: string }`

Errors:
- 400 invalid token/side
- 404 no orderbook for token
- 500 internal error

## GET /prices

Response:
- map `token_id -> { BUY?: string, SELL?: string }`

Errors:
- 400 bad request
- 500 internal error

## POST /prices

Body:
- array of `{ token_id, side }`
- max items: 500

200 response:
- map `token_id -> { BUY?: string, SELL?: string }`

Errors:
- 400 invalid payload / exceeds limit / invalid side
- 404 no orderbook for token
- 500 internal error

## GET /midpoint

Query:
- `token_id` (required)

200 response:
- `{ mid: string }`

Errors:
- 400 invalid token
- 404 no orderbook for token
- 500 internal error

## GET /prices-history

Query:
- `market` (required token id)
- `startTs` (optional)
- `endTs` (optional)
- `interval` (optional: `1m|1w|1d|6h|1h|max`)
- `fidelity` (optional)

Notes:
- `interval` is mutually exclusive with `startTs` and `endTs`.

200 response:
- `{ history: [{ t: number, p: number }] }`

Errors:
- 400 bad request
- 404 market not found
- 500 internal error

## POST /spreads

Body:
- array of `{ token_id, side? }`
- max items: 500

200 response:
- map `token_id -> spread string`

Errors:
- 400 invalid payload or exceeds limit
- 500 internal error
