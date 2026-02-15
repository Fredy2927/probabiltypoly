# Public Methods

These methods are available without signer or user credentials.

## Service and Markets

- `getOk()` health check
- `getMarket(conditionId)`
- `getMarkets()`
- `getSimplifiedMarkets()`
- `getSamplingMarkets()`
- `getSamplingSimplifiedMarkets()`

## Order Books and Prices

- `calculateMarketPrice(tokenID, side, amount, orderType?)`
- `getOrderBook(tokenID)`
- `getOrderBooks(params[])`
- `getPrice(tokenID, side)`
- `getPrices(params[])`
- `getMidpoint(tokenID)`
- `getMidpoints(params[])`
- `getSpread(tokenID)`
- `getSpreads(params[])`
- `getPricesHistory({ market, startTs?, endTs?, fidelity?, interval })`

Supported `interval` values from docs:
- `max`, `1w`, `1d`, `6h`, `1h`

## Trades and Market Params

- `getLastTradePrice(tokenID)`
- `getLastTradesPrices(params[])`
- `getMarketTradesEvents(conditionID)`
- `getFeeRateBps(tokenID)`
- `getTickSize(tokenID)` where tick size can be `0.1`, `0.01`, `0.001`, `0.0001`
- `getNegRisk(tokenID)`
- `getServerTime()`

## Common Shapes

`OrderBookSummary` includes:
- `market`, `asset_id`, `timestamp`, `hash`
- `bids[]`, `asks[]` each with `price`, `size`
- `min_order_size`, `tick_size`, `neg_risk`

`Market` includes:
- status fields (`active`, `archived`, `closed`, `accepting_orders`)
- metadata (`question`, `description`, `market_slug`, `tags`)
- market params (`minimum_order_size`, `minimum_tick_size`, fees, `neg_risk`)
- token list (`outcome`, `price`, `token_id`, `winner`)
