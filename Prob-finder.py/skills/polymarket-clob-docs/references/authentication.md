# Authentication

CLOB uses two levels:
- `L1` private-key/EIP-712 authentication
- `L2` API credentials (`apiKey`, `secret`, `passphrase`) with HMAC-SHA256 signatures

Public endpoints/methods do not require auth.

## L1 Authentication

Purpose:
- Create API credentials
- Derive existing API credentials
- Sign/create orders locally

Required REST headers for L1:
- `POLY_ADDRESS`
- `POLY_SIGNATURE`
- `POLY_TIMESTAMP`
- `POLY_NONCE`

EIP-712 domain values shown in docs:
- `name: ClobAuthDomain`
- `version: 1`
- `chainId: 137`

Message field used in signed payload:
- `"This message attests that I control the given wallet"`

Credential endpoints:
- `POST /auth/api-key` create credentials
- `GET /auth/derive-api-key` derive credentials

Credential response fields:
- `apiKey`
- `secret`
- `passphrase`

## L2 Authentication

Purpose:
- Post signed orders
- Get/cancel open orders
- Get trades
- Check user balances/allowances

Required REST headers for L2:
- `POLY_ADDRESS`
- `POLY_SIGNATURE` (HMAC-SHA256)
- `POLY_TIMESTAMP`
- `POLY_API_KEY`
- `POLY_PASSPHRASE`

Important:
- Even with L2 headers, order-creation methods still require user signature of order payload.

## Signature Type and Funder

- `0` EOA
- `1` POLY_PROXY (Magic Link specific)
- `2` GNOSIS_SAFE

`funder` should be the wallet/proxy address holding funds.

## Troubleshooting

- `INVALID_SIGNATURE`: private key mismatch/format issue.
- `NONCE_ALREADY_USED`: derive with same nonce or create with new nonce.
- Invalid funder: incorrect profile/proxy address.
- Lost credentials with nonce: use derive.
- Lost credentials and nonce: create new credentials.
