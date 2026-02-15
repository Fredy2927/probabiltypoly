---
name: polymarket-clob-docs
description: Polymarket CLOB documentation reference and implementation guide for authentication, client initialization, public methods, and orderbook/pricing REST endpoints. Use when answering Polymarket CLOB API questions, generating Python/TypeScript examples, debugging CLOB auth/order issues, or mapping product requirements to CLOB methods/endpoints.
---

# Polymarket CLOB Docs

## Use This Skill

1. Read `references/index-and-system.md` first for system model, fee model, and doc index behavior.
2. Read only the reference file needed for the user task:
- `references/quickstart.md` for first trade flow and setup examples.
- `references/authentication.md` for L1/L2 auth, headers, signature types, funder behavior.
- `references/methods-overview.md` for method-category routing and client initialization by use case.
- `references/public-methods.md` for unauthenticated read methods and response shapes.
- `references/openapi-orderbook-pricing.md` for endpoint-level request/response contracts.
3. Prefer concise, runnable snippets over long prose.
4. Flag ambiguities explicitly (for example: signature type, funder address, missing API creds).

## Output Rules

- Preserve Polymarket naming as documented: `token_id`, `condition_id`, `apiKey`, `passphrase`, `POLY_*` headers.
- State auth level required by each suggested method/endpoint (`Public`, `L1`, `L2`).
- For troubleshooting, provide likely root cause and the minimal fix steps.
- If user asks for direct REST usage, include required headers and required query/body fields.
