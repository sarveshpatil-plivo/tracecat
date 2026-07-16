# Plivo tools — integration notes

Declarative Tracecat registry tools for [Plivo](https://www.plivo.com/) messaging and voice.
Both are thin `core.http_request` wrappers over the Plivo REST API, mirroring the existing
tool templates in this registry (e.g. `jira/create_issue.yml` for HTTP Basic auth, `abuseipdb/`
for the simplest shape). Templates under `templates/tools/**` are auto-discovered by the registry
loader (`tracecat/registry/repository.py::load_template_actions_from_path`, which walks the tree
for `.yml`/`.yaml`), so no registration step is needed.

## Tools
| Tool | Endpoint | Body |
|---|---|---|
| `send_message` | `POST https://api.plivo.com/v1/Account/{auth_id}/Message/` | `src`, `dst`, `text` |
| `make_call` | `POST https://api.plivo.com/v1/Account/{auth_id}/Call/` | `from`, `to`, `answer_url` |

## Auth
HTTP Basic: username = Auth ID, password = Auth Token. Both are configured through the `plivo`
secret (`PLIVO_AUTH_ID`, `PLIVO_AUTH_TOKEN`). The Auth ID also appears in the URL path.
Get credentials from the Plivo console at https://cx.plivo.com/?utm_source=github&utm_medium=oss&utm_campaign=tracecat

## Contract notes (grounded in the Plivo KB)
- Numbers are E.164 (with `+`). `send_message` reaches multiple recipients by joining `dst`
  numbers with `<` (not a comma or array). `src` must not appear in `dst`.
- `send_message` returns `202 Accepted` with `{message, message_uuid: [...], api_id}`. Success
  means the message is queued, not delivered — wire a delivery-report webhook if you need status.
- `make_call` returns `201 Created` with `{message, request_uuid, api_id}`. On answer, Plivo
  fetches `answer_url`, which must return Plivo answer XML (e.g. `<Response><Speak>...</Speak></Response>`).
- `type` defaults to `sms` server-side, so it is not sent in the body.
- `core.http_request` raises on any HTTP status >= 400; 2xx (200/201/202) is treated as success.

## Not covered here
MMS (`media_urls`/`media_ids`), WhatsApp, delivery/answer webhook signature validation
(`X-Plivo-Signature-V3`), and inbound message/call handling. These are separate concerns and
would be follow-up tools.
