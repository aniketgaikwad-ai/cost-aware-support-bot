# Integrations and API

> Sample data for a fictional product (NovaDesk), written for this demo.

## Connecting Slack

Admins can connect Slack from Settings > Integrations > Slack. After
authorizing, choose a channel for new-ticket notifications. Disconnecting
Slack stops notifications immediately but does not delete any tickets.

## API keys

Generate API keys from Settings > Developers > API keys. Keys are shown once
at creation; store them in a secrets manager, never in source code. You can
revoke a key at any time, and revocation takes effect immediately.

## Webhooks

Webhooks send a POST request to your URL when tickets are created, updated,
or resolved. Each request is signed with your webhook secret using
HMAC-SHA256 in the X-NovaDesk-Signature header. Your endpoint should return
a 2xx status within 10 seconds; failed deliveries are retried with
exponential backoff for up to 24 hours.

## Troubleshooting webhook failures

If webhooks stop arriving, check Settings > Developers > Webhook deliveries
for the last error. Common causes are an expired TLS certificate, a firewall
blocking our requests, or signature verification failing after rotating the
secret. Compare the signature using the current secret and the raw request
body, not a re-serialized JSON object.
