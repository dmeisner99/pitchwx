"""Send alerts to a Discord- or Slack-compatible webhook.

The webhook URL comes from ALERT_WEBHOOK_URL. With dry_run=True (or no URL
configured) the message is printed instead of sent, so --dry-run never needs
secrets.
"""

from __future__ import annotations

import os
from typing import Any

import requests

USER_AGENT = "pitchwx/0.1 (+https://github.com/dmeisner99/pitchwx; LIDOM research)"


def webhook_payload(text: str, webhook_url: str | None = None) -> dict[str, Any]:
    """Discord uses {"content": ...}; Slack incoming webhooks use {"text": ...}."""
    if webhook_url and "hooks.slack.com" in webhook_url:
        return {"text": text}
    return {"content": text}


def send_message(
    text: str,
    webhook_url: str | None = None,
    dry_run: bool = False,
    timeout: int = 20,
) -> bool:
    """Post a text message; return True when sent, False when only printed."""
    url = webhook_url or os.environ.get("ALERT_WEBHOOK_URL")
    if dry_run or not url:
        print(text)
        return False
    payload = webhook_payload(text, url)
    resp = requests.post(
        url, json=payload, headers={"User-Agent": USER_AGENT}, timeout=timeout
    )
    resp.raise_for_status()
    return True
