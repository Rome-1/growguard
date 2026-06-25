"""
Qwen-Max multimodal API wrapper for cloud-side pathology analysis.

Calls dashscope.MultiModalConversation with the assembled prompt + image,
parses the structured JSON response, and retries on rate-limit errors with
exponential backoff.
"""

from __future__ import annotations

import time
from typing import Optional

import structlog
from pydantic import ValidationError

from reasoning import build_prompt, parse_response
from schema import CloudContext, RemediationPlan

logger = structlog.get_logger(__name__)

_MODEL_ID = "qwen-vl-max"
_MAX_RETRIES = 3
_BACKOFF_BASE = 2.0  # seconds — doubles each retry


class QwenCloudClient:
    """
    Thin wrapper around the DashScope MultiModalConversation API.

    Usage:
        client = QwenCloudClient(api_key="sk-...")
        plan = client.analyze_anomaly(context)
    """

    def __init__(self, api_key: str, model: str = _MODEL_ID) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self._api_key = api_key
        self._model = model

        try:
            import dashscope  # type: ignore[import]
            dashscope.api_key = api_key
            self._dashscope = dashscope
        except ImportError as exc:
            raise RuntimeError(
                "dashscope is required. Install with: pip install dashscope"
            ) from exc

    def analyze_anomaly(
        self,
        context: CloudContext,
        image_b64: Optional[str] = None,
    ) -> RemediationPlan:
        """
        Build a prompt from context, call Qwen-Max, parse the response.

        Args:
            context: Assembled CloudContext with event, sensors, and neighbours.
            image_b64: Override image (used when the context already embeds it).

        Returns:
            Validated RemediationPlan.

        Raises:
            RuntimeError: After _MAX_RETRIES on rate-limit errors.
            ValueError: If the response cannot be parsed.
            pydantic.ValidationError: If the response doesn't match the schema.
        """
        # Embed image override if provided
        if image_b64 is not None:
            context = context.model_copy(
                update={"event": context.event.model_copy(update={"image_b64": image_b64})}
            )

        messages = build_prompt(context)
        logger.info(
            "qwen_max_request",
            model=self._model,
            bay_id=context.event.bay_id,
            node_id=context.event.node_id,
        )

        last_exc: Optional[Exception] = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self._dashscope.MultiModalConversation.call(
                    model=self._model,
                    messages=messages,
                )
            except Exception as exc:
                logger.error("dashscope_call_exception", attempt=attempt, error=str(exc))
                last_exc = exc
                self._maybe_backoff(attempt, exc)
                continue

            if response.status_code == 200:
                raw_text = response.output.choices[0].message.content[0].get("text", "")
                logger.debug("qwen_max_raw_response", preview=raw_text[:300])
                try:
                    plan = parse_response(raw_text)
                    logger.info(
                        "qwen_max_success",
                        diagnosis=plan.diagnosis,
                        steps=len(plan.steps),
                        alert_human=plan.alert_human,
                    )
                    return plan
                except (ValueError, ValidationError) as exc:
                    logger.error("response_parse_failed", attempt=attempt, error=str(exc))
                    last_exc = exc
                    # Don't retry on parse failures — the API call succeeded
                    raise

            elif response.status_code == 429:
                # Rate limited — back off and retry
                logger.warning(
                    "rate_limited",
                    attempt=attempt,
                    status_code=response.status_code,
                    message=response.message,
                )
                last_exc = RuntimeError(f"Rate limited: {response.message}")
                self._maybe_backoff(attempt, last_exc)

            else:
                # Non-retryable API error
                logger.error(
                    "dashscope_api_error",
                    status_code=response.status_code,
                    request_id=getattr(response, "request_id", None),
                    message=response.message,
                )
                raise RuntimeError(
                    f"DashScope API error {response.status_code}: {response.message}"
                )

        raise RuntimeError(
            f"Qwen-Max request failed after {_MAX_RETRIES} retries: {last_exc}"
        )

    def _maybe_backoff(self, attempt: int, exc: Exception) -> None:
        """Sleep with exponential backoff if there are retries remaining."""
        if attempt < _MAX_RETRIES:
            delay = _BACKOFF_BASE ** attempt
            logger.info("retry_backoff", attempt=attempt, delay_seconds=delay)
            time.sleep(delay)
