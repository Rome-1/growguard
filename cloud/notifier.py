"""
Alert notifications for GrowGuard cloud layer.

send_sms() sends a concise one-line alert via Alibaba Cloud SMS.
notify_dashboard() posts the full remediation plan to the dashboard backend.
"""

from __future__ import annotations

import json
from typing import Optional

import requests
import structlog

from schema import RemediationPlan, SMSPayload

logger = structlog.get_logger(__name__)


class Notifier:
    """
    Bundles SMS and dashboard notification.

    SMS uses Alibaba Cloud Dysms (alibabacloud-dysmsapi20170525).
    Dashboard uses a plain HTTP POST to a configurable endpoint.
    """

    def __init__(
        self,
        sms_access_key_id: str,
        sms_access_key_secret: str,
        sms_sign_name: str,
        sms_template_code: str,
        dashboard_url: str,
        dashboard_base_url: str = "https://growguard.example.com",
    ) -> None:
        self._sms_access_key_id = sms_access_key_id
        self._sms_access_key_secret = sms_access_key_secret
        self._sms_sign_name = sms_sign_name
        self._sms_template_code = sms_template_code
        self._dashboard_url = dashboard_url
        self._dashboard_base_url = dashboard_base_url.rstrip("/")

        # Lazy-init the SMS client to avoid crashing on import if the library is absent
        self._sms_client: Optional[object] = None

    def _get_sms_client(self) -> object:
        if self._sms_client is not None:
            return self._sms_client

        try:
            from alibabacloud_dysmsapi20170525.client import Client  # type: ignore[import]
            from alibabacloud_tea_openapi import models as open_api_models  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "alibabacloud-dysmsapi20170525 is required. "
                "Install with: pip install alibabacloud-dysmsapi20170525"
            ) from exc

        config = open_api_models.Config(
            access_key_id=self._sms_access_key_id,
            access_key_secret=self._sms_access_key_secret,
        )
        config.endpoint = "dysmsapi.aliyuncs.com"
        self._sms_client = Client(config)
        return self._sms_client

    def send_sms(self, phone: str, plan: RemediationPlan, bay_id: str) -> None:
        """
        Send a one-line SMS alert to the given phone number.

        The SMS body is constrained to the template variable format required by
        Alibaba Cloud Dysms. The template is assumed to accept ${summary} and ${url}.
        """
        dashboard_url = f"{self._dashboard_base_url}/bays/{bay_id}"

        payload = SMSPayload(
            phone_number=phone,
            bay_id=bay_id,
            diagnosis=plan.diagnosis,
            severity=plan.steps[0].priority if plan.steps else 0,
            top_action=plan.steps[0].action if plan.steps else "Review immediately",
            dashboard_url=dashboard_url,
        )

        sms_message = f"{plan.summary_one_line} | {dashboard_url}"
        # Alibaba Cloud SMS template params are key=value pairs in JSON
        template_param = json.dumps(
            {"summary": plan.summary_one_line, "url": dashboard_url}
        )

        logger.info(
            "sms_sending",
            phone=_mask_phone(phone),
            bay_id=bay_id,
            diagnosis=plan.diagnosis,
        )

        try:
            from alibabacloud_dysmsapi20170525 import models as sms_models  # type: ignore[import]

            client = self._get_sms_client()
            request = sms_models.SendSmsRequest(
                phone_numbers=phone,
                sign_name=self._sms_sign_name,
                template_code=self._sms_template_code,
                template_param=template_param,
            )
            response = client.send_sms(request)
            if response.body.code == "OK":
                logger.info("sms_sent", phone=_mask_phone(phone), biz_id=response.body.biz_id)
            else:
                logger.error(
                    "sms_api_error",
                    code=response.body.code,
                    message=response.body.message,
                )
                raise RuntimeError(
                    f"SMS API returned error {response.body.code}: {response.body.message}"
                )
        except RuntimeError:
            raise
        except Exception as exc:
            logger.error("sms_send_failed", error=str(exc), phone=_mask_phone(phone))
            raise RuntimeError(f"SMS send failed: {exc}") from exc

    def notify_dashboard(self, plan: RemediationPlan) -> None:
        """
        POST the full remediation plan to the dashboard backend.

        The dashboard endpoint is expected to accept a JSON body matching
        RemediationPlan and return 200/201 on success.
        """
        payload = plan.model_dump()
        logger.info(
            "dashboard_notify",
            url=self._dashboard_url,
            bay_id=plan.bay_id,
            diagnosis=plan.diagnosis,
        )

        try:
            resp = requests.post(
                self._dashboard_url,
                json=payload,
                timeout=10,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            logger.info(
                "dashboard_notified",
                status_code=resp.status_code,
                bay_id=plan.bay_id,
            )
        except requests.exceptions.Timeout:
            logger.error("dashboard_notify_timeout", url=self._dashboard_url)
            raise
        except requests.exceptions.HTTPError as exc:
            logger.error(
                "dashboard_notify_http_error",
                status_code=exc.response.status_code,
                error=str(exc),
            )
            raise
        except requests.exceptions.RequestException as exc:
            logger.error("dashboard_notify_failed", error=str(exc))
            raise


def _mask_phone(phone: str) -> str:
    """Mask middle digits of phone number for log safety."""
    if len(phone) <= 4:
        return "****"
    return phone[:3] + "****" + phone[-2:]
