"""
Plugin settings.

Each setting is read, in order, from ``PLUGIN_CONFIGS["care_ai_issues"]`` (the
``configs`` of the plug), the environment variable ``CARE_AI_ISSUES_<NAME>``,
and the default below.
"""

import os

from django.conf import settings

PLUGIN_NAME = "care_ai_issues"

DEFAULTS = {
    "ENABLED": True,
    # Unset: the Anthropic SDK reads ANTHROPIC_API_KEY.
    "ANTHROPIC_API_KEY": None,
    # The fastest model, at low effort, for a quick answer.
    "MODEL": "claude-haiku-5-5",
    "EFFORT": "low",
    "MAX_TOKENS": 8000,
    "TIMEOUT_SECONDS": 30,
    # Status of the issues the check raises: "active" or "draft".
    "ISSUE_STATUS": "active",
    # The service account shown as the author of the issues.
    "SERVICE_ACCOUNT_USERNAME": "care-ai-issues",
}

TRUE_VALUES = {"1", "true", "yes", "on"}


def _cast(name, value):
    default = DEFAULTS[name]
    if value is None:
        return None
    if isinstance(default, bool):
        return value if isinstance(value, bool) else str(value).lower() in TRUE_VALUES
    if isinstance(default, int):
        return int(value)
    return str(value)


class PluginSettings:
    def __getattr__(self, name):
        if name not in DEFAULTS:
            raise AttributeError(name)
        configs = getattr(settings, "PLUGIN_CONFIGS", {}).get(PLUGIN_NAME) or {}
        if name in configs:
            return _cast(name, configs[name])
        return _cast(name, os.environ.get(f"CARE_AI_ISSUES_{name}", DEFAULTS[name]))


plugin_settings = PluginSettings()
