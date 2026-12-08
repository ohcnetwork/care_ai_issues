from django.apps import AppConfig


class CareAiIssuesConfig(AppConfig):
    name = "care_ai_issues"
    verbose_name = "AI detected issues"
    default_auto_field = "django.db.models.BigAutoField"

    def ready(self):
        from care_ai_issues.signals import connect_signals

        connect_signals()
