"""Checks one prescription and saves what the model finds as detected issues."""

import logging
import re
import time

from django.db import transaction
from django.db.models import Q

from care.emr.models.detected_issue import DetectedIssue, DetectedIssueResource
from care.emr.models.encounter import Encounter
from care.emr.models.medication_request import (
    MedicationRequest,
    MedicationRequestPrescription,
)
from care.users.models import User
from care_ai_issues.claude import ClaudeOutcome, check_prescription
from care_ai_issues.context import (
    CHECKED_STATUSES,
    CheckContext,
    ExistingIssue,
    build_context,
    existing_issue_identities,
)
from care_ai_issues.settings import plugin_settings

logger = logging.getLogger(__name__)

SOURCE = "care_ai_issues"
MAX_SUMMARY_LENGTH = 200
MAX_DETAIL_LENGTH = 2000
# Shown as the author of the issues.
SERVICE_ACCOUNT_FIRST_NAME = "Care"
SERVICE_ACCOUNT_LAST_NAME = "Clinical Safety"

# CARE has the note of an issue since ohcnetwork/care#3919. On an older backend
# the explanation stays in the metadata of the linked records only.
ISSUE_HAS_NOTE = hasattr(DetectedIssue, "note")

# CARE shows the note as Markdown, and the model writes plain text. These
# characters would format it: "1 g * 6 doses * 2 days" would lose its asterisks
# to italics, and a line that starts with ">" would lose the sign to a quote.
MARKDOWN_INLINE = re.compile(r"([\\`*_\[\]])")
MARKDOWN_LINE_START = re.compile(r"^(\s*)([#>])", re.MULTILINE)


def as_markdown_text(text: str) -> str:
    """Plain text that Markdown shows as it was written."""
    text = MARKDOWN_INLINE.sub(r"\\\1", text)
    return MARKDOWN_LINE_START.sub(r"\1\\\2", text)


def finding_note(summary: str, detail: str) -> str:
    """The explanation of a finding, as the note of its issue."""
    # The summary is one line, in bold. A line break would end the bold.
    summary = as_markdown_text(" ".join(summary.split()))
    parts = [f"**{summary}**" if summary else "", as_markdown_text(detail)]
    return "\n\n".join(part for part in parts if part)


def get_service_account() -> User:
    """The author of the issues: a service account that cannot sign in."""
    user, created = User.objects.get_or_create(
        username=plugin_settings.SERVICE_ACCOUNT_USERNAME,
        defaults={
            "first_name": SERVICE_ACCOUNT_FIRST_NAME,
            "last_name": SERVICE_ACCOUNT_LAST_NAME,
            "is_service_account": True,
            "is_active": False,
        },
    )
    if created:
        user.set_unusable_password()
        user.save(update_fields=["password"])
    elif (user.first_name, user.last_name) != (
        SERVICE_ACCOUNT_FIRST_NAME,
        SERVICE_ACCOUNT_LAST_NAME,
    ):
        # Accounts made before the rename keep their old name otherwise.
        user.first_name = SERVICE_ACCOUNT_FIRST_NAME
        user.last_name = SERVICE_ACCOUNT_LAST_NAME
        user.save(update_fields=["first_name", "last_name"])
    return user


def prescription_orders(prescription) -> list[MedicationRequest]:
    """The orders of the prescription that are current medication therapy."""
    return list(
        MedicationRequest.objects.filter(
            prescription=prescription,
            status__in=CHECKED_STATUSES,
            do_not_perform=False,
        )
        .filter(
            Q(requested_product__isnull=True)
            | Q(requested_product__product_type__iexact="medication")
        )
        .select_related("requested_product")
        .order_by("id")
    )


def save_findings(
    prescription: MedicationRequestPrescription,
    context: CheckContext,
    outcome: ClaudeOutcome,
) -> list[DetectedIssue]:
    encounter = prescription.encounter
    issues = []
    author = None
    with transaction.atomic():
        # Checks of one encounter save one at a time and see each other's issues.
        list(Encounter.objects.select_for_update().filter(id=encounter.id).values("id"))
        existing = existing_issue_identities(encounter)
        for finding in outcome.findings:
            refs = [
                context.refs[ref]
                for ref in dict.fromkeys(finding.refs)
                if ref in context.refs
            ]
            if not any(ref.ref in context.new_refs for ref in refs):
                continue
            identities = frozenset(ref.identity for ref in refs)
            if any(
                issue.category == finding.category and identities <= issue.identities
                for issue in existing
            ):
                continue
            author = author or get_service_account()
            summary = finding.summary.strip()[:MAX_SUMMARY_LENGTH]
            detail = finding.detail.strip()[:MAX_DETAIL_LENGTH]
            # Each linked record keeps the explanation as the model wrote it.
            # A clinician can edit the note; the next check reads the summary
            # from here to know what was raised before.
            metadata = {"source": SOURCE, "summary": summary, "detail": detail}
            note = {"note": finding_note(summary, detail)} if ISSUE_HAS_NOTE else {}
            issue = DetectedIssue.objects.create(
                **note,
                status=plugin_settings.ISSUE_STATUS,
                category=finding.category,
                severity=finding.severity,
                encounter=encounter,
                patient=encounter.patient,
                meta={
                    "source": SOURCE,
                    "model": outcome.model,
                    "request_id": outcome.request_id,
                    "prescription": str(prescription.external_id),
                },
                created_by=author,
                updated_by=author,
            )
            DetectedIssueResource.objects.bulk_create(
                [
                    DetectedIssueResource(
                        detected_issue=issue,
                        resource_type=ref.resource_type,
                        resource_id=ref.external_id,
                        metadata=metadata,
                        created_by=author,
                        updated_by=author,
                    )
                    for ref in refs
                    if ref.resource_type
                ]
            )
            existing.append(ExistingIssue(finding.category, identities))
            issues.append(issue)
    return issues


def run_check(prescription_id: int) -> list[DetectedIssue]:
    prescription = (
        MedicationRequestPrescription.objects.select_related("encounter__patient")
        .filter(id=prescription_id)
        .first()
    )
    if prescription is None:
        return []
    orders = prescription_orders(prescription)
    if not orders:
        return []
    started = time.monotonic()
    context = build_context(prescription.encounter, orders)
    outcome = check_prescription(context.payload)
    issues = save_findings(prescription, context, outcome)
    logger.info(
        "AI check of prescription %s: %s findings, %s issues raised, "
        "%s ms in total, %s ms in %s",
        prescription.external_id,
        len(outcome.findings),
        len(issues),
        int((time.monotonic() - started) * 1000),
        outcome.latency_ms,
        outcome.model,
    )
    return issues
