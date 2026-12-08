"""
Checks each new prescription once its transaction commits.

The orders of one prescription are saved in one upsert and share one
prescription row. When the transaction commits, every order exists, so the
check sees the whole prescription and runs once for it.
"""

import logging

from django.db import transaction
from django.db.models.signals import post_save

from care.emr.models.medication_request import MedicationRequestPrescription
from care_ai_issues.settings import plugin_settings

logger = logging.getLogger(__name__)


def queue_check(prescription_id):
    from care_ai_issues.tasks import check_prescription

    try:
        check_prescription.delay(prescription_id)
    except Exception:
        # A failed check must never fail the prescription.
        logger.exception(
            "Could not queue the AI check of prescription %s", prescription_id
        )


def prescription_saved(sender, instance, created, raw=False, **kwargs):
    if raw or not created or not plugin_settings.ENABLED:
        return
    prescription_id = instance.id
    transaction.on_commit(lambda: queue_check(prescription_id), robust=True)


def connect_signals():
    post_save.connect(
        prescription_saved,
        sender=MedicationRequestPrescription,
        dispatch_uid="care_ai_issues.prescription_saved",
    )
