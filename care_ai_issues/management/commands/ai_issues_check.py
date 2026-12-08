import time

from django.core.management.base import BaseCommand, CommandError

from care.emr.models.medication_request import MedicationRequestPrescription
from care_ai_issues.service import run_check


class Command(BaseCommand):
    help = "Runs the AI check of a prescription now and prints the issues it raised."

    def add_arguments(self, parser):
        parser.add_argument("prescription", help="External id of the prescription")

    def handle(self, *args, **options):
        prescription = MedicationRequestPrescription.objects.filter(
            external_id=options["prescription"]
        ).first()
        if prescription is None:
            msg = "No such prescription"
            raise CommandError(msg)
        started = time.monotonic()
        issues = run_check(prescription.id)
        elapsed = int((time.monotonic() - started) * 1000)
        self.stdout.write(f"{len(issues)} issue(s) raised in {elapsed} ms")
        for issue in issues:
            metadata = issue.resources.first().metadata
            self.stdout.write(
                f"- [{issue.severity}] {issue.category}: {metadata['summary']}\n"
                f"  {metadata['detail']} ({issue.external_id})"
            )
