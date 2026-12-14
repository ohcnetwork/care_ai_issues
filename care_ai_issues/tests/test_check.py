from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from django.test import override_settings
from django.urls import reverse
from model_bakery import baker

from care.emr.models.detected_issue import DetectedIssue
from care.emr.models.medication_request import MedicationRequestPrescription
from care.utils.tests.base import CareAPITestBase
from care_ai_issues.claude import (
    CheckFailedError,
    CheckResult,
    ClaudeOutcome,
    Finding,
    build_request,
    check_prescription,
)
from care_ai_issues.context import build_context
from care_ai_issues.service import get_service_account, run_check

WARFARIN = {
    "system": "http://snomed.info/sct",
    "code": "372756006",
    "display": "Warfarin",
}
ASPIRIN = {
    "system": "http://snomed.info/sct",
    "code": "387458008",
    "display": "Aspirin",
}
AMOXICILLIN = {
    "system": "http://snomed.info/sct",
    "code": "372687004",
    "display": "Amoxicillin",
}
DOSAGE = {
    "as_needed_boolean": False,
    "route": {
        "system": "http://snomed.info/sct",
        "code": "26643006",
        "display": "Oral",
    },
    "dose_and_rate": {
        "type": "ordered",
        "dose_quantity": {
            "value": "5.000000",
            "unit": {
                "system": "http://unitsofmeasure.org",
                "code": "mg",
                "display": "mg",
            },
        },
    },
    "timing": {
        "repeat": {
            "frequency": 1,
            "period": "1",
            "period_unit": "d",
            "bounds_duration": {"value": "5", "unit": "d"},
        }
    },
}


def refs_by_drug(payload):
    # New orders come last, so a drug ordered again maps to its new order.
    orders = payload.get("current_orders", []) + payload.get("new_orders", [])
    return {order["drug"]: order["ref"] for order in orders}


def outcome(*findings):
    return ClaudeOutcome(
        findings=list(findings),
        model="claude-haiku-5-5",
        request_id="req_test",
        usage={},
        latency_ms=1,
    )


class AiIssuesTestBase(CareAPITestBase):
    def setUp(self):
        super().setUp()
        self.user = self.create_super_user()
        self.facility = self.create_facility(user=self.user)
        self.organization = self.create_facility_organization(facility=self.facility)
        self.patient = self.create_patient(
            name="Jane Patient", phone_number="+919999999999", gender="female"
        )
        self.encounter = self.create_encounter(
            patient=self.patient,
            facility=self.facility,
            organization=self.organization,
        )
        self.client.force_authenticate(user=self.user)

    def create_prescription(self):
        return baker.make(
            MedicationRequestPrescription,
            encounter=self.encounter,
            patient=self.patient,
            status="active",
        )

    def create_order(self, medication, prescription=None, **kwargs):
        data = {
            "patient": self.patient,
            "encounter": self.encounter,
            "status": "active",
            "intent": "order",
            "category": "inpatient",
            "priority": "routine",
            "do_not_perform": False,
            "medication": medication,
            "dosage_instruction": [DOSAGE],
            "authored_on": datetime.now(UTC),
            "prescription": prescription,
            **kwargs,
        }
        return baker.make("emr.MedicationRequest", **data)

    def model_returns(self, make_findings):
        """Patches the model call; make_findings builds findings from the refs."""

        def fake(payload):
            self.payload = payload
            return outcome(*make_findings(refs_by_drug(payload)))

        return patch("care_ai_issues.service.check_prescription", side_effect=fake)


class PrescriptionTriggerTests(AiIssuesTestBase):
    def upsert(self, *medications):
        identifier = f"rx-{uuid4()}"
        return self.client.post(
            reverse(
                "medication-request-upsert",
                kwargs={"patient_external_id": self.patient.external_id},
            ),
            {
                "datapoints": [
                    {
                        "status": "active",
                        "intent": "order",
                        "category": "inpatient",
                        "priority": "routine",
                        "do_not_perform": False,
                        "medication": medication,
                        "dosage_instruction": [],
                        "authored_on": datetime.now(UTC).isoformat(),
                        "encounter": str(self.encounter.external_id),
                        "create_prescription": {"alternate_identifier": identifier},
                    }
                    for medication in medications
                ]
            },
            format="json",
        )

    def test_one_check_is_queued_per_prescription_after_commit(self):
        with patch("care_ai_issues.tasks.check_prescription.delay") as delay:
            with self.captureOnCommitCallbacks(execute=False) as callbacks:
                response = self.upsert(WARFARIN, ASPIRIN)
            self.assertEqual(response.status_code, 200, response.data)
            delay.assert_not_called()
            for callback in callbacks:
                callback()
        prescription = MedicationRequestPrescription.objects.get(
            encounter=self.encounter
        )
        self.assertEqual(prescription.medicationrequest_set.count(), 2)
        delay.assert_called_once_with(prescription.id)

    def test_queue_failure_does_not_fail_the_prescription(self):
        with (
            patch(
                "care_ai_issues.tasks.check_prescription.delay",
                side_effect=ConnectionError("broker down"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            response = self.upsert(WARFARIN)
        self.assertEqual(response.status_code, 200, response.data)

    @override_settings(PLUGIN_CONFIGS={"care_ai_issues": {"ENABLED": False}})
    def test_disabled_plugin_queues_nothing(self):
        with (
            patch("care_ai_issues.tasks.check_prescription.delay") as delay,
            self.captureOnCommitCallbacks(execute=True),
        ):
            response = self.upsert(WARFARIN)
        self.assertEqual(response.status_code, 200, response.data)
        delay.assert_not_called()

    def test_prescription_runs_the_check_end_to_end(self):
        """The eager task runs the check and links the issue to the orders."""
        self.create_order(ASPIRIN)
        with (
            self.model_returns(
                lambda refs: [
                    Finding(
                        category="DRG",
                        severity="high",
                        summary="Warfarin with aspirin: major bleeding risk",
                        detail="Both impair haemostasis. Avoid, or monitor INR closely.",
                        refs=[refs["Warfarin"], refs["Aspirin"]],
                    )
                ]
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            response = self.upsert(WARFARIN)
        self.assertEqual(response.status_code, 200, response.data)
        issue = DetectedIssue.objects.get(encounter=self.encounter)
        linked = set(issue.resources.values_list("resource_id", flat=True))
        orders = set(
            self.encounter.medicationrequest_set.values_list("external_id", flat=True)
        )
        self.assertEqual(linked, orders)


class RunCheckTests(AiIssuesTestBase):
    def setUp(self):
        super().setUp()
        self.aspirin = self.create_order(ASPIRIN)
        self.prescription = self.create_prescription()
        self.warfarin = self.create_order(WARFARIN, self.prescription)

    def interaction(self, by_drug, **overrides):
        return Finding(
            **{
                "category": "DRG",
                "severity": "high",
                "summary": "Warfarin with aspirin: major bleeding risk",
                "detail": "Both impair haemostasis. Avoid, or monitor INR closely.",
                "refs": [by_drug["Warfarin"], by_drug["Aspirin"]],
                **overrides,
            }
        )

    def test_finding_becomes_an_issue_linked_to_its_records(self):
        with self.model_returns(lambda refs: [self.interaction(refs)]):
            issues = run_check(self.prescription.id)
        self.assertEqual(len(issues), 1)
        issue = DetectedIssue.objects.get(external_id=issues[0].external_id)
        self.assertEqual(
            (issue.category, issue.severity, issue.status), ("DRG", "high", "active")
        )
        # The note is what a clinician reads: the summary in bold, then the detail.
        self.assertEqual(
            issue.note,
            "**Warfarin with aspirin: major bleeding risk**\n\n"
            "Both impair haemostasis. Avoid, or monitor INR closely.",
        )
        for resource in issue.resources.all():
            self.assertEqual(
                resource.metadata,
                {
                    "source": "care_ai_issues",
                    "summary": "Warfarin with aspirin: major bleeding risk",
                    "detail": "Both impair haemostasis. Avoid, or monitor INR closely.",
                },
            )
        self.assertEqual(issue.patient, self.patient)
        self.assertTrue(issue.created_by.is_service_account)
        self.assertFalse(issue.created_by.is_active)
        self.assertFalse(issue.created_by.has_usable_password())
        self.assertEqual(issue.meta["source"], "care_ai_issues")
        self.assertEqual(issue.meta["prescription"], str(self.prescription.external_id))
        self.assertCountEqual(
            issue.resources.values_list("resource_type", "resource_id"),
            [
                ("medication_request", self.warfarin.external_id),
                ("medication_request", self.aspirin.external_id),
            ],
        )

    def test_note_shows_the_text_of_the_model_as_written(self):
        """Markdown must not format, or drop, characters of the explanation."""
        detail = (
            ">4 g in 24 h risks bleeding. See [the guide](http://example.com).\n"
            "# Reduce to q6h_prn_max."
        )
        with self.model_returns(
            lambda refs: [
                self.interaction(
                    refs,
                    summary="Aspirin 1 g * 6 doses:\nabove the daily maximum",
                    detail=detail,
                )
            ]
        ):
            issues = run_check(self.prescription.id)
        issue = DetectedIssue.objects.get(external_id=issues[0].external_id)
        self.assertEqual(
            issue.note,
            "**Aspirin 1 g \\* 6 doses: above the daily maximum**\n\n"
            "\\>4 g in 24 h risks bleeding. "
            "See \\[the guide\\](http://example.com).\n"
            "\\# Reduce to q6h\\_prn\\_max.",
        )
        # The linked records keep the text as the model wrote it.
        self.assertEqual(issue.resources.first().metadata["detail"], detail)

    def test_backend_without_notes_keeps_the_explanation_in_the_metadata(self):
        with (
            patch("care_ai_issues.service.ISSUE_HAS_NOTE", new=False),
            self.model_returns(lambda refs: [self.interaction(refs)]),
        ):
            issues = run_check(self.prescription.id)
        issue = DetectedIssue.objects.get(external_id=issues[0].external_id)
        self.assertIsNone(issue.note)
        self.assertEqual(
            issue.resources.first().metadata["summary"],
            "Warfarin with aspirin: major bleeding risk",
        )

    def test_no_findings_raise_no_issues(self):
        with self.model_returns(lambda refs: []):
            self.assertEqual(run_check(self.prescription.id), [])
        self.assertFalse(DetectedIssue.objects.exists())

    def test_findings_must_involve_a_new_order_and_known_records(self):
        with self.model_returns(
            lambda refs: [
                self.interaction(refs, refs=[refs["Aspirin"]]),
                self.interaction(refs, category="DOSEH", refs=["X9", "Z1"]),
                self.interaction(
                    refs, category="DUPTHPY", refs=[refs["Warfarin"], "X9"]
                ),
            ]
        ):
            issues = run_check(self.prescription.id)
        self.assertEqual([issue.category for issue in issues], ["DUPTHPY"])
        self.assertEqual(
            list(issues[0].resources.values_list("resource_id", flat=True)),
            [self.warfarin.external_id],
        )

    def test_repeated_and_dismissed_issues_are_not_raised_again(self):
        with self.model_returns(
            lambda refs: [self.interaction(refs), self.interaction(refs)]
        ):
            first = run_check(self.prescription.id)
        self.assertEqual(len(first), 1)
        first[0].status = "entered_in_error"
        first[0].save()
        # A new prescription of the same drug brings the same interaction.
        prescription = self.create_prescription()
        self.create_order(WARFARIN, prescription)
        with self.model_returns(
            lambda refs: [
                self.interaction(refs),
                self.interaction(refs, category="DUPTHPY", severity="moderate"),
            ]
        ):
            second = run_check(prescription.id)
        # The model was told about the dismissed issue and the orders it links.
        (told,) = self.payload["existing_issues"]
        current = {
            order["drug"]: order["ref"] for order in self.payload["current_orders"]
        }
        self.assertCountEqual(
            told.pop("refs"), [current["Warfarin"], current["Aspirin"]]
        )
        self.assertEqual(
            told,
            {
                "category": "DRG",
                "severity": "high",
                "status": "entered_in_error",
                "summary": "Warfarin with aspirin: major bleeding risk",
            },
        )
        self.assertEqual([issue.category for issue in second], ["DUPTHPY"])
        self.assertEqual(DetectedIssue.objects.count(), 2)

    def test_draft_status_is_configurable(self):
        with (
            override_settings(
                PLUGIN_CONFIGS={"care_ai_issues": {"ISSUE_STATUS": "draft"}}
            ),
            self.model_returns(lambda refs: [self.interaction(refs)]),
        ):
            issues = run_check(self.prescription.id)
        self.assertEqual(issues[0].status, "draft")

    def test_orders_that_are_not_current_therapy_are_not_checked(self):
        prescription = self.create_prescription()
        self.create_order(AMOXICILLIN, prescription, status="cancelled")
        self.create_order(AMOXICILLIN, prescription, do_not_perform=True)
        with patch("care_ai_issues.service.check_prescription") as model:
            self.assertEqual(run_check(prescription.id), [])
        model.assert_not_called()

    def test_model_failure_raises_no_issue(self):
        with (
            patch(
                "care_ai_issues.service.check_prescription",
                side_effect=CheckFailedError("declined"),
            ),
            self.assertRaises(CheckFailedError),
        ):
            run_check(self.prescription.id)
        self.assertFalse(DetectedIssue.objects.exists())


class ServiceAccountTests(AiIssuesTestBase):
    def test_account_is_named_care_clinical_safety_even_if_made_before(self):
        user = get_service_account()
        self.assertEqual(user.get_full_name(), "Care Clinical Safety")
        self.assertFalse(user.has_usable_password())
        user.first_name, user.last_name = "Claude", "AI Check"
        user.save()
        self.assertEqual(get_service_account().get_full_name(), "Care Clinical Safety")


class ContextTests(AiIssuesTestBase):
    def test_record_has_clinical_data_but_no_patient_identifiers(self):
        aspirin = self.create_order(ASPIRIN)
        prescription = self.create_prescription()
        warfarin = self.create_order(WARFARIN, prescription, note="Started for AF")
        allergy = baker.make(
            "emr.AllergyIntolerance",
            patient=self.patient,
            encounter=self.encounter,
            clinical_status="active",
            verification_status="confirmed",
            criticality="high",
            code={
                "system": "http://snomed.info/sct",
                "code": "1",
                "display": "Penicillin",
            },
        )
        baker.make(
            "emr.AllergyIntolerance",
            patient=self.patient,
            encounter=self.encounter,
            clinical_status="active",
            verification_status="refuted",
            code={"system": "http://snomed.info/sct", "code": "2", "display": "Latex"},
        )
        context = build_context(self.encounter, [warfarin])
        payload = context.payload
        text = str(payload)
        self.assertNotIn("Jane Patient", text)
        self.assertNotIn("9999999999", text)
        self.assertNotIn(str(self.patient.external_id), text)
        self.assertEqual(payload["patient"]["gender"], "female")
        self.assertEqual(
            payload["new_orders"],
            [
                {
                    "ref": "N1",
                    "drug": "Warfarin",
                    "code": "372756006",
                    "status": "active",
                    "intent": "order",
                    "priority": "routine",
                    "category": "inpatient",
                    "dosage": [
                        {
                            "dose": "5 mg",
                            "route": "Oral",
                            "frequency": "1 times every 1 day",
                            "duration": "5 days",
                        }
                    ],
                    "authored_on": warfarin.authored_on.date().isoformat(),
                    "note": "Started for AF",
                }
            ],
        )
        self.assertEqual(payload["current_orders"][0]["drug"], "Aspirin")
        self.assertEqual(
            [item["substance"] for item in payload["allergies"]], ["Penicillin"]
        )
        self.assertEqual(context.new_refs, {"N1"})
        self.assertEqual(context.refs["M1"].external_id, aspirin.external_id)
        self.assertEqual(context.refs["A1"].external_id, allergy.external_id)


class ClaudeCallTests(AiIssuesTestBase):
    def test_request_uses_the_fast_model_and_structured_output(self):
        request = build_request({"new_orders": [{"ref": "N1", "drug": "Warfarin"}]})
        self.assertEqual(request["model"], "claude-haiku-5-5")
        self.assertEqual(request["output_config"], {"effort": "low"})
        self.assertIs(request["output_format"], CheckResult)
        self.assertIn('"drug":"Warfarin"', request["messages"][0]["content"])

    def test_refusal_and_truncation_fail_the_check(self):
        for stop_reason in ("refusal", "max_tokens"):
            response = SimpleNamespace(
                stop_reason=stop_reason,
                stop_details=SimpleNamespace(category="bio"),
                parsed_output=None,
            )
            client = MagicMock()
            client.messages.parse.return_value = response
            with (
                self.subTest(stop_reason=stop_reason),
                patch("care_ai_issues.claude.get_client", return_value=client),
                self.assertRaises(CheckFailedError),
            ):
                check_prescription({})

    def test_parsed_findings_are_returned(self):
        findings = CheckResult(findings=[])
        response = SimpleNamespace(
            stop_reason="end_turn",
            parsed_output=findings,
            model="claude-haiku-5-5",
            _request_id="req_1",
            usage=SimpleNamespace(to_dict=lambda: {"output_tokens": 12}),
        )
        client = MagicMock()
        client.messages.parse.return_value = response
        with patch("care_ai_issues.claude.get_client", return_value=client):
            result = check_prescription({})
        self.assertEqual(result.findings, [])
        self.assertEqual(result.request_id, "req_1")
        self.assertEqual(result.usage, {"output_tokens": 12})
