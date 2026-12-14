# care_ai_issues

A CARE backend plugin that checks every new prescription with Claude and
reports what it finds as **detected issues** on the encounter.

## How it works

1. A doctor saves a prescription. CARE creates one `MedicationRequestPrescription`
   and its `MedicationRequest`s in one transaction.
2. When the transaction commits, the plugin queues one Celery task for the
   prescription. The request does not wait for it.
3. The task sends the new orders and the relevant part of the patient record to
   Claude (`claude-haiku-5-5`, low effort, structured output):
   - current orders and home medications
   - active allergies and conditions
   - recent observations
   - existing issues
4. Each finding becomes a `DetectedIssue` linked to the orders, allergies,
   conditions and observations involved. Its note holds the explanation. The
   author is a service account (`care-ai-issues`, cannot sign in).
5. The frontend shows each issue as an alert on the medication order it links,
   and the note when the issue is opened.

No new tables and no migrations. The plugin writes to the existing
`DetectedIssue` and `DetectedIssueResource` tables.

The explanation goes in the `note` of the issue, which CARE shows as Markdown:
the summary in bold, then the detail.

```markdown
**Warfarin with aspirin: major bleeding risk**

Both impair haemostasis. Avoid, or monitor INR closely.
```

The model writes plain text. Characters that would format it as Markdown are
escaped, so the note shows the text as written. A clinician can edit the note.

The same text also goes, unescaped, in the `metadata` of each linked
`DetectedIssueResource`. It stays as the model wrote it, and the next check
reads the summary from there to know what was raised before:

```json
{"source": "care_ai_issues", "summary": "Warfarin with aspirin: major bleeding risk", "detail": "Why, and what to do."}
```

On a CARE backend without the note (before ohcnetwork/care#3919), the
explanation goes in the `metadata` only.

The issue's `meta` records the model, the API request id and the prescription.

What the plugin sends and skips:

- **Patient identifiers:** none are sent (no name, phone, address or ids), only
  age and gender.
- **Notes:** free-text notes are sent, cut to 300 characters.
- **Repeats:** an issue already raised on the encounter is not raised again for
  the same drugs and records, even if a clinician dismissed it.
- **Failures:** a failed check is logged by the worker. It never fails the
  prescription.

## Requirements

- A running Celery worker.
- An Anthropic API key.

## Install

Add the plug, in `plug_config.py`:

```python
Plug(
    name="care_ai_issues",
    package_name="git+https://github.com/ohcnetwork/care_ai_issues.git",
    version="@main",
    configs={},
)
```

or with the environment:

```bash
ADDITIONAL_PLUGS='[{"name":"care_ai_issues","package_name":"git+https://github.com/ohcnetwork/care_ai_issues.git","version":"@main"}]'
```

Then run `python install_plugins.py` and restart the backend and Celery.
Give the backend and the worker the key:

```bash
ANTHROPIC_API_KEY=sk-ant-...
```

## Settings

Set each one in the plug's `configs`, or as `CARE_AI_ISSUES_<NAME>` in the
environment.

| Name | Default | |
| --- | --- | --- |
| `ENABLED` | `true` | Turns the check off without uninstalling. |
| `ANTHROPIC_API_KEY` | unset | Unset: the SDK reads `ANTHROPIC_API_KEY`. |
| `MODEL` | `claude-haiku-5-5` | The fastest model. `claude-sonnet-5-5` or `claude-opus-5-5` check more thoroughly, more slowly. |
| `EFFORT` | `low` | `low` to `max`. |
| `MAX_TOKENS` | `8000` | |
| `TIMEOUT_SECONDS` | `30` | |
| `ISSUE_STATUS` | `active` | `draft` marks issues as unconfirmed until a clinician confirms them. |
| `SERVICE_ACCOUNT_USERNAME` | `care-ai-issues` | |

## Try it

Run the check of a prescription now, without Celery, and print what it raised:

```bash
python manage.py ai_issues_check <prescription external id>
```

## Tests

With the plugin installed in the CARE backend:

```bash
python manage.py test care_ai_issues
```
