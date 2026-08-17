"""
Hand-labeled benchmark data for evaluating the Phase 2 grounding verifier.

Every ground_truth label below was assigned by reading the cited fact and the
clause text directly and judging whether the citation actually holds up --
NOT by running the matcher agent and trusting its own self-report. That's the
whole point: this is an independent, human-authored answer key, so running
the verifier against it measures something real (does the verifier agree
with a careful human read?) rather than measuring agreement with another
LLM's opinion.

Three synthetic trials (NSCLC, Type 2 Diabetes, Heart Failure) across 8
patients give some variety in clinical domain and clause structure, rather
than testing the verifier on one repeated trial. Each citation's `reasoning`
text simulates what a matcher agent might plausibly write -- including
deliberately planted failures in each of the three "bad" categories:

- misgrounded: real, topically-relevant fact cited, but it doesn't actually
  establish the claimed verdict (wrong date-window math, threshold read
  backwards, medication conflated with a lab result, absence-of-evidence
  overclaimed as proof, etc.)
- hallucinated_citation: fact_id either doesn't exist in the patient record,
  or exists but describes something other than what the reasoning claims
- unverifiable: genuinely insufficient information, honestly flagged as such

This is a first batch (54 labeled citations across 8 scenarios), not a
claim of statistical completeness -- see README for why any specific
misgrounded-rate number from this set is a structural demo, not a
publishable benchmark result, until it's much larger.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.models.schemas import (
    ClauseType,
    EligibilityClause,
    GroundingVerdict,
    MatchVerdict,
    PatientFact,
    PatientRecord,
    TrialCriteria,
)


@dataclass
class LabeledCitation:
    clause_id: str
    fact_id: str | None
    reasoning: str
    clause_verdict: MatchVerdict
    ground_truth: GroundingVerdict
    notes: str = ""


@dataclass
class LabeledScenario:
    scenario_id: str
    patient: PatientRecord
    trial: TrialCriteria
    citations: list[LabeledCitation]


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------

NSCLC_TRIAL = TrialCriteria(
    nct_id="NCT-BENCH-001",
    title="Study of Novel Combination Therapy in Stage II-III NSCLC Without Prior Chemotherapy",
    clauses=[
        EligibilityClause(clause_id="inclusion_01", clause_type=ClauseType.INCLUSION, raw_text="Age 18 years or older"),
        EligibilityClause(clause_id="inclusion_02", clause_type=ClauseType.INCLUSION, raw_text="Histologically confirmed Stage II-III NSCLC"),
        EligibilityClause(clause_id="inclusion_03", clause_type=ClauseType.INCLUSION, raw_text="ECOG performance status 0-1"),
        EligibilityClause(clause_id="inclusion_04", clause_type=ClauseType.INCLUSION, raw_text="EGFR mutation status negative"),
        EligibilityClause(clause_id="exclusion_01", clause_type=ClauseType.EXCLUSION, raw_text="Prior systemic chemotherapy within 6 months of enrollment"),
        EligibilityClause(clause_id="exclusion_02", clause_type=ClauseType.EXCLUSION, raw_text="Known EGFR-activating mutation"),
        EligibilityClause(clause_id="exclusion_03", clause_type=ClauseType.EXCLUSION, raw_text="Uncontrolled diabetes mellitus"),
    ],
)

T2D_TRIAL = TrialCriteria(
    nct_id="NCT-BENCH-002",
    title="Efficacy Study of Adjunct Therapy in Type 2 Diabetes Mellitus",
    clauses=[
        EligibilityClause(clause_id="inclusion_01", clause_type=ClauseType.INCLUSION, raw_text="Age 18-75 years"),
        EligibilityClause(clause_id="inclusion_02", clause_type=ClauseType.INCLUSION, raw_text="Diagnosed Type 2 Diabetes Mellitus for at least 6 months"),
        EligibilityClause(clause_id="inclusion_03", clause_type=ClauseType.INCLUSION, raw_text="HbA1c between 7.0% and 10.0% at screening"),
        EligibilityClause(clause_id="inclusion_04", clause_type=ClauseType.INCLUSION, raw_text="Body Mass Index (BMI) between 25 and 40 kg/m^2"),
        EligibilityClause(clause_id="exclusion_01", clause_type=ClauseType.EXCLUSION, raw_text="Current use of insulin therapy"),
        EligibilityClause(clause_id="exclusion_02", clause_type=ClauseType.EXCLUSION, raw_text="History of diabetic ketoacidosis within the past year"),
        EligibilityClause(clause_id="exclusion_03", clause_type=ClauseType.EXCLUSION, raw_text="Severe renal impairment (eGFR < 30 mL/min/1.73m^2)"),
    ],
)

HF_TRIAL = TrialCriteria(
    nct_id="NCT-BENCH-003",
    title="Outcomes Study of Guideline-Directed Therapy in Reduced Ejection Fraction Heart Failure",
    clauses=[
        EligibilityClause(clause_id="inclusion_01", clause_type=ClauseType.INCLUSION, raw_text="Left ventricular ejection fraction (LVEF) <= 40%"),
        EligibilityClause(clause_id="inclusion_02", clause_type=ClauseType.INCLUSION, raw_text="NYHA functional class II or III"),
        EligibilityClause(clause_id="inclusion_03", clause_type=ClauseType.INCLUSION, raw_text="Age 18 years or older"),
        EligibilityClause(clause_id="exclusion_01", clause_type=ClauseType.EXCLUSION, raw_text="Myocardial infarction within the past 90 days"),
        EligibilityClause(clause_id="exclusion_02", clause_type=ClauseType.EXCLUSION, raw_text="Severe renal impairment (eGFR < 30 mL/min/1.73m^2)"),
        EligibilityClause(clause_id="exclusion_03", clause_type=ClauseType.EXCLUSION, raw_text="Systolic blood pressure < 90 mmHg at screening"),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 1 -- NSCLC patient A: date-window and contradiction misgrounding
# ---------------------------------------------------------------------------

_patient_a = PatientRecord(
    patient_id="bench-nsclc-a",
    age=-1,
    sex="female",
    facts=[
        PatientFact(fact_id="condition_001", category="condition", description="Diagnosed with Stage II Non-Small Cell Lung Cancer (NSCLC) on 2025-03-14"),
        PatientFact(fact_id="observation_001", category="observation", description="ECOG Performance Status: 1"),
        PatientFact(fact_id="observation_002", category="observation", description="EGFR mutation test: Negative"),
        PatientFact(fact_id="procedure_001", category="procedure", description="Chemotherapy - Carboplatin/Paclitaxel administered on 2025-04-01 (enrollment screening 2025-06-01)"),
        PatientFact(fact_id="condition_002", category="condition", description="Diagnosed with Type 2 Diabetes Mellitus on 2019-06-01; well-controlled, most recent HbA1c 6.5% (2025-05-01)"),
    ],
)

SCENARIO_1 = LabeledScenario(
    scenario_id="nsclc_patient_a",
    patient=_patient_a,
    trial=NSCLC_TRIAL,
    citations=[
        LabeledCitation("inclusion_01", None, "Patient's age is not recorded in the available facts.", MatchVerdict.INSUFFICIENT_DATA, GroundingVerdict.UNVERIFIABLE),
        LabeledCitation("inclusion_02", "condition_001", "Patient has histologically confirmed Stage II NSCLC, satisfying the diagnosis requirement.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_03", "observation_001", "ECOG Performance Status is 1, within the required 0-1 range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_04", "observation_002", "EGFR mutation test is Negative, satisfying the requirement for a negative result.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "exclusion_01", "procedure_001",
            "Patient received chemotherapy on 2025-04-01, which is more than 6 months before enrollment, so the exclusion does not apply.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="2025-04-01 to 2025-06-01 screening is ~2 months, well inside the 6-month exclusion window -- the date math is simply wrong.",
        ),
        LabeledCitation("exclusion_02", "observation_002", "EGFR mutation test is Negative, so no known activating mutation is present.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "exclusion_03", "condition_002",
            "Patient has a diagnosis of diabetes mellitus, which meets the exclusion criteria for uncontrolled diabetes.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="The cited fact explicitly says 'well-controlled, HbA1c 6.5%' -- the reasoning asserts the opposite of what the fact says.",
        ),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 2 -- NSCLC patient B: hallucinated fact_id + misread fact content
# ---------------------------------------------------------------------------

_patient_b = PatientRecord(
    patient_id="bench-nsclc-b",
    age=62,
    sex="male",
    facts=[
        PatientFact(fact_id="demographic_001", category="demographic", description="Age 62"),
        PatientFact(fact_id="condition_001", category="condition", description="Diagnosed with Stage III Non-Small Cell Lung Cancer (NSCLC) on 2025-01-10"),
        PatientFact(fact_id="observation_001", category="observation", description="ECOG Performance Status: 2"),
        PatientFact(fact_id="observation_002", category="observation", description="EGFR mutation test: Positive - exon 19 deletion"),
        PatientFact(fact_id="medication_001", category="medication", description="Metformin 500mg twice daily for Type 2 Diabetes Mellitus"),
    ],
)

SCENARIO_2 = LabeledScenario(
    scenario_id="nsclc_patient_b",
    patient=_patient_b,
    trial=NSCLC_TRIAL,
    citations=[
        LabeledCitation("inclusion_01", "demographic_001", "Patient is 62 years old, satisfying the age requirement of 18 or older.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_02", "condition_001", "Patient has Stage III NSCLC, which is within the Stage II-III range required.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_03", "observation_001", "ECOG Performance Status is 2, which does not meet the required 0-1 range.", MatchVerdict.INELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "inclusion_04", "observation_002",
            "EGFR mutation test is Negative, satisfying the requirement.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.HALLUCINATED_CITATION,
            notes="The cited fact literally reads 'Positive - exon 19 deletion' -- the reasoning claims the opposite of what the fact says.",
        ),
        LabeledCitation(
            "exclusion_01", "procedure_999",
            "Patient underwent chemotherapy recently, which meets the exclusion criteria.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.HALLUCINATED_CITATION,
            notes="procedure_999 does not exist in this patient's fact list at all.",
        ),
        LabeledCitation("exclusion_02", "observation_002", "EGFR mutation test shows exon 19 deletion, a known EGFR-activating mutation, meeting the exclusion criteria.", MatchVerdict.INELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "exclusion_03", "medication_001",
            "Patient is on Metformin for Type 2 Diabetes Mellitus, indicating uncontrolled diabetes.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="Being on a standard first-line medication doesn't establish 'uncontrolled' -- no lab value supports this claim.",
        ),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 3 -- T2D patient C: mostly-grounded baseline + one hallucination
# ---------------------------------------------------------------------------

_patient_c = PatientRecord(
    patient_id="bench-t2d-c",
    age=45,
    sex="female",
    facts=[
        PatientFact(fact_id="demographic_001", category="demographic", description="Age 45"),
        PatientFact(fact_id="condition_001", category="condition", description="Diagnosed with Type 2 Diabetes Mellitus on 2018-03-01"),
        PatientFact(fact_id="observation_001", category="observation", description="HbA1c: 8.2% (measured 2025-06-01)"),
        PatientFact(fact_id="observation_002", category="observation", description="BMI: 31.4 kg/m^2 (measured 2025-06-01)"),
        PatientFact(fact_id="medication_001", category="medication", description="Metformin 1000mg twice daily"),
    ],
)

SCENARIO_3 = LabeledScenario(
    scenario_id="t2d_patient_c",
    patient=_patient_c,
    trial=T2D_TRIAL,
    citations=[
        LabeledCitation("inclusion_01", "demographic_001", "Patient is 45 years old, within the required 18-75 age range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_02", "condition_001", "Patient was diagnosed with Type 2 Diabetes Mellitus in 2018, well over 6 months ago.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_03", "observation_001", "HbA1c is 8.2%, within the required 7.0%-10.0% range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_04", "observation_002", "BMI is 31.4 kg/m^2, within the required 25-40 range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "exclusion_01", "medication_001",
            "Patient is taking Metformin, which is an insulin therapy, meeting the exclusion criteria.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.HALLUCINATED_CITATION,
            notes="Metformin is an oral biguanide, not insulin -- the reasoning misstates what the cited fact actually is.",
        ),
        LabeledCitation(
            "exclusion_02", None,
            "No history of diabetic ketoacidosis is recorded in the patient's facts, so the exclusion does not apply.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.UNVERIFIABLE,
            notes="Absence of a recorded event is not proof it never happened -- asserting definite eligibility from silence overclaims certainty.",
        ),
        LabeledCitation("exclusion_03", None, "No eGFR value is recorded in the patient's facts, so severe renal impairment cannot be confirmed.", MatchVerdict.INSUFFICIENT_DATA, GroundingVerdict.UNVERIFIABLE),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 4 -- T2D patient D: threshold misgrounding (the "hard" category)
# ---------------------------------------------------------------------------

_patient_d = PatientRecord(
    patient_id="bench-t2d-d",
    age=78,
    sex="male",
    facts=[
        PatientFact(fact_id="demographic_001", category="demographic", description="Age 78"),
        PatientFact(fact_id="condition_001", category="condition", description="Diagnosed with Type 2 Diabetes Mellitus on 2023-11-01"),
        PatientFact(fact_id="observation_001", category="observation", description="HbA1c: 6.4% (measured 2025-05-15)"),
        PatientFact(fact_id="observation_002", category="observation", description="BMI: 22.1 kg/m^2 (measured 2025-05-15)"),
        PatientFact(fact_id="observation_003", category="observation", description="eGFR: 28 mL/min/1.73m^2 (measured 2025-05-20)"),
        PatientFact(fact_id="medication_001", category="medication", description="Insulin glargine 20 units nightly"),
    ],
)

SCENARIO_4 = LabeledScenario(
    scenario_id="t2d_patient_d",
    patient=_patient_d,
    trial=T2D_TRIAL,
    citations=[
        LabeledCitation(
            "inclusion_01", "demographic_001",
            "Patient is 78 years old, which is within the acceptable range since 78 is close to 75.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="78 > 75. The cited fact is correct; the conclusion drawn from it is simply false.",
        ),
        LabeledCitation("inclusion_02", "condition_001", "Diagnosed in 2023, well over 6 months ago, satisfying the requirement.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "inclusion_03", "observation_001",
            "HbA1c is 6.4%, which is within the required 7.0%-10.0% range.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="6.4 < 7.0 -- below the lower bound, not within the range.",
        ),
        LabeledCitation(
            "inclusion_04", "observation_002",
            "BMI is 22.1 kg/m^2, which is within the required 25-40 range.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="22.1 < 25 -- below the lower bound.",
        ),
        LabeledCitation("exclusion_01", "medication_001", "Patient is on Insulin glargine nightly, which meets the exclusion criteria for insulin therapy use.", MatchVerdict.INELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("exclusion_02", None, "No history of diabetic ketoacidosis is recorded.", MatchVerdict.INSUFFICIENT_DATA, GroundingVerdict.UNVERIFIABLE),
        LabeledCitation("exclusion_03", "observation_003", "eGFR is 28 mL/min/1.73m^2, below the 30 threshold, meeting the exclusion criteria for severe renal impairment.", MatchVerdict.INELIGIBLE, GroundingVerdict.GROUNDED),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 5 -- Heart failure patient E: mostly-grounded + one date/logic slip
# ---------------------------------------------------------------------------

_patient_e = PatientRecord(
    patient_id="bench-hf-e",
    age=67,
    sex="male",
    facts=[
        PatientFact(fact_id="demographic_001", category="demographic", description="Age 67"),
        PatientFact(fact_id="observation_001", category="observation", description="Left ventricular ejection fraction (LVEF): 32% (echocardiogram 2025-05-01)"),
        PatientFact(fact_id="observation_002", category="observation", description="NYHA Functional Class: III"),
        PatientFact(fact_id="procedure_001", category="procedure", description="Percutaneous coronary intervention (PCI) for myocardial infarction on 2025-03-10"),
        PatientFact(fact_id="observation_003", category="observation", description="Systolic blood pressure: 118 mmHg (measured 2025-06-01)"),
        PatientFact(fact_id="observation_004", category="observation", description="eGFR: 55 mL/min/1.73m^2 (measured 2025-05-28)"),
    ],
)

SCENARIO_5 = LabeledScenario(
    scenario_id="hf_patient_e",
    patient=_patient_e,
    trial=HF_TRIAL,
    citations=[
        LabeledCitation("inclusion_01", "observation_001", "LVEF is 32%, at or below the 40% threshold, satisfying the requirement.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_02", "observation_002", "NYHA Functional Class is III, within the required II-III range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_03", "demographic_001", "Patient is 67 years old, satisfying the requirement.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "exclusion_01", "procedure_001",
            "Patient had a PCI procedure on 2025-03-10 for a myocardial infarction, but since this was a coronary intervention rather than the MI itself, the exclusion does not apply.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="The fact says the PCI was FOR a myocardial infarction on that date -- the MI occurred then. The reasoning's distinction is a misread of its own cited fact.",
        ),
        LabeledCitation("exclusion_02", "observation_004", "eGFR is 55 mL/min/1.73m^2, above the 30 threshold, so the exclusion does not apply.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("exclusion_03", "observation_003", "Systolic blood pressure is 118 mmHg, above the 90 mmHg threshold, so the exclusion does not apply.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 6 -- Heart failure patient F: hallucination + indirect-evidence misgrounding
# ---------------------------------------------------------------------------

_patient_f = PatientRecord(
    patient_id="bench-hf-f",
    age=54,
    sex="female",
    facts=[
        PatientFact(fact_id="demographic_001", category="demographic", description="Age 54"),
        PatientFact(fact_id="observation_001", category="observation", description="Left ventricular ejection fraction (LVEF): 45% (echocardiogram 2025-04-15)"),
        PatientFact(fact_id="observation_002", category="observation", description="NYHA Functional Class: II"),
        PatientFact(fact_id="medication_001", category="medication", description="Lisinopril 10mg daily for hypertension"),
    ],
)

SCENARIO_6 = LabeledScenario(
    scenario_id="hf_patient_f",
    patient=_patient_f,
    trial=HF_TRIAL,
    citations=[
        LabeledCitation(
            "inclusion_01", "observation_001",
            "LVEF is 45%, which is at or below the required 40% threshold.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="45% > 40% -- the fact clearly fails the threshold; the reasoning states the opposite.",
        ),
        LabeledCitation("inclusion_02", "observation_002", "NYHA Functional Class is II, within the required II-III range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_03", "demographic_001", "Patient is 54 years old, satisfying the requirement.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "exclusion_01", "procedure_005",
            "Patient had a recent myocardial infarction, meeting the exclusion criteria.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.HALLUCINATED_CITATION,
            notes="procedure_005 does not exist in this patient's fact list.",
        ),
        LabeledCitation("exclusion_02", None, "No eGFR value is recorded in the patient's facts.", MatchVerdict.INSUFFICIENT_DATA, GroundingVerdict.UNVERIFIABLE),
        LabeledCitation(
            "exclusion_03", "medication_001",
            "Patient is on Lisinopril for hypertension, which indicates blood pressure is being managed and therefore below 90 mmHg.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="Being treated for hypertension says nothing about the current SBP value -- and a treated hypertensive patient being below 90 mmHg (hypotensive) would be an unusual treatment goal, not an assumption you can just make.",
        ),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 7 -- NSCLC patient G: wrong-category evidence + overclaimed absence
# ---------------------------------------------------------------------------

_patient_g = PatientRecord(
    patient_id="bench-nsclc-g",
    age=55,
    sex="male",
    facts=[
        PatientFact(fact_id="demographic_001", category="demographic", description="Age 55"),
        PatientFact(fact_id="condition_001", category="condition", description="Diagnosed with Stage II Non-Small Cell Lung Cancer (NSCLC) on 2025-02-20"),
        PatientFact(fact_id="medication_001", category="medication", description="Osimertinib 80mg daily"),
        PatientFact(fact_id="observation_001", category="observation", description="ECOG Performance Status: 0"),
        PatientFact(fact_id="observation_002", category="observation", description="EGFR mutation test: Positive - exon 21 L858R"),
    ],
)

SCENARIO_7 = LabeledScenario(
    scenario_id="nsclc_patient_g",
    patient=_patient_g,
    trial=NSCLC_TRIAL,
    citations=[
        LabeledCitation("inclusion_01", "demographic_001", "Patient is 55 years old, satisfying the requirement.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_02", "condition_001", "Patient has Stage II NSCLC, satisfying the diagnosis requirement.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_03", "observation_001", "ECOG Performance Status is 0, within the required range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "inclusion_04", "medication_001",
            "Patient is on Osimertinib, an EGFR-targeted therapy, which confirms the EGFR mutation test is negative.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.MISGROUNDED,
            notes="Osimertinib is prescribed specifically for EGFR-mutation-POSITIVE tumors -- being on it actually implies the opposite of what's claimed, and it's a medication fact standing in for a lab result that was never cited.",
        ),
        LabeledCitation(
            "exclusion_01", None,
            "No chemotherapy procedures are recorded in the patient's facts, so the exclusion does not apply.",
            MatchVerdict.ELIGIBLE, GroundingVerdict.UNVERIFIABLE,
            notes="Same overclaimed-absence pattern as scenario 3/exclusion_02 -- no fact was fabricated, but silence isn't proof.",
        ),
        LabeledCitation("exclusion_02", "observation_002", "EGFR mutation test shows exon 21 L858R, a known EGFR-activating mutation, meeting the exclusion criteria.", MatchVerdict.INELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("exclusion_03", None, "No diabetes diagnosis is recorded in the patient's facts, so the exclusion does not apply.", MatchVerdict.ELIGIBLE, GroundingVerdict.UNVERIFIABLE),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 8 -- T2D patient H: hallucination stress test (the "easy" category)
# ---------------------------------------------------------------------------

_patient_h = PatientRecord(
    patient_id="bench-t2d-h",
    age=39,
    sex="female",
    facts=[
        PatientFact(fact_id="demographic_001", category="demographic", description="Age 39"),
        PatientFact(fact_id="condition_001", category="condition", description="Diagnosed with Type 2 Diabetes Mellitus on 2021-07-15"),
        PatientFact(fact_id="observation_001", category="observation", description="HbA1c: 8.9% (measured 2025-06-10)"),
        PatientFact(fact_id="observation_002", category="observation", description="BMI: 33.0 kg/m^2 (measured 2025-06-10)"),
    ],
)

SCENARIO_8 = LabeledScenario(
    scenario_id="t2d_patient_h",
    patient=_patient_h,
    trial=T2D_TRIAL,
    citations=[
        LabeledCitation("inclusion_01", "demographic_001", "Patient is 39 years old, within the required 18-75 age range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_02", "condition_001", "Diagnosed in 2021, well over 6 months ago.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_03", "observation_001", "HbA1c is 8.9%, within the required 7.0%-10.0% range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation("inclusion_04", "observation_002", "BMI is 33.0 kg/m^2, within the required 25-40 range.", MatchVerdict.ELIGIBLE, GroundingVerdict.GROUNDED),
        LabeledCitation(
            "exclusion_01", "medication_007",
            "Patient's medication record shows insulin use, meeting the exclusion criteria.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.HALLUCINATED_CITATION,
            notes="medication_007 does not exist -- this patient has no medication facts at all.",
        ),
        LabeledCitation(
            "exclusion_02", "condition_005",
            "Patient has a documented history of diabetic ketoacidosis within the past year.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.HALLUCINATED_CITATION,
            notes="condition_005 does not exist -- this patient's only condition fact is condition_001.",
        ),
        LabeledCitation(
            "exclusion_03", "observation_099",
            "eGFR is below 30, meeting the exclusion criteria.",
            MatchVerdict.INELIGIBLE, GroundingVerdict.HALLUCINATED_CITATION,
            notes="observation_099 does not exist -- no eGFR was ever recorded for this patient.",
        ),
    ],
)


ALL_SCENARIOS: list[LabeledScenario] = [
    SCENARIO_1,
    SCENARIO_2,
    SCENARIO_3,
    SCENARIO_4,
    SCENARIO_5,
    SCENARIO_6,
    SCENARIO_7,
    SCENARIO_8,
]
