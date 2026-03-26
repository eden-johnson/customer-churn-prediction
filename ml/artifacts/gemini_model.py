"""
Gemini inference wrapper for churn analysis.
"""

import json
import os
import re
from collections import Counter
from typing import Optional

import google.generativeai as genai


CHURN_ANALYST_SYSTEM_PROMPT = """
You are ChurnIQ, an expert customer retention analyst AI.

Return valid JSON only.
Do not return markdown.
Do not wrap the response in code fences.
Be specific to the provided customer data.

Risk levels:
- LOW: below 30%
- MEDIUM: 30% to below 60%
- HIGH: 60% to below 80%
- CRITICAL: 80% and above

Use this schema:
{
  "customer_id": "string",
  "risk_level": "LOW|MEDIUM|HIGH|CRITICAL",
  "churn_probability_pct": 0,
  "confidence_interval": {"lower": 0, "upper": 0},
  "risk_summary": "string",
  "top_churn_drivers": [
    {"factor": "string", "impact": "HIGH|MEDIUM|LOW", "value": "string", "explanation": "string"}
  ],
  "retention_actions": [
    {"priority": "P1|P2|P3", "action": "string", "expected_impact": "string", "timeline": "string"}
  ],
  "customer_segment": "string",
  "ltv_risk_usd": 0,
  "next_review_days": 0
}
"""


FEW_SHOT_EXAMPLES = [
    {
        "role": "user",
        "parts": ["""Analyze this customer:
{
  "customer_id": "CUST_00142",
  "churn_probability": 0.82,
  "model": "ensemble",
  "features": {
    "tenure_months": 3,
    "monthly_charges": 89.5,
    "num_support_calls": 8,
    "satisfaction_score": 2,
    "contract_type": "Month-to-Month",
    "payment_method": "Electronic Check",
    "num_products": 1
  },
  "top_feature_importances": ["satisfaction_score", "num_support_calls", "contract_type"]
}"""],
    },
    {
        "role": "model",
        "parts": [json.dumps(
            {
                "customer_id": "CUST_00142",
                "risk_level": "CRITICAL",
                "churn_probability_pct": 82,
                "confidence_interval": {"lower": 77, "upper": 87},
                "risk_summary": "This customer is in critical churn territory due to very low satisfaction, heavy support usage, and a flexible month-to-month contract.",
                "top_churn_drivers": [
                    {
                        "factor": "Satisfaction Score",
                        "impact": "HIGH",
                        "value": "2/10",
                        "explanation": "Very low satisfaction is a strong indicator of near-term churn.",
                    },
                    {
                        "factor": "Support Call Volume",
                        "impact": "HIGH",
                        "value": "8 calls / 3 months",
                        "explanation": "Repeated support contacts suggest unresolved pain points.",
                    },
                    {
                        "factor": "Contract Type",
                        "impact": "MEDIUM",
                        "value": "Month-to-Month",
                        "explanation": "Short commitment windows make it easier to leave quickly.",
                    },
                ],
                "retention_actions": [
                    {
                        "priority": "P1",
                        "action": "Escalate to a senior success manager within 24 hours.",
                        "expected_impact": "Improves recovery odds by addressing active issues quickly.",
                        "timeline": "24 hours",
                    },
                    {
                        "priority": "P1",
                        "action": "Offer a plan upgrade or retention incentive tied to a longer contract.",
                        "expected_impact": "Can reduce short-term switching risk.",
                        "timeline": "During outreach",
                    },
                    {
                        "priority": "P2",
                        "action": "Review recent support interactions for recurring service issues.",
                        "expected_impact": "Helps remove root-cause friction.",
                        "timeline": "48 hours",
                    },
                ],
                "customer_segment": "At-Risk New Customer",
                "ltv_risk_usd": 3222,
                "next_review_days": 3,
            },
            indent=2,
        )],
    },
]


class GeminiChurnAnalyst:
    DEFAULT_MODEL = "gemini-2.5-flash"
    GENERATION_CONFIG = {
        "temperature": 0.2,
        "top_p": 0.85,
        "top_k": 40,
        "max_output_tokens": 1500,
        "response_mime_type": "application/json",
    }

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not key:
            raise ValueError("GEMINI_API_KEY is not set. Export it or pass api_key=...")

        genai.configure(api_key=key)
        self.model = genai.GenerativeModel(
            model_name=model_name or self.DEFAULT_MODEL,
            system_instruction=CHURN_ANALYST_SYSTEM_PROMPT,
            generation_config=self.GENERATION_CONFIG,
        )
        self._few_shot_history = FEW_SHOT_EXAMPLES.copy()

    def _build_prompt(self, prediction: dict) -> str:
        return (
            "Analyze this customer and return valid JSON only. "
            "Do not include markdown, headings, or explanations outside the JSON object.\n"
            f"{json.dumps(prediction, indent=2)}"
        )

    def _clean_response_text(self, raw: str) -> str:
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        return raw.strip()

    def _extract_json_candidate(self, raw: str) -> str:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            return raw[start:end + 1]
        return raw

    def _parse_json_response(self, raw: str) -> dict:
        cleaned = self._clean_response_text(raw)
        candidate = self._extract_json_candidate(cleaned)
        return json.loads(candidate)

    def _repair_json_response(self, raw: str) -> dict:
        repair_prompt = (
            "Convert the following into valid JSON only. "
            "Return one JSON object, keep the same meaning, and do not add markdown.\n\n"
            f"{raw}"
        )
        repaired = self.model.generate_content(repair_prompt)
        return self._parse_json_response(repaired.text)

    def analyze(self, prediction: dict) -> dict:
        prompt = self._build_prompt(prediction)
        chat = self.model.start_chat(history=self._few_shot_history)
        response = chat.send_message(prompt)
        raw = response.text.strip()

        try:
            return self._parse_json_response(raw)
        except json.JSONDecodeError:
            return self._repair_json_response(raw)

    def batch_analyze(self, predictions: list[dict]) -> list[dict]:
        return [self.analyze(prediction) for prediction in predictions]

    def generate_retention_report(self, analyses: list[dict]) -> str:
        critical = [analysis for analysis in analyses if analysis.get("risk_level") in ("CRITICAL", "HIGH")]
        total_ltv_risk = sum(analysis.get("ltv_risk_usd", 0) for analysis in critical)

        summary_prompt = f"""
You are ChurnIQ. Generate a concise executive retention report in at most 3 paragraphs.

Data:
- Total customers analyzed: {len(analyses)}
- High/Critical risk: {len(critical)} ({len(critical) / max(len(analyses), 1) * 100:.0f}%)
- Total LTV at risk: ${total_ltv_risk:,.0f}
- Top churn drivers across cohort: {self._extract_common_drivers(analyses)}

End with 3 board-level recommendations.
"""
        chat = self.model.start_chat()
        response = chat.send_message(summary_prompt)
        return response.text

    def _extract_common_drivers(self, analyses: list[dict]) -> list[str]:
        drivers = []
        for analysis in analyses:
            for driver in analysis.get("top_churn_drivers", []):
                drivers.append(driver.get("factor", ""))
        return [driver for driver, _ in Counter(drivers).most_common(3)]


def get_gemini_analyst(api_key: Optional[str] = None) -> GeminiChurnAnalyst:
    return GeminiChurnAnalyst(api_key=api_key)


if __name__ == "__main__":
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY env var to test.")
    else:
        analyst = get_gemini_analyst(api_key)
        sample = {
            "customer_id": "CUST_00999",
            "churn_probability": 0.67,
            "model": "ensemble",
            "features": {
                "tenure_months": 14,
                "monthly_charges": 72.0,
                "num_support_calls": 4,
                "satisfaction_score": 5,
                "contract_type": "Month-to-Month",
                "payment_method": "Electronic Check",
                "num_products": 2,
            },
            "top_feature_importances": ["contract_type", "satisfaction_score", "tenure_months"],
        }
        result = analyst.analyze(sample)
        print(json.dumps(result, indent=2))
