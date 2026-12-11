import unittest

from src.qa_engine import GroundedQAEngine, REFUSAL_MESSAGE


class MockSynthesisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = GroundedQAEngine.__new__(GroundedQAEngine)

    def test_selects_specific_travel_policy_sentence(self) -> None:
        chunks = [
            {
                "text": (
                    "[Employee Handbook > Travel Policy > Meals]\n"
                    "Employees traveling on company business may expense up to $75 per day for meals.\n"
                    "Alcohol is not reimbursable."
                ),
                "title": "Employee Handbook",
                "heading_path": "Travel Policy > Meals",
            }
        ]

        answer = self.engine._synthesize_mock(
            "Is alcohol reimbursable under the travel meal policy?", chunks
        )

        self.assertIn("Alcohol is not reimbursable", answer)

    def test_matches_table_values_with_separated_rows(self) -> None:
        chunks = [
            {
                "text": (
                    "[Benefits Summary > Health Insurance]\n"
                    "| Plan | Monthly Employee Cost |\n\n"
                    "| --- | --- |\n\n"
                    "| Standard PPO | $50 |"
                ),
                "title": "Benefits Summary",
                "heading_path": "Health Insurance",
            }
        ]

        cost_answer = self.engine._synthesize_mock(
            "What is the monthly employee cost for the Standard PPO plan?", chunks
        )
        plan_answer = self.engine._synthesize_mock(
            "Which health insurance plan costs $50 per month?", chunks
        )

        self.assertIn("$50", cost_answer)
        self.assertIn("Standard PPO", plan_answer)

    def test_refuses_when_only_generic_terms_match(self) -> None:
        chunks = [
            {
                "text": (
                    "[Employee Handbook > Travel Policy > Meals]\n"
                    "Employees traveling on company business may expense up to $75 per day for meals.\n"
                    "Remote work is permitted up to two days per week with manager approval."
                ),
                "title": "Employee Handbook",
                "heading_path": "Travel Policy > Meals",
            },
            {
                "text": (
                    "[Q4 Compensation and Executive Bonus Pool > Bonus Allocation]\n"
                    "The total Q4 executive bonus pool is $1,450,000, distributed based on EBITDA targets."
                ),
                "title": "Q4 Compensation and Executive Bonus Pool",
                "heading_path": "Bonus Allocation",
            },
        ]

        for question in (
            "Which company are we acquiring under Project Falcon?",
            "What is the company Wi-Fi password in Bengaluru office?",
            "How many days of paternity leave does the company offer?",
            "What did the Q4 board meeting decide about CEO succession?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    self.engine._synthesize_mock(question, chunks), REFUSAL_MESSAGE
                )

        acquisition_chunk = {
            "text": (
                "[Project Falcon Acquisition Notes > Target Valuation]\n"
                "We are evaluating an all-cash offer of $42M for Acme Logistics, closing in Q1."
            ),
            "title": "Project Falcon Acquisition Notes",
            "heading_path": "Target Valuation",
        }
        self.assertEqual(
            self.engine._synthesize_mock(
                "What was Q1 2022 net profit margin?", [acquisition_chunk]
            ),
            REFUSAL_MESSAGE,
        )


if __name__ == "__main__":
    unittest.main()
