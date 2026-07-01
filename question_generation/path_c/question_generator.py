"""
question_generator.py
=====================
Clean inference module for the AKT + FLAN-T5 system.
Generates ONLY the question text — no options, no answer, no explanation.

Usage:
    from path_c.question_generator import QuestionGenerator

    qg = QuestionGenerator()
    question = qg.generate("Division Fractions", chunk_text)
    print(question)
    # → "What is 2/3 divided by 1/4? Express your answer as a fraction in lowest terms."
"""

import re
from pathlib import Path

import torch
from transformers import T5ForConditionalGeneration, AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HF_MODEL  = "Abdelrahman234013/flan-t5-math-qg-v3"

# Skills that use visual/open-ended format
VISUAL_SKILLS = {
    "Angles on Parallel Lines Cut by a Transversal", "Box and Whisker",
    "Circle Graph", "Congruence", "Histogram as Table or Graph",
    "Interior Angles Figures with More than 3 Sides", "Interior Angles Triangle",
    "Nets of 3D Figures", "Number Line", "Reading a Ruler or Scale",
    "Scale Factor", "Scatter Plot", "Stem and Leaf Plot", "Table", "Venn Diagram",
}


def _extract_question(text: str) -> str:
    """
    Pull just the question text from whatever the model generated.
    Works whether the model output a full MCQ, open-ended, or bare text.
    """
    # Remove "Question:" label
    text = re.sub(r"^Question:\s*", "", text.strip())

    # Cut off at first option marker or Answer:/Explanation:
    text = re.split(r"\s+A\)\s|\s+Answer:\s|\s+Explanation:\s", text)[0]

    # Remove trailing punctuation artifacts
    text = text.strip().rstrip("|").strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────

class QuestionGenerator:
    """
    Lightweight wrapper around FLAN-T5-Large fine-tuned for math QG.
    Loads the model once and exposes a simple generate() method.
    """

    def __init__(self, model_id: str = HF_MODEL, device=None):
        self.device = device or DEVICE
        print(f"Loading tokenizer ...")
        self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
        print(f"Loading model ({model_id}) ...")
        self.model = T5ForConditionalGeneration.from_pretrained(model_id).to(self.device)
        self.model.eval()
        print("  Ready.\n")

    def generate(self, skill_name: str, chunk_text: str,
                 max_new_tokens: int = 128) -> str:
        """
        Generate a single question for the given skill and context chunk.

        Parameters
        ----------
        skill_name   : e.g. "Division Fractions"
        chunk_text   : textbook passage relevant to the skill (max ~800 chars)
        max_new_tokens: how long the raw output can be (trimmed to question only)

        Returns
        -------
        str — just the question, no options, no answer, no explanation.
        """
        skill_type = "visual" if skill_name in VISUAL_SKILLS else "calculation"

        if skill_type == "calculation":
            prompt = (
                f"Topic: {skill_name}\n"
                f"Context: {chunk_text[:800]}\n"
                "Generate one math question. "
                "Use specific numbers from the context. "
                "Do not include any answer or options.\n"
                "Question:"
            )
        else:
            prompt = (
                f"Topic: {skill_name}\n"
                f"Context: {chunk_text[:800]}\n"
                "Generate one open-ended math question using text-based data. "
                "Do not include any answer.\n"
                "Question:"
            )

        enc = self.tokenizer(
            prompt, max_length=512, truncation=True, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                length_penalty=1.2,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )

        raw      = self.tokenizer.decode(out[0], skip_special_tokens=True)
        question = _extract_question(raw)
        return question

    def generate_batch(self, skill_name: str, chunk_text: str,
                       n: int = 3) -> list:
        """
        Generate n diverse questions for the same skill/chunk.
        Returns a list of question strings.
        """
        enc = self.tokenizer(
            self._make_prompt(skill_name, chunk_text),
            max_length=512, truncation=True, return_tensors="pt"
        ).to(self.device)

        questions = set()

        # One beam-search (best quality)
        with torch.no_grad():
            out = self.model.generate(
                enc.input_ids, attention_mask=enc.attention_mask,
                max_new_tokens=128, num_beams=4,
                length_penalty=1.2, no_repeat_ngram_size=3, early_stopping=True,
            )
        questions.add(_extract_question(
            self.tokenizer.decode(out[0], skip_special_tokens=True)
        ))

        # Sampling runs for variety
        for _ in range(n - 1):
            with torch.no_grad():
                out = self.model.generate(
                    enc.input_ids, attention_mask=enc.attention_mask,
                    max_new_tokens=128, do_sample=True,
                    temperature=0.8, top_p=0.9, no_repeat_ngram_size=3,
                )
            q = _extract_question(
                self.tokenizer.decode(out[0], skip_special_tokens=True)
            )
            if len(q) > 15:
                questions.add(q)

        return [q for q in questions if len(q) > 15]

    def _make_prompt(self, skill_name, chunk_text):
        skill_type = "visual" if skill_name in VISUAL_SKILLS else "calculation"
        if skill_type == "calculation":
            return (
                f"Topic: {skill_name}\n"
                f"Context: {chunk_text[:800]}\n"
                "Generate one math question. Do not include any answer.\n"
                "Question:"
            )
        return (
            f"Topic: {skill_name}\n"
            f"Context: {chunk_text[:800]}\n"
            "Generate one open-ended math question. Do not include any answer.\n"
            "Question:"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    qg = QuestionGenerator()

    test_cases = [
        ("Division Fractions",
         "To divide fractions, multiply the first fraction by the reciprocal of the second. "
         "For example, 2/3 divided by 1/4 equals 2/3 times 4/1 equals 8/3."),
        ("Mean",
         "The mean is the sum of all values divided by the count. "
         "For the data set 4, 7, 13, 2, the mean is (4+7+13+2)/4 = 26/4 = 6.5"),
        ("Box and Whisker",
         "A box-and-whisker plot shows the median, quartiles, and extremes of a data set. "
         "Data: 12, 15, 18, 22, 25, 28, 30. Median=22, Q1=15, Q3=28."),
    ]

    print("=" * 60)
    for skill, context in test_cases:
        q = qg.generate(skill, context)
        print(f"Skill   : {skill}")
        print(f"Question: {q}")
        print()
