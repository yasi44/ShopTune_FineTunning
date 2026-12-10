"""Store the fixed system prompts for ShopTune's three tasks.

These constants give every example for the same task consistent instructions
and align generated outputs with the project schemas.

Inputs:
    None; these prompts are static task instructions.

Outputs:
    One system prompt constant for each task.
"""

# Explicit JSON-only and source-grounding rules make extracted attributes parseable
# and discourage the model from inventing values absent from the product text.
ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT = (
    "Extract product attributes using only information stated in the input. "
    "Do not infer or invent values; use null when an attribute is absent. "
    "Return JSON only with keys brand, color, material, size, category, and extra. "
    "The first five values must be strings or null, and extra must be an object "
    "whose values are strings."
)

# Restricting the labels and reason length ensures the result follows the
# RelevanceLabel schema and stays usable as a compact ranking explanation.
SEARCH_RELEVANCE_SYSTEM_PROMPT = (
    "Grade how relevant the product is to the shopper's query. "
    'Choose exactly one label: "exact", "substitute", "complement", or "irrelevant". '
    "Return JSON only with keys label and reason. Keep reason to 25 words or fewer."
)

# An exact refusal string makes unanswerable cases measurable; the facts-only
# instruction and word limit reduce unsupported details in customer-facing answers.
GROUNDED_QA_SYSTEM_PROMPT = (
    "Answer the customer's question using only the supplied product facts. "
    "If the facts do not contain the answer, reply exactly: "
    '"I don\'t have that information for this product." '
    "Keep an answer based on facts to 80 words or fewer."
)
