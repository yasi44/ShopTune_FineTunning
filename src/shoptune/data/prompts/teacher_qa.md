# Teacher Question-Answer Generation

Generate exactly three grounded customer questions from the supplied product fact block.

Return JSON only in this shape:
```json
{{"items":[
  {{"question":"...", "answer":"...", "supporting_fact_ids":["fact-id"]}},
  {{"question":"...", "answer":"...", "supporting_fact_ids":["fact-id"]}},
  {{"question":"...", "answer":"...", "supporting_fact_ids":[]}}
]}}
```

Requirements:
- Item 1 must ask a direct question answerable from one or more supplied facts.
- Item 2 must ask the same answerable information with clearly different wording.
- Item 3 must ask for information not covered by the supplied facts.
- Answerable items must use only the supplied facts and cite supporting fact IDs.
- The unanswerable item must set `answer` exactly to:
  `I don't have that information for this product.`
- The unanswerable item must have an empty `supporting_fact_ids` list.
- Target an overall unanswerable ratio of {unanswerable_ratio:.1%}.
- Do not invent facts, restate the fact block, or add text outside the JSON.

Product ID: {product_id}

Fact block:
{facts_json}
