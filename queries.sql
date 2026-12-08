-- Example queries on notes.db (table: extractions). Run with:
--   sqlite3 -header -column notes.db < queries.sql

-- 1. Most common body parts by specialty (rules + LLM extraction).
--    Procedure text is free-form, so body part is the cleaner grouping key.
SELECT medical_specialty,
       body_part,
       COUNT(*) AS notes
FROM extractions
WHERE method = 'rules_llm'
  AND body_part IS NOT NULL
GROUP BY medical_specialty, body_part
ORDER BY medical_specialty, notes DESC;

-- 2. Where do the fields come from? Share of fields filled by rules vs the LLM,
--    and LLM calls needed, by specialty.
SELECT medical_specialty,
       COUNT(*) AS notes,
       SUM(llm_called) AS llm_calls,
       ROUND(100.0 * SUM(
           (diagnosis_source = 'rules') + (procedure_source = 'rules')
         + (medications_source = 'rules') + (body_part_source = 'rules')) / (4.0 * COUNT(*)), 1)
         AS pct_fields_from_rules,
       ROUND(100.0 * SUM(
           (diagnosis_source = 'llm') + (procedure_source = 'llm')
         + (medications_source = 'llm') + (body_part_source = 'llm')) / (4.0 * COUNT(*)), 1)
         AS pct_fields_from_llm
FROM extractions
WHERE method = 'rules_llm'
GROUP BY medical_specialty
ORDER BY notes DESC;
