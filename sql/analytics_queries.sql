-- ============================================================================
-- Reusable PostgreSQL Analytics Queries — India Voter Sentiment Engine
-- Works directly against sql/schema_postgres.sql
-- ============================================================================

-- 1. Executive KPIs (weighted & unweighted)
SELECT
    COUNT(*) AS total_respondents,
    ROUND(100.0 * AVG(is_swing_voter), 2) AS swing_voter_pct_unweighted,
    ROUND(
        100.0 * SUM(is_swing_voter * survey_weight) / NULLIF(SUM(survey_weight), 0),
        2
    ) AS swing_voter_pct_weighted,
    COUNT(DISTINCT region_id) AS regions_covered
FROM respondents
WHERE is_swing_voter IS NOT NULL;

-- 2. Party Preference Share by Indian Geographic Zone
SELECT
    reg.zone,
    p.party_code,
    COUNT(*) AS respondents,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY reg.zone), 2) AS pct_within_zone
FROM respondents r
JOIN regions reg ON r.region_id = reg.region_id
JOIN parties p   ON r.party_id  = p.party_id
GROUP BY reg.zone, p.party_code
ORDER BY reg.zone, pct_within_zone DESC;

-- 3. Urban vs Rural Swing Voter Rate & Economic Hardship Gap
SELECT
    reg.urban_rural_type,
    COUNT(*) AS respondents,
    ROUND(100.0 * AVG(r.is_swing_voter), 2) AS swing_pct,
    ROUND(AVG(CASE WHEN q.question_code = 'Q_POV_FOOD' THEN res.sentiment_score END), 3) AS avg_food_security_score,
    ROUND(AVG(CASE WHEN q.question_code = 'Q_POV_HEALTH' THEN res.sentiment_score END), 3) AS avg_health_security_score,
    ROUND(AVG(CASE WHEN q.question_code = 'Q_POV_HOUSING' THEN res.sentiment_score END), 3) AS avg_housing_security_score
FROM respondents r
JOIN regions reg   ON r.region_id = reg.region_id
JOIN responses res ON r.respondent_id = res.respondent_id
JOIN questions q   ON res.question_id = q.question_id
WHERE r.is_swing_voter IS NOT NULL
GROUP BY reg.urban_rural_type
ORDER BY swing_pct DESC;

-- 4. Issue Sentiment Ranking by Age Group & Income Bracket (Window Function)
WITH issue_scores AS (
    SELECT
        r.age_group,
        r.income_bracket,
        q.question_code,
        q.category,
        ROUND(AVG(res.sentiment_score)::numeric, 3) AS avg_sentiment,
        COUNT(*) AS responses_n
    FROM responses res
    JOIN respondents r ON res.respondent_id = r.respondent_id
    JOIN questions q   ON res.question_id   = q.question_id
    WHERE res.sentiment_score IS NOT NULL
    GROUP BY r.age_group, r.income_bracket, q.question_code, q.category
)
SELECT
    *,
    RANK() OVER (PARTITION BY age_group, income_bracket ORDER BY avg_sentiment ASC) AS concern_rank
FROM issue_scores
ORDER BY age_group, income_bracket, concern_rank;

-- 5. Data Quality Audit — Missingness Rate by Question
SELECT
    q.question_code,
    q.category,
    COUNT(*) AS total_rows,
    SUM(res.is_missing_flag) AS missing_or_refused,
    ROUND(100.0 * AVG(res.is_missing_flag), 2) AS missing_pct
FROM responses res
JOIN questions q ON res.question_id = q.question_id
GROUP BY q.question_code, q.category
ORDER BY missing_pct DESC;
