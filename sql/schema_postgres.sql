-- ============================================================================
-- India Public Opinion & Voter Sentiment Analytics Engine
-- PostgreSQL Normalized Schema (3NF) — Matches docs/er_diagram.md
-- ============================================================================

DROP VIEW IF EXISTS vw_voter_analytics;
DROP TABLE IF EXISTS responses;
DROP TABLE IF EXISTS respondents;
DROP TABLE IF EXISTS questions;
DROP TABLE IF EXISTS parties;
DROP TABLE IF EXISTS regions;

-- 1. Regions Dimension (States / Union Territories + Urban/Rural Tier)
CREATE TABLE regions (
    region_id         INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    state_ut          TEXT NOT NULL,
    zone              TEXT NOT NULL CHECK (zone IN ('North', 'South', 'East', 'West', 'Central', 'Northeast', 'Unknown')),
    urban_rural_type  TEXT NOT NULL CHECK (urban_rural_type IN ('Urban', 'Semi-Urban', 'Rural', 'Unknown')),
    population_weight INTEGER,
    UNIQUE (state_ut, urban_rural_type)
);

-- 2. Parties Dimension
CREATE TABLE parties (
    party_id    INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    party_code  TEXT NOT NULL UNIQUE,
    party_name  TEXT NOT NULL,
    alliance    TEXT NOT NULL CHECK (alliance IN ('NDA', 'INDIA', 'Other', 'None'))
);

-- 3. Questions Dimension
CREATE TABLE questions (
    question_id    INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    question_code  TEXT NOT NULL UNIQUE,
    category       TEXT NOT NULL,
    question_text  TEXT NOT NULL,
    scale_type     TEXT NOT NULL
);

-- 4. Respondents Table
CREATE TABLE respondents (
    respondent_id     BIGINT PRIMARY KEY,
    region_id         INTEGER NOT NULL REFERENCES regions(region_id),
    party_id          INTEGER REFERENCES parties(party_id),
    age               SMALLINT CHECK (age IS NULL OR (age BETWEEN 18 AND 99)),
    age_group         TEXT,
    gender            TEXT,
    income_bracket    TEXT,
    education_level   TEXT,
    religion_group    TEXT,
    caste_category    TEXT,
    survey_wave_date  DATE,
    language          TEXT,
    survey_weight     DOUBLE PRECISION DEFAULT 1.0,
    is_swing_voter    SMALLINT CHECK (is_swing_voter IS NULL OR is_swing_voter IN (0, 1))
);

-- 5. Responses Fact Table
CREATE TABLE responses (
    response_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    respondent_id    BIGINT NOT NULL REFERENCES respondents(respondent_id) ON DELETE CASCADE,
    question_id      INTEGER NOT NULL REFERENCES questions(question_id),
    response_value   TEXT,
    sentiment_score  SMALLINT,
    is_missing_flag  SMALLINT NOT NULL DEFAULT 0 CHECK (is_missing_flag IN (0, 1))
);

-- ============================================================================
-- Performance Indexes
-- ============================================================================
CREATE INDEX idx_respondents_region       ON respondents(region_id);
CREATE INDEX idx_respondents_party        ON respondents(party_id);
CREATE INDEX idx_respondents_wave         ON respondents(survey_wave_date);
CREATE INDEX idx_respondents_demographics ON respondents(age_group, income_bracket, gender);
CREATE INDEX idx_responses_respondent     ON responses(respondent_id);
CREATE INDEX idx_responses_question       ON responses(question_id);

-- ============================================================================
-- Analytics View (Ready for Streamlit, SQL KPIs, Excel & Power BI)
-- ============================================================================
CREATE VIEW vw_voter_analytics AS
SELECT
    r.respondent_id,
    r.survey_wave_date,
    reg.state_ut,
    reg.zone,
    reg.urban_rural_type,
    p.party_code,
    p.party_name,
    p.alliance,
    r.age,
    r.age_group,
    r.gender,
    r.income_bracket,
    r.education_level,
    r.religion_group,
    r.caste_category,
    r.language,
    r.survey_weight,
    r.is_swing_voter,
    q.question_code,
    q.category AS question_category,
    res.response_value,
    res.sentiment_score,
    res.is_missing_flag
FROM responses res
JOIN respondents r   ON res.respondent_id = r.respondent_id
JOIN regions reg     ON r.region_id = reg.region_id
LEFT JOIN parties p  ON r.party_id = p.party_id
JOIN questions q     ON res.question_id = q.question_id;
