BEGIN READ ONLY;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

SELECT version() AS version_postgresql, current_schema() AS schema_courant,
       current_setting('search_path') AS search_path,
       to_regprocedure('gen_random_uuid()') IS NOT NULL AS gen_random_uuid_disponible;

SELECT table_name, column_name, data_type, is_nullable, column_default
FROM information_schema.columns
WHERE table_schema = current_schema() AND table_name IN ('diagnosis_session','diagnosis_note')
ORDER BY table_name, ordinal_position;

SELECT conrelid::regclass AS relation, conname, pg_get_constraintdef(oid) AS definition,
       convalidated AS validee
FROM pg_constraint
WHERE conrelid IN ('diagnosis_session'::regclass, 'diagnosis_note'::regclass)
ORDER BY 1, 2;

SELECT tablename, indexname, indexdef
FROM pg_indexes
WHERE schemaname = current_schema() AND tablename IN ('diagnosis_session','diagnosis_note')
ORDER BY 1, 2;

SELECT tgrelid::regclass AS relation, tgname, tgenabled, pg_get_triggerdef(oid) AS definition
FROM pg_trigger
WHERE tgrelid IN ('diagnosis_session'::regclass, 'diagnosis_note'::regclass)
  AND NOT tgisinternal
ORDER BY 1, 2;

SELECT (SELECT count(*) FROM diagnosis_session) AS sessions,
       (SELECT count(*) FROM diagnosis_note) AS notes;

SELECT count(*) FILTER (WHERE n > 1) AS couples_en_double, coalesce(max(n), 0) AS max_prises
FROM (SELECT count(*) AS n FROM diagnosis_note GROUP BY session_id, midi) prises;

SELECT count(*) FILTER (WHERE midi NOT BETWEEN 21 AND 108) AS midi_hors_plage,
       count(*) FILTER (WHERE midi IS NULL) AS midi_null,
       count(*) FILTER (WHERE (midi BETWEEN 21 AND 108) IS NOT TRUE) AS midi_a_corriger
FROM diagnosis_note;

SELECT data->>'selected_a4_mode' AS mode_a4, count(*) AS sessions
FROM diagnosis_session GROUP BY 1 ORDER BY 1;

-- Les bornes de longueur et d'exposant protègent aussi le cast des débordements.
WITH valeurs AS (
    SELECT btrim(data->>'selected_a4_hz') AS raw,
           data->'reference' IS NOT NULL AS a_une_reference
    FROM diagnosis_session
), mesures AS (
    SELECT *, CASE WHEN length(raw) <= 1024
                   AND raw ~ '^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]{1,3})?$'
              THEN raw::numeric END AS hz
    FROM valeurs
)
SELECT min(hz) AS a4_min, max(hz) AS a4_max,
       count(*) FILTER (WHERE raw IS NOT NULL AND hz IS NULL) AS a4_non_numeriques,
       count(*) FILTER (WHERE a_une_reference) AS sessions_avec_cle_reference
FROM mesures;

SELECT CASE WHEN EXISTS (
    SELECT FROM information_schema.columns
    WHERE table_schema = current_schema() AND table_name = 'diagnosis_note' AND column_name = 'take'
) THEN 'oui' ELSE 'non' END AS migration_deja_appliquee;

ROLLBACK;
