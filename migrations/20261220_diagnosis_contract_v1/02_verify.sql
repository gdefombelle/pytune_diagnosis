\set ON_ERROR_STOP on
BEGIN READ ONLY;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
-- Limiter toutes les modifications au schéma courant.
SELECT pg_catalog.set_config('search_path', format('%I, pg_temp', current_schema()), true) AS chemin \gset
SELECT to_regclass('pytune_schema_migrations') IS NOT NULL AS suivi_existe \gset
\set appliquee false
\if :suivi_existe
SELECT EXISTS (SELECT FROM pytune_schema_migrations WHERE id = '20261220_diagnosis_contract_v1') AS appliquee \gset
\endif

-- Lire les nouvelles colonnes par nom pour pouvoir signaler leur absence.
WITH attendues(relation, noms) AS (VALUES
    ('diagnosis_session', ARRAY['uuid','reference','schema_version']),
    ('diagnosis_note', ARRAY['take','is_active','schema_version','captured_at','reference','expected_freq_hz',
                             'b_fit','partials_v1','analysis_version','engine','mic_stream_id','debug']),
    ('diagnosis_tuning_profile', ARRAY['id','session_id','schema_version','computed_at','algorithm_name',
                                       'algorithm_version','params_hash','quality_level','is_current','profile'])
), index_attendus(relation, nom, unique_requis, partiel) AS (VALUES
    ('diagnosis_session','diagnosis_session_uuid_uq',true,false),
    ('diagnosis_note','diagnosis_note_take_uq',true,false),
    ('diagnosis_note','diagnosis_note_active_uq',true,true),
    ('diagnosis_tuning_profile','diagnosis_profile_current_uq',true,true),
    ('diagnosis_tuning_profile','diagnosis_profile_computed_idx',false,false)
), controles(libelle, valide) AS (
    SELECT 'Colonnes de ' || relation, NOT EXISTS (
        SELECT FROM unnest(noms) AS x(nom) WHERE NOT EXISTS (
            SELECT FROM pg_attribute WHERE attrelid = to_regclass(relation)
              AND attname = x.nom AND NOT attisdropped
        )
    ) FROM attendues
    UNION ALL SELECT 'Index ' || nom, EXISTS (
        SELECT FROM pg_index WHERE indexrelid = to_regclass(nom) AND indrelid = to_regclass(relation)
        AND indisvalid AND indisunique = unique_requis AND (indpred IS NOT NULL) = partiel
    ) FROM index_attendus
    UNION ALL SELECT 'Déclencheur actif', EXISTS (
        SELECT FROM pg_trigger WHERE tgrelid = 'diagnosis_note'::regclass
        AND tgname = 'diagnosis_note_assign_take' AND tgenabled IN ('O','A')
        AND tgfoid = to_regprocedure('diagnosis_note_assign_take()')
    )
    UNION ALL SELECT 'Table des profils', EXISTS (
        SELECT FROM pg_class WHERE oid = to_regclass('diagnosis_tuning_profile') AND relkind = 'r'
    )
    UNION ALL SELECT 'Numéros de prise renseignés', NOT EXISTS (
        SELECT FROM diagnosis_note n WHERE to_jsonb(n)->>'take' IS NULL
    )
    UNION ALL SELECT 'Une seule prise active par couple', NOT EXISTS (
        SELECT FROM diagnosis_note n GROUP BY session_id, midi
        HAVING count(*) FILTER (WHERE to_jsonb(n)->>'is_active' = 'true') <> 1
    )
    UNION ALL SELECT 'UUID de session renseignés', NOT EXISTS (
        SELECT FROM diagnosis_session s WHERE to_jsonb(s)->>'uuid' IS NULL
    )
    UNION ALL SELECT 'A4 des références de session et de note entre 400 et 480 Hz', NOT EXISTS (
        SELECT FROM (
            SELECT to_jsonb(s)->'reference'->'a4_hz' AS hz FROM diagnosis_session s
            UNION ALL SELECT to_jsonb(n)->'reference'->'a4_hz' FROM diagnosis_note n
        ) a4 WHERE (jsonb_typeof(hz) = 'number' AND hz BETWEEN '400'::jsonb AND '480'::jsonb) IS NOT TRUE
    )
    UNION ALL SELECT 'Migration enregistrée', :'appliquee'::boolean
)
SELECT libelle, CASE WHEN valide THEN 'OK' ELSE 'ÉCHEC' END AS resultat FROM controles ORDER BY libelle;
ROLLBACK;
