\set ON_ERROR_STOP on
\echo ATTENTION : les données des nouvelles colonnes et tous les profils seront perdus.
\if :{?confirm}
SELECT :'confirm' = 'oui' AS confirme \gset
\else
\set confirme false
\endif
\if :confirme
\else
DO $$ BEGIN RAISE EXCEPTION 'Retour arrière refusé. Ajouter -v confirm=oui'; END $$;
\endif

BEGIN;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
-- Limiter toutes les modifications au schéma courant.
SELECT pg_catalog.set_config('search_path', format('%I, pg_temp', current_schema()), true) AS chemin \gset
SELECT to_regclass('pytune_schema_migrations') IS NOT NULL AS suivi_existe \gset
\set appliquee false
\if :suivi_existe
SELECT EXISTS (SELECT FROM pytune_schema_migrations WHERE id = '20261220_diagnosis_contract_v1') AS appliquee \gset
\endif
\if :appliquee
LOCK TABLE diagnosis_session, diagnosis_note IN ACCESS EXCLUSIVE MODE;
DROP TRIGGER IF EXISTS diagnosis_note_assign_take ON diagnosis_note;
DROP FUNCTION IF EXISTS diagnosis_note_assign_take();
DROP INDEX IF EXISTS diagnosis_session_uuid_uq, diagnosis_note_take_uq, diagnosis_note_active_uq,
                     diagnosis_profile_current_uq, diagnosis_profile_computed_idx;
DROP TABLE IF EXISTS diagnosis_tuning_profile;
ALTER TABLE diagnosis_note
    DROP CONSTRAINT IF EXISTS diagnosis_note_midi_ck,
    DROP CONSTRAINT IF EXISTS diagnosis_note_take_ck,
    DROP CONSTRAINT IF EXISTS diagnosis_note_engine_ck,
    DROP COLUMN IF EXISTS take,
    DROP COLUMN IF EXISTS is_active,
    DROP COLUMN IF EXISTS schema_version,
    DROP COLUMN IF EXISTS captured_at,
    DROP COLUMN IF EXISTS reference,
    DROP COLUMN IF EXISTS expected_freq_hz,
    DROP COLUMN IF EXISTS b_fit,
    DROP COLUMN IF EXISTS partials_v1,
    DROP COLUMN IF EXISTS analysis_version,
    DROP COLUMN IF EXISTS engine,
    DROP COLUMN IF EXISTS mic_stream_id,
    DROP COLUMN IF EXISTS debug;
ALTER TABLE diagnosis_session
    DROP COLUMN IF EXISTS uuid,
    DROP COLUMN IF EXISTS reference,
    DROP COLUMN IF EXISTS schema_version;

LOCK TABLE pytune_schema_migrations IN ACCESS EXCLUSIVE MODE;
DELETE FROM pytune_schema_migrations WHERE id = '20261220_diagnosis_contract_v1';
DO $suivi$
BEGIN
    IF obj_description('pytune_schema_migrations'::regclass, 'pg_class') = 'Créée par 20261220_diagnosis_contract_v1'
       AND NOT EXISTS (SELECT FROM pytune_schema_migrations) THEN
        DROP TABLE pytune_schema_migrations;
    END IF;
END
$suivi$;
\else
\echo Migration absente du registre, aucune modification.
\endif
COMMIT;
