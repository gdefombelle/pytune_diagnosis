\set ON_ERROR_STOP on
BEGIN;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
-- Limiter toutes les modifications au schéma courant.
SELECT pg_catalog.set_config('search_path', format('%I, pg_temp', current_schema()), true) AS chemin \gset
SET LOCAL TIME ZONE 'UTC';

DO $pre$
DECLARE
    col record;
    typ regtype;
BEGIN
    IF current_setting('server_version_num')::int < 130000
       OR to_regprocedure('pg_catalog.gen_random_uuid()') IS NULL THEN
        RAISE EXCEPTION 'PostgreSQL 13 ou supérieur avec gen_random_uuid() est nécessaire';
    END IF;
    IF to_regclass('diagnosis_session') IS NULL OR to_regclass('diagnosis_note') IS NULL THEN
        RAISE EXCEPTION 'Tables diagnosis_session et diagnosis_note requises dans %', current_schema();
    END IF;
    -- Même ordre pour les deux verrous. Aucun écrivain entre la reprise et les index.
    LOCK TABLE diagnosis_session, diagnosis_note IN ACCESS EXCLUSIVE MODE;
    FOR col IN SELECT * FROM (VALUES
        ('diagnosis_session', 'id',         ARRAY['smallint','integer','bigint']),
        ('diagnosis_session', 'data',       ARRAY['json','jsonb']),
        ('diagnosis_note',    'id',         ARRAY['smallint','integer','bigint']),
        ('diagnosis_note',    'session_id', ARRAY['smallint','integer','bigint']),
        ('diagnosis_note',    'midi',       ARRAY['smallint','integer','bigint']),
        ('diagnosis_note',    'created_at', ARRAY['timestamp with time zone','timestamp without time zone'])
    ) AS requis(relation, nom, types)
    LOOP
        SELECT atttypid::regtype INTO typ FROM pg_attribute
        WHERE attrelid = col.relation::regclass AND attname = col.nom AND NOT attisdropped;
        IF typ IS NULL OR typ::text <> ALL(col.types) THEN
            RAISE EXCEPTION '%.% absente ou de type incompatible (%)', col.relation, col.nom, typ;
        END IF;
    END LOOP;
    IF EXISTS (SELECT FROM diagnosis_note n LEFT JOIN diagnosis_session s ON s.id = n.session_id
               WHERE s.id IS NULL) THEN
        RAISE EXCEPTION 'Une note au moins est sans session valide';
    END IF;
END
$pre$;

SELECT to_regclass('pytune_schema_migrations') IS NOT NULL AS suivi_existe \gset
\set appliquee false
\if :suivi_existe
SELECT EXISTS (SELECT FROM pytune_schema_migrations WHERE id = '20261220_diagnosis_contract_v1') AS appliquee \gset
\endif
\if :appliquee
\echo Migration 20261220_diagnosis_contract_v1 déjà inscrite, aucune modification.
\else
-- Ne jamais adopter des objets étrangers que le retour arrière pourrait ensuite supprimer.
DO $pre$
BEGIN
    IF EXISTS (SELECT FROM diagnosis_note GROUP BY session_id, midi HAVING count(*) > 32767) THEN
        RAISE EXCEPTION 'Plus de 32767 prises pour un couple (session, midi), capacité smallint dépassée';
    END IF;
    IF EXISTS (
        SELECT FROM pg_attribute WHERE NOT attisdropped AND (
            (attrelid = 'diagnosis_session'::regclass AND attname IN ('uuid','reference','schema_version'))
            OR (attrelid = 'diagnosis_note'::regclass AND attname IN
                ('take','is_active','schema_version','captured_at','reference','expected_freq_hz',
                 'b_fit','partials_v1','analysis_version','engine','mic_stream_id','debug')))
    ) OR EXISTS (
        SELECT FROM pg_class WHERE relnamespace = current_schema()::regnamespace
        AND relname IN ('diagnosis_tuning_profile','diagnosis_session_uuid_uq','diagnosis_note_take_uq',
                        'diagnosis_note_active_uq','diagnosis_profile_current_uq','diagnosis_profile_computed_idx')
    ) OR EXISTS (
        SELECT FROM pg_constraint WHERE conrelid = 'diagnosis_note'::regclass
        AND conname IN ('diagnosis_note_midi_ck','diagnosis_note_take_ck','diagnosis_note_engine_ck')
    ) OR EXISTS (
        SELECT FROM pg_trigger WHERE tgrelid = 'diagnosis_note'::regclass AND tgname = 'diagnosis_note_assign_take'
    ) OR to_regprocedure('diagnosis_note_assign_take()') IS NOT NULL THEN
        RAISE EXCEPTION 'Objet du contrat v1 déjà présent sans inscription de migration. Contrôler le schéma avant toute reprise';
    END IF;
END
$pre$;

ALTER TABLE diagnosis_session
    ADD COLUMN IF NOT EXISTS uuid uuid NOT NULL DEFAULT gen_random_uuid(),
    ADD COLUMN IF NOT EXISTS reference jsonb,
    ADD COLUMN IF NOT EXISTS schema_version smallint;

ALTER TABLE diagnosis_note
    ADD COLUMN IF NOT EXISTS take smallint NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS is_active boolean NOT NULL DEFAULT true,
    ADD COLUMN IF NOT EXISTS schema_version smallint,
    ADD COLUMN IF NOT EXISTS captured_at timestamptz,
    ADD COLUMN IF NOT EXISTS reference jsonb,
    ADD COLUMN IF NOT EXISTS expected_freq_hz double precision,
    ADD COLUMN IF NOT EXISTS b_fit jsonb,
    ADD COLUMN IF NOT EXISTS partials_v1 jsonb,
    ADD COLUMN IF NOT EXISTS analysis_version text,
    ADD COLUMN IF NOT EXISTS engine text,
    ADD COLUMN IF NOT EXISTS mic_stream_id text,
    ADD COLUMN IF NOT EXISTS debug jsonb;

-- -> et ->> conviennent aux deux types json et jsonb. Aucune conversion de data en bloc.
WITH sources AS (
    SELECT id, data->'reference' AS ref, lower(btrim(data->>'selected_a4_mode')) AS mode_a4,
           btrim(data->>'selected_a4_hz') AS raw,
           nullif(btrim(data->>'selected_temperament_code'), '') AS temperament
    FROM diagnosis_session WHERE reference IS NULL
), valeurs AS (
    SELECT *, CASE WHEN length(raw) <= 1024
                   AND raw ~ '^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]{1,3})?$'
              THEN raw::numeric END AS hz
    FROM sources
)
UPDATE diagnosis_session s
SET reference = CASE
    WHEN json_typeof(v.ref::json) = 'object' AND v.ref->'a4_hz' IS NOT NULL
         AND v.ref->'temperament_code' IS NOT NULL AND v.ref->'midi_range' IS NOT NULL
    THEN v.ref::jsonb
    ELSE jsonb_build_object(
        'a4_hz', CASE WHEN v.mode_a4 IS DISTINCT FROM 'auto' AND v.hz BETWEEN 400 AND 480
                      THEN v.hz ELSE 440 END,
        'temperament_code', coalesce(v.temperament, 'equal_temperament'),
        'midi_range', jsonb_build_array(21,108))
    END
FROM valeurs v WHERE s.id = v.id AND s.reference IS NULL;

WITH prises AS (
    SELECT id, row_number() OVER ordre AS numero,
           lead(id) OVER ordre IS NULL AS derniere
    FROM diagnosis_note
    WINDOW ordre AS (PARTITION BY session_id, midi ORDER BY created_at, id)
)
UPDATE diagnosis_note n
SET take = p.numero, is_active = p.derniere,
    captured_at = coalesce(n.captured_at, n.created_at),
    reference = coalesce(n.reference, s.reference)
FROM prises p, diagnosis_session s
WHERE p.id = n.id AND s.id = n.session_id;

CREATE OR REPLACE FUNCTION diagnosis_note_assign_take() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $fn$
DECLARE
    numero integer;
BEGIN
    PERFORM 1 FROM diagnosis_session WHERE id = NEW.session_id FOR UPDATE;
    SELECT coalesce(max(take), 0) + 1 INTO numero FROM diagnosis_note
    WHERE session_id = NEW.session_id AND midi = NEW.midi;
    IF numero > 32767 THEN
        RAISE EXCEPTION 'Limite de 32767 prises atteinte pour cette note';
    END IF;
    NEW.take := numero;
    IF NEW.is_active THEN
        UPDATE diagnosis_note SET is_active = false
        WHERE session_id = NEW.session_id AND midi = NEW.midi AND is_active;
    END IF;
    NEW.captured_at := coalesce(NEW.captured_at, now());
    RETURN NEW;
END
$fn$;

DROP TRIGGER IF EXISTS diagnosis_note_assign_take ON diagnosis_note;
CREATE TRIGGER diagnosis_note_assign_take BEFORE INSERT ON diagnosis_note
FOR EACH ROW EXECUTE FUNCTION diagnosis_note_assign_take();

CREATE UNIQUE INDEX IF NOT EXISTS diagnosis_session_uuid_uq ON diagnosis_session (uuid);
CREATE UNIQUE INDEX IF NOT EXISTS diagnosis_note_take_uq ON diagnosis_note (session_id, midi, take);
CREATE UNIQUE INDEX IF NOT EXISTS diagnosis_note_active_uq ON diagnosis_note (session_id, midi) WHERE is_active;

DO $checks$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'diagnosis_note'::regclass
                   AND conname = 'diagnosis_note_midi_ck') THEN
        ALTER TABLE diagnosis_note ADD CONSTRAINT diagnosis_note_midi_ck CHECK (midi BETWEEN 21 AND 108) NOT VALID;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'diagnosis_note'::regclass
                   AND conname = 'diagnosis_note_take_ck') THEN
        ALTER TABLE diagnosis_note ADD CONSTRAINT diagnosis_note_take_ck CHECK (take >= 1) NOT VALID;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'diagnosis_note'::regclass
                   AND conname = 'diagnosis_note_engine_ck') THEN
        ALTER TABLE diagnosis_note ADD CONSTRAINT diagnosis_note_engine_ck
            CHECK (engine IN ('essentia-py','essentia-js'));
    END IF;
END
$checks$;

DO $profil$
DECLARE
    type_id regtype;
BEGIN
    SELECT atttypid::regtype INTO type_id FROM pg_attribute
    WHERE attrelid = 'diagnosis_session'::regclass AND attname = 'id' AND NOT attisdropped;
    EXECUTE format($ddl$
        CREATE TABLE IF NOT EXISTS diagnosis_tuning_profile (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            session_id %s NOT NULL REFERENCES diagnosis_session(id) ON DELETE CASCADE,
            schema_version smallint NOT NULL DEFAULT 1,
            computed_at timestamptz NOT NULL DEFAULT now(),
            algorithm_name text NOT NULL CHECK (algorithm_name IN ('pytune_stretch','pytune_fallback')),
            algorithm_version text NOT NULL,
            params_hash text NOT NULL,
            quality_level text NOT NULL CHECK (quality_level IN ('insufficient','provisional','usable','complete')),
            is_current boolean NOT NULL DEFAULT true,
            profile jsonb NOT NULL
        )
    $ddl$, type_id);
END
$profil$;
CREATE UNIQUE INDEX IF NOT EXISTS diagnosis_profile_current_uq ON diagnosis_tuning_profile (session_id) WHERE is_current;
CREATE INDEX IF NOT EXISTS diagnosis_profile_computed_idx ON diagnosis_tuning_profile (session_id, computed_at DESC);

CREATE TABLE IF NOT EXISTS pytune_schema_migrations (
    id text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now()
);
\if :suivi_existe
\else
-- Le retour arrière ne pourra retirer qu'un registre créé ici et redevenu vide.
COMMENT ON TABLE pytune_schema_migrations IS 'Créée par 20261220_diagnosis_contract_v1';
\endif
INSERT INTO pytune_schema_migrations (id) VALUES ('20261220_diagnosis_contract_v1') ON CONFLICT DO NOTHING;
\endif

-- Les objets créés ici appartiennent au propriétaire de diagnosis_note, même si le script
-- est lancé par un superutilisateur (sinon le service n'a pas le droit d'écrire les profils).
-- Le registre ne change de propriétaire que s'il a été créé par cette migration.
DO $owner$
DECLARE
    proprietaire name;
BEGIN
    SELECT pg_get_userbyid(relowner) INTO proprietaire FROM pg_class WHERE oid = 'diagnosis_note'::regclass;
    EXECUTE format('ALTER TABLE diagnosis_tuning_profile OWNER TO %I', proprietaire);
    EXECUTE format('ALTER FUNCTION diagnosis_note_assign_take() OWNER TO %I', proprietaire);
    IF obj_description('pytune_schema_migrations'::regclass, 'pg_class') = 'Créée par 20261220_diagnosis_contract_v1' THEN
        EXECUTE format('ALTER TABLE pytune_schema_migrations OWNER TO %I', proprietaire);
    END IF;
    RAISE NOTICE 'Propriétaire des objets de la migration : %', proprietaire;
END
$owner$;
COMMIT;
