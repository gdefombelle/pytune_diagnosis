\set ON_ERROR_STOP on
BEGIN;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
-- Limiter toutes les modifications au schéma courant.
SELECT pg_catalog.set_config('search_path', format('%I, pg_temp', current_schema()), true) AS chemin \gset

DO $validation$
DECLARE
    fautes bigint;
BEGIN
    SELECT count(*) INTO fautes FROM diagnosis_note WHERE (midi BETWEEN 21 AND 108) IS NOT TRUE;
    IF fautes > 0 THEN
        RAISE EXCEPTION 'Validation midi refusée, % note(s) hors de 21–108 ou NULL', fautes;
    END IF;
    ALTER TABLE diagnosis_note VALIDATE CONSTRAINT diagnosis_note_midi_ck;

    SELECT count(*) INTO fautes FROM diagnosis_note WHERE (take >= 1) IS NOT TRUE;
    IF fautes > 0 THEN
        RAISE EXCEPTION 'Validation take refusée, % prise(s) avec numéro inférieur à 1 ou NULL', fautes;
    END IF;
    ALTER TABLE diagnosis_note VALIDATE CONSTRAINT diagnosis_note_take_ck;
END
$validation$;
COMMIT;
