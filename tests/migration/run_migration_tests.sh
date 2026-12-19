#!/usr/bin/env bash
set -euo pipefail

version=${1:-16}
here=$(cd "$(dirname "$0")" && pwd)
sql="$here/../../migrations/20261220_diagnosis_contract_v1"
work=$(mktemp -d "${TMPDIR:-/tmp}/diagnosis-v1.XXXXXXXX")
container=''
cleanup() {
    if [[ -n "$container" ]]; then
        docker rm -f "$container" >/dev/null || echo "Vérifier la suppression du conteneur $container" >&2
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
fail() { echo "$*" >&2; exit 1; }

# Toutes les commandes passent par le conteneur jetable, jamais par DATABASE_URL.
container=$(docker run --rm -d -p 127.0.0.1::5432 \
    -e POSTGRES_PASSWORD="test-$RANDOM-$RANDOM-$RANDOM-$RANDOM" "postgres:$version")
ready=false
for _ in {1..90}; do
    if docker exec "$container" pg_isready -q -h 127.0.0.1 -U postgres -d postgres; then
        ready=true
        break
    fi
    sleep 1
done
[[ "$ready" == true ]] || fail "PostgreSQL $version indisponible après 90 secondes"

psql_test() {
    docker exec -i "$container" psql -X -U postgres -d postgres -v ON_ERROR_STOP=1 "$@"
}
schema() {
    # Les versions récentes de pg_dump génèrent une clé aléatoire par export.
    docker exec "$container" pg_dump -U postgres -d postgres --schema-only |
        sed -E '/^\\(un)?restrict[[:space:]]/d'
}
columns() {
    psql_test -Atc "SELECT string_agg(quote_ident(attname), ', ' ORDER BY attnum)
        FROM pg_attribute WHERE attrelid = '$1'::regclass AND attnum > 0 AND NOT attisdropped"
}
export_original() {
    psql_test -c "COPY (SELECT $session_cols FROM diagnosis_session ORDER BY id) TO STDOUT" > "$work/$1.sessions"
    psql_test -c "COPY (SELECT $note_cols FROM diagnosis_note ORDER BY id) TO STDOUT" > "$work/$1.notes"
}
compare_original() {
    export_original "$2"
    diff -u "$work/$1.sessions" "$work/$2.sessions"
    diff -u "$work/$1.notes" "$work/$2.notes"
}

psql_test < "$here/fixture_schema.sql"
psql_test < "$here/fixture_data.sql"
schema > "$work/initial.sql"
session_cols=$(columns diagnosis_session)
note_cols=$(columns diagnosis_note)
export_original avant
psql_test < "$sql/00_inspect.sql"
psql_test < "$sql/01_migrate.sql"
compare_original avant premiere
schema > "$work/premiere.sql"
psql_test < "$sql/01_migrate.sql"
schema > "$work/seconde.sql"
diff -u "$work/premiere.sql" "$work/seconde.sql"
compare_original avant seconde

psql_test -qAt < "$sql/02_verify.sql" | tee "$work/verifications"
if grep -q 'ÉCHEC' "$work/verifications"; then fail "Échec de la vérification"; fi
[[ $(grep -c '|OK$' "$work/verifications") -eq 15 ]] || fail "Vérification incomplète"
psql_test < "$sql/03_validate_constraints.sql"

psql_test <<'SQL'
DO $$
BEGIN
    IF (SELECT count(*) FROM pg_constraint WHERE conrelid = 'diagnosis_note'::regclass
        AND conname IN ('diagnosis_note_take_ck','diagnosis_note_midi_ck') AND convalidated) <> 2 THEN
        RAISE EXCEPTION 'Contraintes non validées';
    END IF;
    IF (SELECT reference FROM diagnosis_session WHERE id = 1) IS DISTINCT FROM
       (SELECT data->'reference' FROM diagnosis_session WHERE id = 1)
       OR (SELECT reference FROM diagnosis_session WHERE id = 2) IS DISTINCT FROM
          '{"a4_hz":415,"temperament_code":"historique","midi_range":[21,108]}'::jsonb
       OR (SELECT count(*) FROM diagnosis_session WHERE id BETWEEN 3 AND 6
           AND reference = '{"a4_hz":440,"temperament_code":"equal_temperament","midi_range":[21,108]}'::jsonb) <> 4 THEN
        RAISE EXCEPTION 'Mauvaise reprise des références A4';
    END IF;
    IF (SELECT array_agg(take ORDER BY id) FROM diagnosis_note)
            IS DISTINCT FROM ARRAY[2,1,3,1,1,1]::smallint[]
       OR (SELECT array_agg(id ORDER BY id) FROM diagnosis_note WHERE is_active)
            IS DISTINCT FROM ARRAY[3,4,5,6]
       OR EXISTS (SELECT FROM diagnosis_note n JOIN diagnosis_session s ON s.id = n.session_id
                  WHERE n.captured_at IS DISTINCT FROM n.created_at OR n.reference IS DISTINCT FROM s.reference
                     OR n.schema_version IS NOT NULL OR s.schema_version IS NOT NULL) THEN
        RAISE EXCEPTION 'Reprise des prises incorrecte';
    END IF;
END $$;

-- Comme les services actuels, ne renseigner aucune colonne du contrat.
INSERT INTO diagnosis_session (user_id) VALUES (1);
INSERT INTO diagnosis_note (session_id, midi, note_name, f0, deviation_cents) VALUES (1,69,'A4',443,3.91);
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM diagnosis_session WHERE id = 7 AND uuid IS NOT NULL)
       OR NOT EXISTS (SELECT FROM diagnosis_note WHERE session_id = 1 AND midi = 69 AND take = 4
                      AND is_active AND captured_at IS NOT NULL AND f0 = 443)
       OR (SELECT count(*) FROM diagnosis_note WHERE session_id = 1 AND midi = 69 AND is_active) <> 1
       OR (SELECT count(*) FROM diagnosis_note WHERE session_id = 1 AND midi = 69) <> 4 THEN
        RAISE EXCEPTION 'Incompatibilité avec les insertions actuelles';
    END IF;
END $$;
SQL

# La première connexion garde le verrou de session pendant la seconde insertion.
# Vérifier le chevauchement effectif plutôt que de présumer l'ordre des processus.
wait_query() {
    for _ in {1..50}; do
        if [[ $(psql_test -Atc "$1") == t ]]; then return 0; fi
        sleep 0.1
    done
    fail "Chevauchement des connexions non observé"
}
psql_test -c "SET application_name = 'prise_a'; BEGIN;
    INSERT INTO diagnosis_note (session_id, midi, note_name, f0, deviation_cents) VALUES (1,69,'A4',444,7.8);
    SELECT pg_sleep(6); COMMIT;" > "$work/a.log" &
first=$!
wait_query "SELECT EXISTS (SELECT FROM pg_stat_activity WHERE application_name = 'prise_a' AND wait_event = 'PgSleep')"
psql_test -c "SET application_name = 'prise_b';
    INSERT INTO diagnosis_note (session_id, midi, note_name, f0, deviation_cents) VALUES (1,69,'A4',445,11.7);" > "$work/b.log" &
second=$!
wait_query "SELECT EXISTS (SELECT FROM pg_stat_activity a, pg_stat_activity b
    WHERE a.application_name = 'prise_a' AND b.application_name = 'prise_b' AND a.pid = ANY(pg_blocking_pids(b.pid)))"
wait "$first"
wait "$second"
psql_test <<'SQL'
DO $$
BEGIN
    IF (SELECT array_agg(take ORDER BY f0) FROM diagnosis_note WHERE session_id = 1 AND midi = 69 AND f0 IN (444,445))
          IS DISTINCT FROM ARRAY[5,6]::smallint[]
       OR (SELECT array_agg(take) FROM diagnosis_note WHERE session_id = 1 AND midi = 69 AND is_active)
          IS DISTINCT FROM ARRAY[6]::smallint[] THEN
        RAISE EXCEPTION 'Prises simultanées mal numérotées ou mal activées';
    END IF;
END $$;
SQL

export_original avec_prises
if psql_test < "$sql/99_rollback.sql" > "$work/refus" 2>&1; then
    fail "Retour arrière accepté sans confirmation"
fi
grep -q 'Retour arrière refusé' "$work/refus" || { cat "$work/refus" >&2; fail "Erreur inattendue"; }
psql_test -v confirm=oui < "$sql/99_rollback.sql"
schema > "$work/retour.sql"
diff -u "$work/initial.sql" "$work/retour.sql"
compare_original avec_prises retour
psql_test < "$sql/01_migrate.sql"
compare_original avec_prises reprise
echo "Migration, reprise, concurrence et retour arrière validés sur PostgreSQL $version."
