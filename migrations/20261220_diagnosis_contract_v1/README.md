# Diagnostic v1 — migration du 20 décembre 2026

Gabriel exécute lui-même le SQL. Attendre la réussite de la suite Docker sur PostgreSQL jetable avant toute intervention sur la base réelle. **Migrer la base avant de déployer les modèles.** L’ancien code peut continuer à insérer des sessions et des notes après la migration.

Se placer dans ce dossier. Vérifier la destination de `DATABASE_URL` et le schéma par défaut sans publier les identifiants. Utiliser PostgreSQL 13 ou plus récent, un client psql compatible et un pg_dump au moins aussi récent que le serveur. Conserver la sauvegarde hors du dépôt, dans un répertoire privé. Copier les cinq fichiers SQL dans ce répertoire si nécessaire.

Les durées ci-dessous sont des estimations pour une petite base, sans mesure en production. Les scripts SQL limitent à 5 s l’attente de chaque verrou et à 60 s chaque instruction. Ces limites ne plafonnent pas la durée totale de la transaction. En cas d’erreur, psql quitte et annule la transaction ouverte. Ne pas enchaîner les commandes à l’aveugle.

## 1. Sauvegarder

```sh
pg_dump -Fc -t diagnosis_session -t diagnosis_note -f diag_avant_20261220.dump "$DATABASE_URL"
```

Quelques secondes à plusieurs minutes selon le volume. Verrous de lecture sur les deux tables pendant l’export, compatibles avec les écritures ordinaires. Cette commande n’impose aucune limite de temps. Vérifier la réussite et conserver le fichier. En cas d’échec, vérifier espace libre, version et droits, puis refaire la sauvegarde avant de poursuivre. Elle ne contient pas les tables parentes ni les écritures ultérieures.

## 2. Inspecter

```sh
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f 00_inspect.sql
```

Quelques secondes, verrous de lecture jusqu’au ROLLBACK. Vérifier le schéma, le chemin de recherche, PostgreSQL ≥ 13, gen_random_uuid(), les clés et types, les index et déclencheurs. Vérifier aussi les effectifs, les modes et valeurs A4, les références existantes et la présence éventuelle de la migration. Plusieurs prises par note sont normales. Au-delà de 32 767 prises par couple, arrêter. Si midi_a_corriger dépasse zéro, ne pas lancer la validation de l’étape 5. En cas d’erreur ou de surprise, s’arrêter et transmettre la sortie pour analyse.

## 3. Migrer pendant une période calme

```sh
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f 01_migrate.sql
```

Quelques secondes à plusieurs minutes. Les deux tables du diagnostic sont verrouillées en mode ACCESS EXCLUSIVE jusqu’au COMMIT ou à l’annulation. Lectures et écritures attendent. La génération des UUID peut réécrire la table des sessions. Prévoir de la place pour les mises à jour et les index. Les contrôles MIDI et prise s’appliquent aux nouvelles écritures dès le COMMIT.

En cas d’attente excessive, laisser la transaction s’annuler, inspecter à nouveau puis réessayer hors charge. Pour une autre erreur, conserver le message et suspendre le déploiement. Si le résultat du COMMIT est incertain, vérifier l’état avant de relancer. Une migration déjà inscrite ne refait pas la reprise.

## 4. Vérifier immédiatement

```sh
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f 02_verify.sql
```

Quelques secondes pour relire les tables, verrous de lecture jusqu’au ROLLBACK. Toutes les lignes doivent afficher **OK**, aucun **ÉCHEC**. Lire la sortie même si psql retourne zéro. Un échec ou une erreur suspend le déploiement. Vérifier en particulier les références déjà présentes, conservées telles quelles. De nouvelles lignes créées par l’ancien code après la reprise peuvent avoir une référence NULL. Examiner les lignes concernées avant de décider d’un retour arrière.

## 5. Valider séparément

Seulement si l’inspection donnait zéro MIDI hors plage et zéro MIDI NULL et si l’étape 4 a réussi.

```sh
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f 03_validate_constraints.sql
```

Quelques secondes à quelques minutes selon le volume. Lectures puis verrou SHARE UPDATE EXCLUSIVE sur diagnosis_note jusqu’à la fin de la transaction, compatible avec les lectures et écritures courantes. En cas de ligne fautive, les deux validations sont annulées ensemble. Laisser les contraintes en place, transmettre le décompte et attendre une décision sur les données. En cas de conflit de verrou, réessayer hors charge.

## 6. Revenir en arrière si nécessaire

Revenir d’abord à une version des services compatible avec l’ancien schéma et interrompre les écritures. **Les profils et toutes les données des nouvelles colonnes seront perdus.** Conserver une sauvegarde de ces données si nécessaire.

```sh
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -v confirm=oui -f 99_rollback.sql
```

Quelques secondes en général. Verrous exclusifs sur les deux tables, les profils et le registre pendant les modifications, libérés en fin de transaction. Le registre n’est retiré que s’il a été créé par cette migration et se retrouve vide. Si le script échoue, ne pas forcer de suppression. Refaire l’inspection et analyser les dépendances ou les verrous.

### Récupération depuis la sauvegarde

En cas de besoin, restaurer dans **une base distincte** désignée par RESTORE_DATABASE_URL. Vérifier la destination, y préparer les schémas et les tables parentes avec les lignes référencées, sans les deux tables du diagnostic. Ne jamais superposer l’archive à la base en service.

```sh
pg_restore --exit-on-error --single-transaction --no-owner -d "${RESTORE_DATABASE_URL:?Définir une base de récupération distincte}" diag_avant_20261220.dump
```

Quelques secondes à plusieurs minutes sans limite automatique. Les verrous de création, chargement, indexation et références sont pris dans la base de récupération jusqu’à la fin de la transaction. En cas d’échec, vérifier les dépendances et les droits dans cette base puis recommencer. Comparer les lignes avec la production avant toute décision de récupération, notamment pour les prises ajoutées depuis la sauvegarde.
