INSERT INTO users DEFAULT VALUES;
INSERT INTO pianomodel_user DEFAULT VALUES;
INSERT INTO diagnosis_session (user_id, pianomodel_user_id, status, data) VALUES
    (1, 1, 2, '{"reference":{"a4_hz":442,"temperament_code":"werckmeister","midi_range":[24,96],"extra":true},"selected_a4_hz":412}'),
    (1, 1, 1, '{"selected_a4_mode":"fixed","selected_a4_hz":415,"selected_temperament_code":"historique"}'),
    (1, NULL, 0, '{"selected_a4_mode":"auto","selected_a4_hz":432}'),
    (1, NULL, 0, '{"selected_a4_hz":"abc","selected_temperament_code":""}'),
    (1, 1, 0, '{"selected_a4_hz":500}'),
    (1, NULL, 0, NULL);

-- Dates hors ordre, puis deux prises à la même date pour départager par id.
INSERT INTO diagnosis_note (session_id, note_name, midi, f0, deviation_cents, created_at) VALUES
    (1, 'A4', 69, 441, -3.92, '2026-12-19 10:01:00+00'),
    (1, 'A4', 69, 440, -7.85, '2026-12-19 10:00:00+00'),
    (1, 'A4', 69, 442,  0,    '2026-12-19 10:01:00+00'),
    (1, 'A0', 21, 27.625, 0,  '2026-12-19 10:02:00+00'),
    (2, 'A4', 69, 415, 0,     '2026-12-19 10:03:00+00'),
    (3, 'C8', 108, 4186, 0,   '2026-12-19 10:04:00+00');

UPDATE diagnosis_note SET
    confidence = 0.96, inharmonicity = 0.00031, "B_estimate" = 0.00032,
    partials = '[442,884.3]', inharmonicity_curve = '[0.1,0.2]',
    spectral_fingerprint = '[0.12,0.87]', unison = '{"beats":2}',
    audio_object_key = 'test/a4.wav', audio_bucket = 'fixture', audio_format = 'wav',
    audio_sample_rate = 48000, audio_num_samples = 96000, audio_duration_s = 2,
    audio_channels = 1, audio_meta = '{"test":true}'
WHERE id = 3;
