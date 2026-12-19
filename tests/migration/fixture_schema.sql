CREATE TABLE users (id SERIAL NOT NULL PRIMARY KEY);
CREATE TABLE pianomodel_user (id SERIAL NOT NULL PRIMARY KEY);

CREATE TABLE diagnosis_session (
    id SERIAL NOT NULL PRIMARY KEY,
    status SMALLINT NOT NULL DEFAULT 0,
    data JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    pianomodel_user_id INT REFERENCES pianomodel_user (id) ON DELETE CASCADE,
    user_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE
);
COMMENT ON COLUMN diagnosis_session.status IS 'CREATED: 0\nRUNNING: 1\nFINISHED: 2\nCANCELLED: 3\nERROR: 99';

CREATE TABLE diagnosis_note (
    id SERIAL NOT NULL PRIMARY KEY,
    note_name VARCHAR(16) NOT NULL,
    midi INT NOT NULL,
    f0 DOUBLE PRECISION NOT NULL,
    deviation_cents DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION,
    inharmonicity DOUBLE PRECISION,
    "B_estimate" DOUBLE PRECISION,
    partials JSONB,
    inharmonicity_curve JSONB,
    spectral_fingerprint JSONB,
    unison JSONB,
    audio_object_key VARCHAR(512),
    audio_bucket VARCHAR(128),
    audio_format VARCHAR(16),
    audio_sample_rate INT,
    audio_num_samples INT,
    audio_duration_s DOUBLE PRECISION,
    audio_channels INT,
    audio_meta JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    session_id INT NOT NULL REFERENCES diagnosis_session (id) ON DELETE CASCADE
);
