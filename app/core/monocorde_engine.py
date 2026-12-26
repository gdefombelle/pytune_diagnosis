"""Adaptateur optionnel pour la comparaison du Diag."""

from pytune_dsp.types.schemas import GuessNoteResult, NoteAnalysisResult


def _fit(note: dict) -> dict:
    fit = note["inharmonicity_fit"] or {}
    joint = fit.get("joint")
    if joint is None:
        out = dict(ok=False, B=None, f0_joint=None, f0_delta_cents=None, rms_cents=None)
    else:
        names = {"b": "B", "b_raw": "B_raw"}
        out = {names.get(k, k): v for k, v in joint.items() if k != "trace"}
    out.update(reason=note["inharmonicity_reason"], algorithm_version=fit.get("algorithm_version"))
    return out


SAME = (
    "midi", "note_name", "valid", "f0", "confidence", "deviation_cents", "expected_freq",
    "harmonics", "partials", "partials_detail", "inharmonicity", "inharmonicity_avg",
    "spectral_fingerprint",
)


def to_result(note: dict) -> NoteAnalysisResult:
    seed, unison = note["seed"], note["unison"]
    return NoteAnalysisResult(
        **{k: note[k] for k in SAME},
        B_estimate=note["b_estimate"],
        inharmonicity_fit=_fit(note),
        harmonic_spectrum_raw=note["harmonic_spectrum"]["raw"],
        harmonic_spectrum_norm=note["harmonic_spectrum"]["norm"],
        guessed_note=GuessNoteResult(
            f0=note["f0"], confidence=note["confidence"], method=seed["method"],
            midi=note["midi"], note_name=note["note_name"], seed=seed,
        ) if seed else None,
        unison=unison and {k: v for k, v in unison.items() if k != "trace"},
    )


def analyze_note(signal, sr, expected_freq, *, a4, use_partitioned, piano_type, era,
                 compute_inharm) -> NoteAnalysisResult:
    import monocorde

    return to_result(monocorde.analyze_note(
        signal, sr, expected_freq, a4=a4,
        sequence_policy="free_sampling" if use_partitioned else "strict_order",
        piano_type=piano_type, era=era, compute_inharm=compute_inharm,
    ))
