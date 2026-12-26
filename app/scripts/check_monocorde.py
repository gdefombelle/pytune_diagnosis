"""Contrôle de la roue Linux pendant la construction de l'image."""

import monocorde
import numpy as np


def string_signal():
    t = np.arange(48000) / 48000
    harmonics = sum(
        np.sin(2 * np.pi * 219.5 * k * np.sqrt(1 + 0.0003 * k**2) * t) / k
        for k in range(1, 9)
    )
    return (0.1 * np.exp(-t) * harmonics).astype(np.float32)


def main():
    signal = string_signal()
    for policy in ("strict_order", "free_sampling"):
        note = monocorde.analyze_note(signal, 48000, 220.0, sequence_policy=policy)
        target = 219.5 * np.sqrt(1 + 0.0003)
        if not (note["valid"] and note["midi"] == 57 and note["note_name"] == "A3"
                and note["f0"] and abs(1200 * np.log2(note["f0"] / target)) < 0.05):
            raise RuntimeError(f"Monocorde : échec du contrôle de la corde ({policy})")


if __name__ == "__main__":
    main()
