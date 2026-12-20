# Attribution, Prior Art, and Originality Notice

This repository contains **original, clean-room Python standard library implementations** released under the MIT License (`LICENSE`). No third-party source code or proprietary fonts are copied or vendored.

| Concept Used | Foundational Reference / Standard | Our Implementation |
| :--- | :--- | :--- |
| SubRip (`SRT`) & Advanced SubStation Alpha (`ASS`) | Public subtitle format specs; `libass` rendering model | Vector progress bars (`\clip`/`\p1`), safe-band clamping, and orphan-free cue rebalancing. |
| Font Metric Ascender/Descender Scaling | OpenType / FreeType / `libass` typography model | PIL-to-`libass` `px / (asc + desc)` compensation with deterministic metric table fallback. |
| Nested Filtergraph Escaping | FFmpeg filtergraph quoting/escaping specification | Safe escaping utility in `ass_emit.py` preventing broken filtergraph paths. |
| Optional Font Inspection | Pillow (`PIL`, MIT-CMU / HPND; optional, not bundled) | Used strictly when installed and a font path is supplied explicitly. |

Please report any missing attribution or license notice issue via the repository tracker.
