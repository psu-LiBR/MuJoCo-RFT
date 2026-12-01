# Lizard RFT regression after the origin-velocity fix

Date: 2026-12-01. Decision: D-018.

This run replaces `docs/regressions/2026-07-27-rft-mesh-rebuild/` as the
current lizard 6 s numerical baseline. Model, meshes, controller, gait config
and RFT coefficient are unchanged; the tracked `config.yaml` is byte-identical
to the 2026-07-27 one. The only physics change is that RFT now receives the
linear velocity of each body's frame origin (`mjOBJ_XBODY`), which is the
point the RFT triangle positions and lever arms are measured from, instead of
its centre-of-mass velocity (`mjOBJ_BODY`).

## Artifacts

- Local raw 6 s run:
  `outputs/sand/run_12_01_2026_162046_412285/results.npz`
- Raw-result SHA-256:
  `FB9F418E6306507DD18D9FDCBE34F56F7CDA0F7B856A8051D3A1D2D0FBDAE676`
- `summary.json` SHA-256 as written by the run (CRLF):
  `BEB418B6E11CA771071D1CCCA11649E4CE370484F79AB7FC4C01B473AA0C2091`;
  as tracked by Git (LF, per `.gitattributes`):
  `BAE5ADCCD5179BB0729C531F2B3DBB7B8601C34E2D01DC3C01CF7F4243F4C40D`
- `config.yaml` SHA-256 as written by the run (CRLF):
  `100014AD456F3BBE817BCFC103694E3437C10C90D7A003D05BC41764C5A97DF7`;
  as tracked by Git (LF):
  `CD46CED4246E594006E702EA1DE20790C82B1C03796A88747AD8F1C1A1C71D3C`

## Command

```powershell
conda activate lizard_rft
python lizard_sand.py --duration 6.0
python scripts/validate_project.py --full
```

## Comparison with the superseded baseline

| Metric | 2026-07-27 (COM velocity) | 2026-12-01 (origin velocity) |
| --- | ---: | ---: |
| Forward displacement | 217.7 mm | 197.1 mm |
| Lateral displacement | −120.8 mm | −50.3 mm |
| Peak total RFT force | 86.629 N | 88.214 N |
| Peak triangle force | 0.600 N | 0.627 N |
| RFT-active steps | 98.92% | 98.96% |
| RFT power range | −37.023 to 0 W | −33.413 to 0 W |
| Positive-power steps | 0% | 0% |
| Max sinkage per foot (FR, FL, HR, HL) | 6.26, 6.66, 6.01, 5.46 mm | 5.87, 6.36, 5.69, 5.45 mm |
| Base z range | 0.01877–0.04000 m | 0.01884–0.04000 m |

All 19 saved arrays are finite. The −0.25 m safety floor was not reached.

The size of the change follows from the lizard's COM-to-origin offsets at
the rest pose: Mid 46.1, Front 64.5, Back 49.8, Tail 53.6 and each leg
27.8 mm. A body rotating at 1 rad/s therefore had its RFT velocity wrong by
up to 6.5 cm/s.

These remain numerical regressions of a stable, dissipative integration, not
claims of calibrated force accuracy.
