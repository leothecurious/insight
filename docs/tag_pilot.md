# Moving-tag development pilot

The `dino_tag_pilot` study selects one seed and four MotionJEPA conditions. Each fit stops at 5,000 optimizer steps while retaining the three-epoch, 78,120-step learning-rate schedule. The result measures step 0 and step 5,000, including the difference encoder, projector and predictor weights. It reads ordinary `dino_probe.h5` and `dino_val.h5` from the datasets directory and verifies their hashes. Training also needs the matching `dino_train.h5`.

```bash
uv run scripts/study.py measure dino_tag_pilot
uv run scripts/study.py reproduce dino_tag_pilot
```

The result contains native-display physical and RGB readouts and intervention sensitivities. Tagged conditions also use the same moving display; the absent condition has no tag. An identity swap changes RGB while preserving phase, and a scene swap changes states while retaining the original RGB and phase. These measurements differ from the ordinary colour probe. Analyze requires verified score records; no published bundle is configured. Fresh fits require a GPU and are not covered by the CPU replay check.
