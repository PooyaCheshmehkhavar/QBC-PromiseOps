# Evidence index

| Behavior | Commit | Image digest | Model version | Company clock/cohort | Command and result |
|---|---|---|---|---|---|
| Reproducible app image — issue 2, two builds of the same commit | d9bd9c5e29457449ca4f5e5e11b5b32c455d822a | sha256:0fe77888848bbfb5a56df0bc3e3d8b25258ba23a3a585ae1bfa03a7fc2425685 (identical in both runs; config digest sha256:e9fbf1bc…9d8fbb also identical) | — | — | `build-own-image` job run + Retry on same SHA; raw results in build-1.json / build-2.json (CI artifacts). Reproduced digest — no drift documented. |

Add evidence for ingestion retry/failure, temporal split, model gates, API retry/auth, staging/prod rollout, load, HPA, monitoring, queued retraining, incident recovery and rollback. Link raw results without credentials.
