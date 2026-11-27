# Local review artifacts

Generated review media, logs, latents, and smoke checkpoints are kept here and
excluded from Git. Run `python scripts/build_review.py` after the review stages,
then serve the repository with `python scripts/review_server.py` and open
http://localhost:8010/review/.

The review page shows crop overlays, paired RGB/JKP, generated RGB, and decoded
training latents. The smoke checkpoint is only a pipeline check, not a useful
trained model. See `docs/VALIDATION.md` for completed checks and limitations.
