# BirdSound-TinyML repository guidance

- When continuing the bird-sound research, start with [the research handoff](docs/RESEARCH_HANDOFF.md). It records the current research question, completed evidence, and the next experiment. Follow its links for exact protocols and results.
- Use [the portability guide](docs/PORTABILITY.md) for environments and data restoration. Keep dataset audio, generated feature caches, and prediction arrays outside Git. Use the pinned upstream links and checksums.
- Keep historical and current protocols separate. Check data version, split, metric, precision, and model identity before comparing results. Store new experiments in a versioned result directory and preserve the existing frozen evidence.
