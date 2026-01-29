# Layer 1: Directives (Standard Operating Procedures)

This folder contains the **Standard Operating Procedures (SOPs)** for the agent.
Each file mimics a "Directive" that defines **WHAT** needs to be done, leaving the **HOW** to the `execution/` layer.

## Active Directives
1.  `train_model.md`: Instructions for training all predictive models (Engine, Brakes, Battery, Tires).
2.  `run_inference.md`: Instructions for running the digital twin simulation.
3.  `maintain_system.md`: Instructions for system health checks.

## Format
- **Goal:** Clear objective.
- **Constraints:** Any specific limitations (e.g., "Use 4-category prediction").
- **Steps:** Exact sequence of execution scripts to call.
