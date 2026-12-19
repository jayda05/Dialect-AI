# Dialect AI — Cloud CPU edition

This branch keeps the full local application in app.py and uses cloud_app.py for the public CPU demo. Trainable parameters and saved results are not changed. Live inference uses the existing LSTM and scratch Transformer checkpoints; mT5 + LoRA and Qwen generation remain local-only. The cloud research assistant returns structured facts or retrieved passages, not LLM-generated answers. Evaluation and performance figures are saved measurements for all three models, not new cloud measurements.

## Prepare and deploy
1. Confirm that the team is authorized to publish the two trained checkpoints and aggregate evaluation artifacts publicly. Review notebooks, names, and any data/license restrictions.
2. On Windows, switch to the cloud-demo branch in Dialect_AI_GitHub, extract this patch into that folder, and run Prepare_Cloud_Deployment.ps1. It reads the original project without modifying it and creates dialect-ai-dialogue.zip outside the repository. It also writes cloud_artifacts.json with the archive checksum.
3. Create the public GitHub release tag cloud-dialogue-v1 in jayda05/Dialect-AI, targeting main, and upload dialect-ai-dialogue.zip as an asset (do not commit the ZIP). Publish the release and confirm the asset URL in cloud_artifacts.json is reachable.
4. Inspect git status and git diff before adding the cloud files and allowed aggregate outputs. Commit and push cloud-demo. Do not merge it into main.
5. On Streamlit Community Cloud create an app from jayda05/Dialect-AI, branch cloud-demo, main file cloud_app.py, Python 3.12. Choose an available app URL. Verify the first request downloads the release and both models generate outputs in both languages. Test structured/retrieval answers and each dashboard. 
6. The free service can sleep, cold-start, or hit resource limits. The URL stays reserved while deployed, but uninterrupted uptime is not guaranteed. The original local edition retains all models and generative RAG.

The release asset is downloaded only when live dialogue inference is invoked and verified with SHA-256 before extraction. No raw data or full model bundle is needed for the cloud patch.
