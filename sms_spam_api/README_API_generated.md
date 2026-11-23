# SMS Spam Detection FastAPI

## Run from the project root

Activate the project's virtual environment, then run:

```powershell
python -m uvicorn sms_spam_api.app.main:app --reload
```

Open the interactive API documentation at:
http://127.0.0.1:8000/docs

Health check:
http://127.0.0.1:8000/health

The API loads trained artifacts from the project-level `artifacts/` folder and local transformer models from `models/`.
