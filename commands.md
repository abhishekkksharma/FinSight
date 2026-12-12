
# Create virtual environment

```pwsh
python -m venv venv
.\venv\Scripts\activate
```

# Install dependencies

## Backend
```pwsh
pip install -r requirements.txt
```

## Frontend
```pwsh
cd frontend/finsight
npm install
```

# Run Project

## Backend
```pwsh
cd src
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

## Frontend
```pwsh
cd frontend/finsight
npm run dev
```