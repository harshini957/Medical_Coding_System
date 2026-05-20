import requests
import subprocess
import json

token = subprocess.check_output('gcloud auth print-access-token', shell=True).decode().strip()
url   = 'https://us-central1-aiplatform.googleapis.com/v1/projects/593911747257/locations/us-central1/endpoints/4434295760204333056:rawPredict'

tests = [
    'Type 2 diabetes mellitus without complications',
    'Hypertension',
    'Left knee pain',
    'Community acquired pneumonia',
    'Urinary tract infection',
]

for text in tests:
    body = json.dumps({'text': text})
    resp = requests.post(
        url,
        headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'},
        data=body,
        timeout=60
    )
    print(f'INPUT : {text}')
    print(f'STATUS: {resp.status_code}')
    if resp.status_code == 200:
        r = resp.json()
        print(f'CODE  : {r.get("predicted_code")} | {r.get("description")}')
        print(f'VALID : {r.get("valid_code")} | confidence: {r.get("confidence_proxy")}')
    else:
        print(f'RESP  : {resp.text[:200]}')
    print()