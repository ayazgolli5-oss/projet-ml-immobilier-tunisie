#!/usr/bin/env bash
# Tests manuels de l'API avec curl (l'API doit être lancée : python api/app.py)
# Utilisation :  bash tests/test_api_curl.sh
URL="${URL:-http://127.0.0.1:5000}"

echo "=== 1. GET /api/health ==="
curl -s "$URL/api/health"; echo -e "\n"

echo "=== 2. GET /api/model-info (début) ==="
curl -s "$URL/api/model-info" | head -c 500; echo -e "...\n"

echo "=== 3. POST /api/predict — un appartement à Hammamet ==="
curl -s -X POST "$URL/api/predict" -H "Content-Type: application/json" \
  -d '{"category": "Appartements", "size": 110, "room_count": 3, "bathroom_count": 1,
       "city": "Nabeul", "region": "Hammamet"}'
echo -e "\n"

echo "=== 4. POST /api/predict — plusieurs biens (liste) ==="
curl -s -X POST "$URL/api/predict" -H "Content-Type: application/json" \
  -d '[{"category": "Appartements", "size": 100, "room_count": 3, "bathroom_count": 1, "city": "Tunis", "region": "La Marsa"},
       {"category": "Maisons et Villas", "size": 250, "room_count": 5, "bathroom_count": 2, "city": "Le kef", "region": "Autres villes"}]'
echo -e "\n"

echo "=== 5. POST /api/predict — données invalides (erreur 400 attendue) ==="
curl -s -w "\nCode HTTP : %{http_code}\n" -X POST "$URL/api/predict" -H "Content-Type: application/json" \
  -d '{"category": "Château", "size": 5, "room_count": 2.5, "city": "Paris"}'
