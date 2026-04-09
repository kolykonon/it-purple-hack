#!/bin/bash
set -e

echo "================================="
echo "Запуск приложения"
echo "================================="
exec uvicorn app.main:app --host 0.0.0.0 --port 8000