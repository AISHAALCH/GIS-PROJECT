# Works on Hugging Face Spaces (Docker SDK), Render, Railway, or any Docker host
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chmod -R a+rwX /code/data /code/models /code/app/static/generated
ENV PORT=7860
EXPOSE 7860
CMD gunicorn --chdir app app:app --workers 1 --threads 4 --timeout 300 --bind 0.0.0.0:$PORT
