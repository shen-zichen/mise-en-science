# Image for the Streamlit app.
# Build from the repo root:  docker build -f docker/app.Dockerfile -t mise-app .

FROM python:3.12-slim

WORKDIR /code

# so app/streamlit_app.py can import generation/ and retrieval/
ENV PYTHONPATH=/code

# install libraries first, so Docker can reuse this layer when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

# headless: don't ask for an email at startup
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
