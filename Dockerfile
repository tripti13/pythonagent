# Neuro-Symbolic ReAct Agent - production container
FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY neuro_symbolic/ neuro_symbolic/
COPY config/ config/
COPY app.py .

# Persistence and logs
RUN mkdir -p .neuro_symbolic_cache
ENV NEURO_SYMBOLIC_EVENTS_PATH=/.neuro_symbolic_cache/events.json
VOLUME ["/.neuro_symbolic_cache"]

EXPOSE 7860

# Run Gradio app; 0.0.0.0 for container exposure
ENV GRADIO_SERVER_NAME=0.0.0.0
CMD ["python", "-u", "app.py"]
