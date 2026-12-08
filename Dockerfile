# Same environment on every machine: docker build -t padpose . && docker run --rm -v "$PWD":/work padpose make test
FROM python:3.11-slim
WORKDIR /work
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev]"
COPY . .
CMD ["make", "test"]
