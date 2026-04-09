FROM python:3.13.6-slim

RUN pip install poetry

WORKDIR /code/

COPY ./pyproject.toml ./poetry.lock* /code/

RUN poetry config virtualenvs.create false \
    && poetry install --no-interaction --no-ansi

COPY ./src /code/src/

COPY ./.env /code/

COPY ./scripts/start.sh /code/

RUN sed -i 's/\r$//' /code/start.sh && chmod +x /code/start.sh

ENV PYTHONPATH=/src

CMD ["/code/start.sh"]