# Spark 4.2 with Delta Lake, the Kafka source and S3A baked in (nothing downloaded at runtime).
#   Delta Lake 4.4.1 supports Spark <= 4.2.0, hence Spark 4.2.0 rather than 4.3.
FROM astral/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv

FROM apache/spark:4.2.0-python3@sha256:fc64959c04bd87b0ac686be9aaa9008b69cdb1afc695400528279c8b01f43d89
USER root
COPY --from=uv /uv /usr/local/bin/uv
ENV MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1

# Resolve the connectors and their transitive dependencies once, at build time, with Ivy.
ARG PACKAGES=io.delta:delta-spark_2.13:4.4.1,org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.0,org.apache.hadoop:hadoop-aws:3.5.0
RUN set -eux; \
    echo 'from pyspark.sql import SparkSession; SparkSession.builder.getOrCreate().stop()' > /tmp/resolve.py; \
    /opt/spark/bin/spark-submit --master 'local[1]' --conf spark.jars.ivy=/tmp/ivy --packages "$PACKAGES" /tmp/resolve.py; \
    # Ivy names jars "groupId_artifact-version.jar". Keep Spark's own copy of any artifact it already
    # ships (no second slf4j/snappy/... on the classpath); add only what is missing.
    for jar in /tmp/ivy/jars/*.jar; do \
      name="${jar##*/}"; name="${name#*_}"; \
      artifact="$(echo "$name" | sed -E 's/-[0-9][A-Za-z0-9._-]*\.jar$//')"; \
      if ls /opt/spark/jars/"$artifact"-[0-9]*.jar >/dev/null 2>&1; then echo "bundled: $artifact"; \
      else cp "$jar" "/opt/spark/jars/$name"; echo "added: $name"; fi; \
    done; \
    rm -rf /tmp/ivy /tmp/resolve.py /root/.ivy2*; \
    ls /opt/spark/jars | grep -E '^(delta-|spark-sql-kafka|hadoop-aws|bundle-|kafka-clients)'

# Python dependencies from the project lock file (Python 3.10 in this image).
WORKDIR /opt/predmaint
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --extra ml --no-emit-project --no-hashes --python 3.10 -o /tmp/requirements.txt \
 && uv pip install --system --python /usr/bin/python3 -r /tmp/requirements.txt \
 && uv pip install --system --python /usr/bin/python3 --no-deps . \
 && uv pip install --system --python /usr/bin/python3 --no-deps delta-spark==4.4.1 \
 && rm /tmp/requirements.txt
COPY spark/stream.py ./stream.py

USER spark
ENTRYPOINT []
CMD ["/opt/spark/bin/spark-submit", "--master", "local[4]", "--driver-memory", "2g", "/opt/predmaint/stream.py"]
