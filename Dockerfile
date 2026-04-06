FROM apache/airflow:2.10.4-python3.11

USER root

# install Java (required for PySpark)
RUN apt-get update && \
    apt-get install -y default-jdk && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# set JAVA_HOME so PySpark can find it
ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH="${JAVA_HOME}/bin:${PATH}"

USER airflow

# install Python dependencies as the airflow user
RUN pip install --no-cache-dir \
    sodapy \
    google-cloud-storage \
    pymongo \
    dnspython \
    pandas \
    python-dotenv \
    pyspark==3.5.3
